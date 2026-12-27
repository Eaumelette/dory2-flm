"""Dory 2.0 4B pure-PyTorch CPU reference reading our Q4NX package.

Implements the forward pass exactly as llama.cpp PR #32766 src/models/dory2.cpp
(looped hybrid: 14 input layers, 24 shared recurrent layers looped K times, 14
output layers; full attention layers are NoPE; GDP with m=3 Householder steps
per token, scalar decay, rectangular state sk=64 x sv=32, hv=96 value heads).

Usage:
  .venv\\Scripts\\python.exe scripts\\ref_dory2.py --prompt "The capital of France is" --top 12
  .venv\\Scripts\\python.exe scripts\\ref_dory2.py --prompt ... --compare ref.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
PKG = pathlib.Path(os.environ.get("DORY2_PKG", ROOT / "out" / "dory2-q4km"))
HF = ROOT / "models" / "dory2-4b-hf-files"
Q4NX_FILE = PKG / "model.q4nx"
GGUF_FILE = pathlib.Path(os.environ.get(
    "DORY2_GGUF", ROOT / "models" / "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"))

ROW_BLOCK, COL_BLOCK, GROUP = 32, 256, 32
GROUPS = COL_BLOCK // GROUP


# --------------------------------------------------------------------------- Q4NX decode
def _bf16_to_f32(u16):
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def dequant_blob(blob: np.ndarray, rows: int, cols: int) -> np.ndarray:
    p, u = rows // ROW_BLOCK, cols // COL_BLOCK
    b = np.ascontiguousarray(blob).view(np.uint8).reshape(p, u, -1)
    cb = b.shape[-1]

    def u16(lo, hi):
        return np.ascontiguousarray(b[..., lo:hi]).view(np.uint16)

    def expand(v):  # (p,u,group=8,row=32) -> (p,u,row=32,col=256)
        return np.repeat(v.transpose(0, 1, 3, 2), GROUP, axis=3)

    # parallel_size=32 layout: q8 qs is [col=256][row=32] (row fastest); q41 nibbles
    # are 16 bytes per column packing rows (2r, 2r+1).
    if cb == 8704:
        s = _bf16_to_f32(u16(0, 512)).reshape(p, u, GROUPS, ROW_BLOCK)
        q = b[..., 512:].view(np.int8).reshape(p, u, COL_BLOCK, ROW_BLOCK)
        q = q.transpose(0, 1, 3, 2).astype(np.float32)
        w = expand(s) * q
    elif cb == 5120:
        s = _bf16_to_f32(u16(0, 512)).reshape(p, u, GROUPS, ROW_BLOCK)
        m = _bf16_to_f32(u16(512, 1024)).reshape(p, u, GROUPS, ROW_BLOCK)
        qb = b[..., 1024:].reshape(p, u, COL_BLOCK, ROW_BLOCK // 2)
        q = np.stack([(qb & 0x0F), (qb >> 4)], axis=-1).reshape(p, u, COL_BLOCK, ROW_BLOCK)
        q = q.transpose(0, 1, 3, 2).astype(np.float32)
        w = expand(s) * q + expand(m)
    else:
        raise ValueError(f"chunk {cb}")
    return w.transpose(0, 2, 1, 3).reshape(p * ROW_BLOCK, u * COL_BLOCK)


class Weights:
    def __init__(self, path: pathlib.Path):
        from safetensors import safe_open
        self._f = safe_open(str(path), framework="pt")
        self._cache = {}

    def get(self, name: str) -> torch.Tensor:
        """bf16 tensor, canonical shape [rows, cols] or [n].  Cached (bf16)."""
        t = self._cache.get(name)
        if t is not None:
            return t
        sl = self._f.get_slice(name)
        dtype = sl.get_dtype()
        raw = self._f.get_tensor(name)
        if dtype in ("BF16", "F32", "F16"):
            t = raw.to(torch.bfloat16)
        else:
            shape = sl.get_shape()
            blob = raw.numpy()
            # quantized tensors are always 2-D matrices; rows/cols from block count.
            nblocks, cbytes = blob.shape
            u = None
            # rows x cols unknown from shape alone: store (cols, rows) alongside
            t = ("I8", blob, tuple(shape))
            return self._decode(name, t)
        self._cache[name] = t.contiguous()
        return self._cache[name]

    def _decode(self, name, t):
        # Q4NX shapes are [rows/32 * cols/256, chunk_bytes]; we need cols (multiple
        # of 256).  The caller only asks for names whose [rows, cols] are known
        # from config: the converter wrote blocks in row-block-major order, so
        # rows and cols cannot be inferred from the 2-D blob when rows==... .
        raise NotImplementedError


class QT:  # Q4NX tensor accessor with explicit geometry
    def __init__(self, path: pathlib.Path):
        from safetensors import safe_open
        self._f = safe_open(str(path), framework="pt")
        self._cache = {}

    def raw_meta(self, name: str):
        sl = self._f.get_slice(name)
        return sl.get_dtype(), sl.get_shape()

    def dense(self, name: str, rows: int, cols: int | None = None) -> torch.Tensor:
        """Returns bf16 tensor: [rows, cols] for cols given, else [n]."""
        key = name
        t = self._cache.get(key)
        if t is None:
            dtype, shape = self.raw_meta(name)
            raw = self._f.get_tensor(name)
            if dtype in ("BF16", "F32", "F16"):
                t = raw.to(torch.bfloat16)
            else:
                blob = raw.numpy()
                t = torch.from_numpy(dequant_blob(blob, rows, cols)).to(torch.bfloat16)
            self._cache[key] = t
        if cols is not None:
            return t.reshape(rows, cols)
        return t.reshape(-1)


class GGUFWeights:
    """Same interface as QT but dequantizes the source GGUF weights (float exactness
    reference, removes the Q4_K_M -> Q4_1 requantization noise of our Q4NX package)."""

    def __init__(self, gguf_path: pathlib.Path):
        import os
        from gguf import GGUFReader, dequantize
        self._dequant = dequantize
        self._reader = GGUFReader(str(gguf_path))
        # reuse the project's converter to get the gguf <-> q4nx name mapping
        oldcwd = os.getcwd()
        sys.path.insert(0, str(ROOT / "src" / "converter"))
        os.chdir(ROOT / "src" / "converter")
        from q4nx.models.dory2 import Dory2 as Conv
        conv = Conv(self._reader)
        os.chdir(oldcwd)
        self._rev = {q: g for g, q in conv.forward_name_map.items() if g in conv.gguf_tensors}
        self._tensors = {}
        for t in self._reader.tensors:
            self._tensors[t.name] = t
        self._cache = {}

    def dense(self, name: str, rows: int, cols: int | None = None) -> torch.Tensor:
        t = self._cache.get(name)
        if t is None:
            gname = self._rev[name]
            gt = self._tensors[gname]
            w = np.squeeze(np.asarray(self._dequant(gt.data, gt.tensor_type)))
            t = torch.from_numpy(np.ascontiguousarray(w)).to(torch.bfloat16)
            self._cache[name] = t
        if cols is not None:
            return t.reshape(rows, cols)
        return t.reshape(-1)


# --------------------------------------------------------------------------- model
class Dory2:
    def __init__(self, loops: int = 4, cache: bool = True, source: str = "q4nx"):
        self.cfg = json.loads((HF / "config.json").read_text())
        c = self.cfg
        self.H = c["hidden_size"]
        self.V = c["vocab_size"]
        self.L_in, self.L_rec, self.L_out = c["n_input_layers"], c["n_recurrent_layers"], c["n_output_layers"]
        self.max_loops = c["loop_conditioning_max_loops"]
        self.K = loops
        self.nc = c["loop_conditioning_hidden_size"]
        self.nh, self.nkv, self.hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.hv, self.sv = c["linear_num_value_heads"], c["linear_value_head_dim"]
        self.hk, self.sk = c["linear_num_key_heads"], c["linear_key_head_dim"]
        self.m = c["linear_num_householder"]
        self.kd = self.hk * self.sk            # 512
        self.vd = self.hv * self.sv            # 3072
        self.cd = self.m * self.vd + (self.m + 1) * self.kd   # 11264
        self.eps = c["rms_norm_eps"]
        self.kind = {"linear_attention": "M", "full_attention": "*", "mlp": "-"}
        self.pattern = [self.kind[t] for t in c["layer_types"]]
        if source == "gguf":
            self.w = GGUFWeights(GGUF_FILE)
        else:
            self.w = QT(Q4NX_FILE)
        self.cache = cache
        self._logs = []
        self.embed = self.w.dense("model.embed_tokens.weight", self.V, self.H)  # bf16, row lookup

    # -- math helpers --------------------------------------------------------
    def lin(self, x, name, rows, cols, layer=None):
        w = self.w.dense(name, rows, cols).to(torch.float32)
        return x @ w.T

    def lin_b(self, x, name, rows, cols, bias_name, bias_n):
        y = x @ self.w.dense(name, rows, cols).to(torch.float32).T
        return y + self.w.dense(bias_name, bias_n).to(torch.float32)

    @staticmethod
    def rms(x, w, eps):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w.to(torch.float32)

    # -- loop condition ------------------------------------------------------
    def condition(self, progress: float, budget: float) -> torch.Tensor:
        half = self.nc // 2
        freq = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(100.0) / half))

        def emb(v):
            a = 100.0 * v * freq
            return torch.cat([torch.cos(a), torch.sin(a)], 0)
        c = torch.cat([emb(progress), emb(budget)], 0)[None]
        h = F.silu(self.lin_b(c, "model.loop_conditioner.mlp.0.weight", self.nc, 2 * self.nc,
                              "model.loop_conditioner.mlp.0.bias", self.nc))
        return self.lin_b(h, "model.loop_conditioner.mlp.2.weight", self.nc, self.nc,
                          "model.loop_conditioner.mlp.2.bias", self.nc)[0]

    # -- full attention (NoPE, GQA, causal) ----------------------------------
    def full_attn(self, x, i):
        L, H = x.shape[0], self.H
        pref = f"model.layers.{i}.attn."
        q = (x @ self.w.dense(pref + "q_proj.weight", self.nh * self.hd, H).float().T).reshape(L, self.nh, self.hd)
        k = (x @ self.w.dense(pref + "k_proj.weight", self.nkv * self.hd, H).float().T).reshape(L, self.nkv, self.hd)
        v = (x @ self.w.dense(pref + "v_proj.weight", self.nkv * self.hd, H).float().T).reshape(L, self.nkv, self.hd)
        rep = self.nh // self.nkv
        k = k.repeat_interleave(rep, dim=1)  # [L, nh, hd]
        v = v.repeat_interleave(rep, dim=1)
        qh = q.transpose(0, 1)  # [nh, L, hd]
        kh = k.transpose(0, 1)
        vh = v.transpose(0, 1)
        scores = (qh @ kh.transpose(1, 2)) / math.sqrt(self.hd)
        mask = torch.triu(torch.full((L, L), float("-inf")), diagonal=1)
        p = torch.softmax(scores + mask, dim=-1)
        o = (p @ vh).transpose(0, 1).reshape(L, self.nh * self.hd)
        return o @ self.w.dense(pref + "o_proj.weight", H, H).float().T

    # -- gated delta product mixer -------------------------------------------
    def gdp(self, x, i):
        L, H = x.shape[0], self.H
        pref = f"model.layers.{i}."
        q = x @ self.w.dense(pref + "attn.q_proj.weight", self.kd, H).float().T           # [L, 512]
        k = x @ self.w.dense(pref + "attn.k_proj.weight", self.m * self.kd, H).float().T  # [L, 1536]
        v = x @ self.w.dense(pref + "attn.v_proj.weight", self.m * self.vd, H).float().T  # [L, 9216]
        z = x @ self.w.dense(pref + "attn.z_proj.weight", self.vd, H).float().T           # [L, 3072]
        mixed = torch.cat([v, k, q], dim=1)                                                # [L, cd]
        convw = self.w.dense(pref + "mixer.conv1d.weight", self.cd, self.m_conv()).float() # [cd, 4]
        # causal depthwise conv, zero history, then SiLU
        mx = mixed.T.unsqueeze(0)  # [1, cd, L]
        cm = F.conv1d(F.pad(mx, (3, 0)), convw.unsqueeze(1), groups=self.cd)  # [1, cd, L]
        conv = F.silu(cm)[0].T     # [L, cd]
        # sections: v (m*vd), k (m*kd), q (1*kd)
        vs = conv[:, : self.m * self.vd].reshape(L, self.m * self.hv, self.sv)
        ks = conv[:, self.m * self.vd: self.m * (self.vd + self.kd)].reshape(L, self.m * self.hk, self.sk)
        qs = conv[:, self.m * (self.vd + self.kd):].reshape(L, 1, self.hk, self.sk)[:, 0]

        def l2n(t):
            return t * torch.rsqrt(t.pow(2).sum(-1, keepdim=True) + 1e-6)
        qn = l2n(qs)  # [L, hk, sk]
        kn = l2n(ks)  # [L, m*hk, sk]
        # repeat heads hk -> hv (ratio hv/hk = 12, consecutive)
        ratio = self.hv // self.hk
        qr = qn.repeat_interleave(ratio, dim=1)  # [L, hv, sk]
        kr = kn.repeat_interleave(ratio, dim=1).reshape(L, self.m, self.hv, self.sk)
        vr = vs.reshape(L, self.m, self.hv, self.sv)
        a = x @ self.w.dense(pref + "mixer.a_proj.weight", self.hv, H).float().T + self.w.dense(pref + "mixer.dt_bias", self.hv).float()
        g = F.softplus(a) * self.w.dense(pref + "mixer.ssm_a", self.hv).float()  # [L, hv], negative
        beta = torch.sigmoid(x @ self.w.dense(pref + "mixer.b_proj.weight", self.m * self.hv, H).float().T)
        beta = beta.reshape(L, self.m, self.hv)
        # recurrence: state S[h] is [sv, sk] (j value row, i key col)
        S = torch.zeros(self.hv, self.sv, self.sk)
        out = torch.zeros(L, self.hv, self.sv)
        scale = 1.0 / math.sqrt(self.sk)
        for t in range(L):
            for s in range(self.m):
                if s == 0:
                    S = S * torch.exp(g[t]).view(self.hv, 1, 1)
                # pred[j] = dot(S[j,:], k); S[j,:] is [sk]
                delta = (vr[t, s] - torch.einsum("hji,hi->hj", S, kr[t, s])) * beta[t, s].view(self.hv, 1)  # [hv, sv]
                S = S + kr[t, s].unsqueeze(1) * delta.unsqueeze(2)  # S[j,i] += k[i]*delta[j]
                if s == self.m - 1:
                    out[t] = torch.einsum("hji,hi->hj", S, qr[t]) * scale
        o = out.reshape(L, self.vd) * F.silu(z)
        # RMS over groups of hv/hk=12 value heads (384 values), then weight [3072]
        o3 = o.reshape(L, self.hk, self.vd // self.hk)
        o3 = o3 * torch.rsqrt(o3.pow(2).mean(-1, keepdim=True) + self.eps)
        o = o3.reshape(L, self.vd) * self.w.dense(pref + "mixer.norm.weight", self.vd).float()
        return o @ self.w.dense(pref + "mixer.out_proj.weight", H, self.vd).float().T

    @staticmethod
    def m_conv():
        return 4

    def mlp(self, x, i):
        pref = f"model.layers.{i}.ffn."
        up = x @ self.w.dense(pref + "up_proj.weight", 12288, self.H).float().T
        return F.relu(up).pow(2) @ self.w.dense(pref + "down_proj.weight", self.H, 12288).float().T

    # -- one block (input / recurrent / output) ------------------------------
    def layer(self, x, i, cond, resid=True):
        p = self.pattern[i]
        pref = f"model.layers.{i}."
        residual = x
        cur = self.rms(x, self.w.dense(pref + "input_layernorm.weight", self.H), self.eps)
        gate = None
        if cond is not None:
            lc = pref + "loop_conditioning."
            gamma = self.lin(cond[None], lc + "gamma_head.weight", self.H, self.nc, i)[0] \
                + self.w.dense(lc + "gamma_head.bias", self.H).float()
            b = self.lin(cond[None], lc + "beta_head.weight", self.H, self.nc, i)[0] \
                + self.w.dense(lc + "beta_head.bias", self.H).float()
            cur = cur * (1.0 + gamma) + b
            if self.w.dense(lc + "adapter_gate.weight", self.nc, self.nc).shape[0] and True:
                ag = cond @ self.w.dense(lc + "adapter_gate.weight", self.nc, self.nc).float().T \
                    + self.w.dense(lc + "adapter_gate.bias", self.nc).float()
                ad = cur @ self.w.dense(lc + "down_proj.weight", self.nc, self.H).float().T  # [L, 256]
                ad = ad * ag
                cur = cur + ad @ self.w.dense(lc + "up_proj.weight", self.H, self.nc).float().T
            # ggml_scale_bias(linear(gate, c), 1, 1) = 1 + linear(gate, c): multiplicative
            # gate with no sigmoid (same convention as the seam exit gate).
            gate = 1.0 + (cond @ self.w.dense(lc + "gate_head.weight", self.H, self.nc).float().T
                          + self.w.dense(lc + "gate_head.bias", self.H).float())
        if p == "-":
            cur = self.mlp(cur, i)
        elif p == "*":
            cur = self.full_attn(cur, i)
        else:
            cur = self.gdp(cur, i)
        if gate is not None:
            cur = cur * gate
        out = residual + cur
        import os
        if os.environ.get("DORY2_DEBUG"):
            with torch.no_grad():
                print(f"    layer {i:>2} {p} in_norm={residual.float().norm(dim=-1).mean():.3f} "
                      f"mid_norm={cur.float().norm(dim=-1).mean():.3f} out_norm={out.float().norm(dim=-1).mean():.3f} "
                      f"out_max={out.float().abs().max():.3f}", flush=True)
        return out

    def cond_opt(self, i):
        """loop_conditioning tensors are missing on input layers (i < n_input)."""
        return i >= self.L_in

    # -- full forward --------------------------------------------------------
    def forward(self, ids: list[int]):
        t0 = time.time()
        H = self.H
        x = self.embed[torch.tensor(ids)].float()  # [L, H]
        for i in range(self.L_in):
            x = self.layer(x, i, None)
        h_in = x
        state = x
        budget = min(self.K, self.max_loops) / self.max_loops
        conds = [self.condition((k + 1) / self.K, budget) for k in range(self.K)]
        alpha = F.softplus(self.w.dense("model.state_update.base_alpha_raw", H).float())
        for k in range(self.K):
            c = conds[k]
            loop_input = state + h_in
            cur = loop_input
            if k > 0:
                scale = 1.0 + (c @ self.w.dense("model.loop_seam.entry_gamma.weight", H, self.nc).float().T
                               + self.w.dense("model.loop_seam.entry_gamma.bias", H).float())
                beta = c @ self.w.dense("model.loop_seam.entry_beta.weight", H, self.nc).float().T \
                    + self.w.dense("model.loop_seam.entry_beta.bias", H).float()
                cur = self.rms(cur, self.w.dense("model.loop_seam.entry_norm.weight", H), self.eps) * scale + beta
                mixg = c @ self.w.dense("model.loop_seam.input_mix.weight", H, self.nc).float().T \
                    + self.w.dense("model.loop_seam.input_mix.bias", H).float()
                cur = cur + h_in * mixg
            for j in range(self.L_rec):
                cur = self.layer(cur, self.L_in + j, c)
            su = loop_input @ self.w.dense("model.state_update.proj.weight", H, H).float().T \
                + self.w.dense("model.state_update.proj.bias", H).float()
            sb = torch.sigmoid(su) * alpha
            new_state = state + sb * (cur - state)
            eg = c @ self.w.dense("model.loop_seam.exit_gate.weight", H, self.nc).float().T \
                + self.w.dense("model.loop_seam.exit_gate.bias", H).float() + (1.0 if k == 0 else 0.0)
            gate = eg  # ggml_scale_bias(linear, 1, k==0): linear + (1 if k==0), no sigmoid
            state = state + (new_state - state) * gate
            self._logs.append(f"loop {k+1}/{self.K} done t={time.time()-t0:.1f}s")
            print(self._logs[-1], flush=True)
        cur = state
        c_out = conds[-1]
        for j in range(self.L_out):
            cur = self.layer(cur, self.L_in + self.L_rec + j, c_out)
        cur = self.rms(cur, self.w.dense("model.norm.weight", H), self.eps)
        # only last position needed
        w = self.w.dense("lm_head.weight", self.V, H).to(torch.float32)
        logits = cur[-1] @ w.T
        return logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--tokens", default=None, help="comma separated token ids (overrides prompt)")
    ap.add_argument("--loops", type=int, default=4)
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--out", default=None, help="save top logprobs to json")
    ap.add_argument("--source", choices=["q4nx", "gguf"], default="q4nx")
    a = ap.parse_args()

    if a.tokens:
        ids = [int(x) for x in a.tokens.split(",")]
    else:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(str(HF / "tokenizer.json"))
        enc = tok.encode(a.prompt, add_special_tokens=False)
        ids = enc.ids
    print("tokens:", ids, flush=True)
    m = Dory2(loops=a.loops, source=a.source)
    t0 = time.time()
    logits = m.forward(ids)
    print(f"forward {time.time()-t0:.1f}s", flush=True)
    lp = torch.log_softmax(logits, dim=-1)
    vals, idx = torch.topk(lp, a.top)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(HF / "tokenizer.json"))
    res = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        s = tok.decode([i])
        res.append({"id": i, "token": s, "logprob": v})
        print(f"  {v:9.5f}  {i:6d}  {s!r}")
    if a.out:
        pathlib.Path(a.out).write_text(json.dumps({"ids": ids, "top": res}, ensure_ascii=False))


if __name__ == "__main__":
    main()
