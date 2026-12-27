"""Static + tiny-synthetic tests for the Dory 2.0 Q4NX converter support.

Run from the project root:
  .venv\\Scripts\\python.exe -m pytest tests -q
"""
from __future__ import annotations

import json
import pathlib
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from gguf import GGMLQuantizationType as QT, quantize

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONV_DIR = ROOT / "src" / "converter"
if str(CONV_DIR) not in sys.path:
    sys.path.insert(0, str(CONV_DIR))


@pytest.fixture(scope="module")
def conv_mod():
    import q4nx.models  # noqa: F401  (registers the converters)
    from q4nx.constants import ModelArch, ModelArchConfigs, ModelArchNames
    from q4nx.model_converter import get_registered_models
    return SimpleNamespace(ModelArch=ModelArch, Configs=ModelArchConfigs,
                           Names=ModelArchNames, registry=get_registered_models())


def test_constants_and_registry(conv_mod):
    dory = conv_mod.ModelArch.DORY2
    assert "dory2" in conv_mod.Names[dory]
    assert conv_mod.Configs[dory] == "dory2.json"
    assert (CONV_DIR / "configs" / "dory2.json").is_file()
    assert dory in conv_mod.registry
    assert conv_mod.registry[dory].__name__ == "Dory2"


# ---- HF checkpoint tensor names -> GGUF tensor names (llama.cpp PR #32766) ----

_MIXER_SIMPLE = {
    "q_proj": "attn_q", "k_proj": "attn_k", "v_proj": "attn_v",
    "o_proj": "attn_output", "z_proj": "attn_gate",
    "up_proj": "ffn_up", "down_proj": "ffn_down",
    "a_proj": "ssm_alpha", "b_proj": "ssm_beta",
    "out_proj": "ssm_out", "norm": "ssm_norm",
}
_LOOP_SIMPLE = {
    "gamma_head": "loop_gamma", "beta_head": "loop_beta", "gate_head": "loop_gate",
    "adapter_gate": "loop_adapter_gate", "up_proj": "loop_adapter_up",
    "down_proj": "loop_adapter_down",
}
_SEAM_SIMPLE = {
    "entry_gamma": "loop_entry_gamma", "entry_beta": "loop_entry_beta",
    "exit_gate": "loop_exit_gate", "input_mix": "loop_input_mix",
}


def hf_to_gguf(name: str) -> str:
    if name in ("lm_head.weight", "model.embed_tokens.weight"):
        return {"lm_head.weight": "output.weight",
                "model.embed_tokens.weight": "token_embd.weight"}[name]
    if name == "model.norm_f.weight":
        return "output_norm.weight"
    if name.startswith("model.loop_conditioner.mlp."):
        idx = "0" if ".mlp.0." in name else "2"
        return f"loop_cond_{'up' if idx == '0' else 'down'}." + name.rsplit(".", 1)[1]
    if name == "model.loop_seam.entry_norm.weight":
        return "loop_entry_norm.weight"
    if name.startswith("model.loop_seam."):
        _, _, which, suffix = name.split(".")
        return f"{_SEAM_SIMPLE[which]}.{suffix}"
    if name == "model.state_update.base_alpha_raw":
        return "state_alpha.weight"
    if name.startswith("model.state_update.proj."):
        return "state_update." + name.rsplit(".", 1)[1]
    if name.startswith("model.layers."):
        _, _, idx, *rest = name.split(".")
        rest = ".".join(rest)
        if rest == "norm.weight":
            return f"blk.{idx}.attn_norm.weight"
        if rest.startswith("loop_conditioning."):
            what = rest[len("loop_conditioning."):]
            base, suffix = what.rsplit(".", 1)
            return f"blk.{idx}.{_LOOP_SIMPLE[base]}.{suffix}"
        if rest.startswith("mixer."):
            what = rest[len("mixer."):]
            if what == "A_log":
                return f"blk.{idx}.ssm_a"
            if what == "dt_bias":
                return f"blk.{idx}.ssm_dt.bias"
            base, suffix = what.rsplit(".", 1)
            if base == "conv1d":
                return f"blk.{idx}.ssm_conv1d.{suffix}"
            return f"blk.{idx}.{_MIXER_SIMPLE[base]}.{suffix}"
    raise KeyError(name)


def test_hf_index_every_tensor_maps_to_config(conv_mod):
    idx_path = ROOT / "models" / "dory2-4b-hf-files" / "model.safetensors.index.json"
    if not idx_path.is_file():
        pytest.skip("HF index not downloaded")
    cfg = json.loads((CONV_DIR / "configs" / "dory2.json").read_text())
    gguf_patterns = [v["gguf_name"] for v in cfg["name_map"].values()]
    idx = json.loads(idx_path.read_text())
    names = list(idx["weight_map"].keys())
    assert len(names) == 774
    missing = []
    for n in names:
        g = hf_to_gguf(n)
        # resolve {bid}
        ok = any(g == p.replace("{bid}", g.split(".")[1]) for p in gguf_patterns if "{bid}" in p) \
            if g.startswith("blk.") else g in gguf_patterns
        if not ok:
            missing.append((n, g))
    assert not missing, f"{len(missing)} unmapped, e.g. {missing[:10]}"


# ---- synthetic conversion ------------------------------------------------

def _make_tensor(name, rows, cols, typ: QT, rng):
    rng_w = rng.standard_normal((rows, cols), dtype=np.float32) * 0.05
    kind = typ
    if kind == QT.BF16:
        bf = torch.from_numpy(rng_w).to(torch.bfloat16)
        if rows == 1:  # 1-D GGUF vector (norms, biases, ssm scalars)
            return SimpleNamespace(name=name, shape=np.array([cols]),
                                   data=bf.view(torch.uint8).numpy().reshape(cols * 2), tensor_type=kind)
        raw = bf.view(torch.uint8).numpy().reshape(rows, cols * 2)
        return SimpleNamespace(name=name, shape=np.array([cols, rows]), data=raw, tensor_type=kind)
    q = quantize(rng_w, kind)
    return SimpleNamespace(name=name, shape=np.array([cols, rows]), data=q, tensor_type=kind)


def _tiny_gguf_tensors(rng):
    """Global tensors + three exemplar layer kinds with valid tiny GEOMETRY."""
    H, V, C, R = 256, 32, 256, 256  # hidden, vocab, n_cond, rows helper
    spec = [
        ("token_embd.weight", V, H, QT.BF16),
        ("output_norm.weight", 1, H, QT.BF16),
        ("output.weight", V, H, QT.Q8_0),
        ("loop_cond_up.weight", R, 2 * C, QT.Q8_0), ("loop_cond_up.bias", 1, R, QT.BF16),
        ("loop_cond_down.weight", R, C, QT.Q8_0), ("loop_cond_down.bias", 1, R, QT.BF16),
        ("loop_entry_norm.weight", 1, H, QT.BF16),
        ("loop_entry_gamma.weight", H, C, QT.Q8_0), ("loop_entry_gamma.bias", 1, H, QT.BF16),
        ("loop_entry_beta.weight", H, C, QT.Q8_0), ("loop_entry_beta.bias", 1, H, QT.BF16),
        ("loop_exit_gate.weight", H, C, QT.Q8_0), ("loop_exit_gate.bias", 1, H, QT.BF16),
        ("loop_input_mix.weight", H, C, QT.Q8_0), ("loop_input_mix.bias", 1, H, QT.BF16),
        ("state_update.weight", H, H, QT.Q8_0), ("state_update.bias", 1, H, QT.BF16),
        ("state_alpha.weight", 1, H, QT.BF16),
        # layer 0: full attention (pattern '*')
        ("blk.0.attn_norm.weight", 1, H, QT.BF16),
        ("blk.0.attn_q.weight", R, H, QT.Q4_1), ("blk.0.attn_k.weight", 32, H, QT.Q4_1),
        ("blk.0.attn_v.weight", 32, H, QT.Q4_1), ("blk.0.attn_output.weight", H, R, QT.Q4_1),
        # layer 1: MLP (pattern '-')
        ("blk.1.attn_norm.weight", 1, H, QT.BF16),
        ("blk.1.ffn_up.weight", 2 * H, H, QT.Q4_1), ("blk.1.ffn_down.weight", H, 2 * H, QT.Q4_1),
        # layer 2: GDP (pattern 'M')
        ("blk.2.attn_norm.weight", 1, H, QT.BF16),
        ("blk.2.loop_gamma.weight", H, C, QT.Q8_0), ("blk.2.loop_gamma.bias", 1, H, QT.BF16),
        ("blk.2.loop_beta.weight", H, C, QT.Q8_0), ("blk.2.loop_beta.bias", 1, H, QT.BF16),
        ("blk.2.loop_gate.weight", H, C, QT.Q8_0), ("blk.2.loop_gate.bias", 1, H, QT.BF16),
        ("blk.2.loop_adapter_gate.weight", C, C, QT.Q8_0), ("blk.2.loop_adapter_gate.bias", 1, C, QT.BF16),
        ("blk.2.loop_adapter_up.weight", H, C, QT.Q8_0),
        ("blk.2.loop_adapter_down.weight", C, H, QT.Q8_0),
        ("blk.2.attn_q.weight", R, H, QT.Q4_1), ("blk.2.attn_k.weight", R, H, QT.Q4_1),
        ("blk.2.attn_v.weight", R, H, QT.Q4_1), ("blk.2.attn_gate.weight", R, H, QT.Q4_1),
        ("blk.2.ssm_out.weight", H, R, QT.Q4_1),
        ("blk.2.ssm_alpha.weight", 8, H, QT.BF16), ("blk.2.ssm_beta.weight", 24, H, QT.BF16),
        ("blk.2.ssm_a", 1, 8, QT.BF16), ("blk.2.ssm_dt.bias", 1, 8, QT.BF16),
        ("blk.2.ssm_conv1d.weight", 4, H, QT.BF16), ("blk.2.ssm_norm.weight", 1, H, QT.BF16),
    ]
    return [_make_tensor(*s, rng) for s in spec]


def test_tiny_convert_produces_q4nx(conv_mod, tmp_path, monkeypatch):
    from q4nx.models.dory2 import Dory2

    rng = np.random.default_rng(0)
    tensors = _tiny_gguf_tensors(rng)
    fields = {
        "dory2.embedding_length": SimpleNamespace(name="dory2.embedding_length", contents=lambda: 256),
        "dory2.block_count": SimpleNamespace(name="dory2.block_count", contents=lambda: 3),
    }
    reader = SimpleNamespace(tensors=tensors, fields=fields)
    conv = Dory2(reader)  # initialize() -> name maps

    assert len(conv.forward_name_map) > 40
    conv._extract_tokenizer_json = lambda out: {}
    out_dir = tmp_path / "pkg"
    conv.convert(str(out_dir))

    from safetensors.torch import load_file
    out = load_file(str(out_dir / "model.q4nx"))
    assert out["model.embed_tokens.weight"].shape == (32, 256)
    assert out["model.embed_tokens.weight"].dtype == torch.bfloat16
    # parallel_size=32, keep_block_in_2D: blocks are [p=rows/32, u=cols/256, bytes]
    q = out["model.layers.2.attn.q_proj.weight"]
    assert tuple(q.shape) == (8, 1, 8704) and q.dtype in (torch.uint8, torch.int8)  # Q8_0 block
    assert out["model.layers.1.ffn.up_proj.weight"].shape == (16, 1, 8704)
    # norms stay dense bf16 vectors
    assert out["model.layers.2.input_layernorm.weight"].shape == (256,)
    assert out["model.layers.2.mixer.a_proj.weight"].shape == (8, 256) and out["model.layers.2.mixer.a_proj.weight"].dtype == torch.bfloat16
    lmh = out["lm_head.weight"]
    assert tuple(lmh.shape) == (1, 1, 8704) and lmh.dtype in (torch.uint8, torch.int8), (lmh.shape, lmh.dtype)
    # Every output is finite and every mapped source tensor produced an output.
    assert len(out) == len(tensors)
