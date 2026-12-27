"""Round-trip check of a Dory 2.0 model.q4nx against its source GGUF.

Decodes every quantized Q4_1/Q8_0 block back to float32 (independent decoder,
following the 32x256 chunk layout of model_converter._pack_q4nx/_pack_q8nx) and
compares to gguf.dequantize of the source tensor.  BF16 tensors must match the
source dequantized values bit-for-bit after bf16 rounding.

Usage (from project root):
  .venv\\Scripts\\python.exe scripts\\verify_dory2_q4nx.py models\\X.gguf out\\dory2-q4km
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
CONV_DIR = ROOT / "src" / "converter"
for p in (str(CONV_DIR),):
    if p not in sys.path:
        sys.path.insert(0, p)

import os

os.chdir(CONV_DIR)

from gguf import GGUFReader, dequantize, GGMLQuantizationType as QT  # noqa: E402
from safetensors import safe_open  # noqa: E402
import torch  # noqa: E402
from q4nx.models.dory2 import Dory2  # noqa: E402

ROW_BLOCK, COL_BLOCK, GROUP = 32, 256, 32
GROUPS = COL_BLOCK // GROUP


def _bf16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)


def _nibbles(qb: np.ndarray) -> np.ndarray:
    lo = (qb & 0x0F).astype(np.float32)
    hi = (qb >> 4).astype(np.float32)
    return np.stack([lo, hi], axis=-1).reshape(*qb.shape[:-1], ROW_BLOCK)


def dequant_q4nx(blob: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """blob: uint8/int8 [p*u, chunk_bytes] -> float32 [rows, cols]."""
    p, u = rows // ROW_BLOCK, cols // COL_BLOCK
    b = np.ascontiguousarray(blob).view(np.uint8).reshape(p, u, -1)
    cbytes = b.shape[-1]

    def u16(lo, hi):
        return np.ascontiguousarray(b[..., lo:hi]).view(np.uint16)

    # Scale/min layout: (group=8, row=32) flattened, group-major (full 32-row block).
    # Quant layout (parallel_size=16): two 16-row planes, each plane laid out
    # (col=256, row_in_plane=16) -- q8: one int8 per element; q41: 8 bytes per
    # column, low nibble = even row, high nibble = odd row.  Rows are reassembled
    # as row = plane * 16 + row_in_plane.
    def expand(v):  # (p, u, group=8, row=32) -> (p, u, row=32, col=256)
        return np.repeat(v.transpose(0, 1, 3, 2), GROUP, axis=3)

    # parallel_size=32: q8 qs is [col=256][row=32] row-fastest; q41 packs rows
    # (2r, 2r+1) per byte, 16 bytes per column.
    if cbytes == 8704:  # q80: scales 512 B, int8 data 8192 B
        s = _bf16_to_f32(u16(0, 512)).reshape(p, u, GROUPS, ROW_BLOCK)
        q = b[..., 512:].view(np.int8).reshape(p, u, COL_BLOCK, ROW_BLOCK)
        q = q.transpose(0, 1, 3, 2).astype(np.float32)
        w = expand(s) * q
    elif cbytes == 5120:  # q41: scales 512 B, mins 512 B, nibbles 4096 B
        s = _bf16_to_f32(u16(0, 512)).reshape(p, u, GROUPS, ROW_BLOCK)
        m = _bf16_to_f32(u16(512, 1024)).reshape(p, u, GROUPS, ROW_BLOCK)
        qb = b[..., 1024:].reshape(p, u, COL_BLOCK, ROW_BLOCK // 2)
        q = np.stack([(qb & 0x0F), (qb >> 4)], axis=-1).reshape(p, u, COL_BLOCK, ROW_BLOCK)
        q = q.transpose(0, 1, 3, 2).astype(np.float32)
        w = expand(s) * q + expand(m)
    else:
        raise ValueError(f"unsupported chunk size {cbytes}")
    # (p, u, row, col) -> (p, row, u, col) -> (rows, cols)
    return w.transpose(0, 2, 1, 3).reshape(p * ROW_BLOCK, u * COL_BLOCK)


def main():
    def _abs(p: str) -> pathlib.Path:
        q = pathlib.Path(p)
        return q if q.is_absolute() else (ROOT / q).resolve()

    gguf_path = _abs(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "models/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
    pkg_dir = _abs(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "out/dory2-q4km"
    reader = GGUFReader(str(gguf_path))
    conv = Dory2(reader)
    q4nx_path = pkg_dir / "model.q4nx"

    def canon(w):
        a = np.squeeze(np.asarray(w))
        return a

    stats = []
    worst = []
    with safe_open(str(q4nx_path), framework="pt") as f:
        keys = set(f.keys())
        missing = [conv.forward_name_map[g] for g in conv.gguf_tensors if conv.forward_name_map[g] not in keys]
        if missing:
            print(f"MISSING in q4nx: {len(missing)} {missing[:5]}")
            return 1

        for i, (gname, t) in enumerate(conv.gguf_tensors.items()):
            qname = conv.forward_name_map[gname]
            sl = f.get_slice(qname)
            dtype = sl.get_dtype()
            shape = sl.get_shape()
            src = canon(dequantize(t.data, t.tensor_type)).astype(np.float32)
            if dtype in ("BF16", "F32"):
                got = f.get_tensor(qname).to(torch.float32).numpy()
                if got.shape != src.shape:
                    got = got.reshape(src.shape)
                # BF16 targets must equal the source rounded once to bf16.
                src = torch.from_numpy(src).to(torch.bfloat16).to(torch.float32).numpy()
                diff = np.abs(got - src)
                cos = 1.0 if diff.max() == 0 else float((got.ravel() @ src.ravel()) / (np.linalg.norm(got) * np.linalg.norm(src) + 1e-30))
                rec = (cos, float(diff.max()), gname, dtype, shape)
            elif dtype == "I8":
                blob = f.get_tensor(qname).numpy()
                # canonical 2-D matrix: rows = ne1, cols = ne0
                cols, rows = int(t.shape[0]), int(t.shape[1])
                if src.shape != (rows, cols):
                    print("shape mismatch", gname, src.shape, (rows, cols))
                    return 1
                got = dequant_q4nx(blob, rows, cols)
                diff = np.abs(got - src)
                # cosine on row-normalised data (robust to dynamic range)
                num = float(np.sum(got.astype(np.float64) * src.astype(np.float64)))
                den = float(np.linalg.norm(got.astype(np.float64)) * np.linalg.norm(src.astype(np.float64)) + 1e-30)
                cos = num / den
                rel = float(np.linalg.norm(got - src) / (np.linalg.norm(src) + 1e-30))
                rec = (cos, float(diff.max()), gname, dtype, shape, rel, t.tensor_type.name)
            else:
                print("unexpected dtype", qname, dtype)
                return 1
            stats.append(rec)
            if dtype == "I8" and cos < 0.999:
                worst.append(rec)

    q8 = [r for r in stats if r[3] == "I8" and r[4][-1] == 8704]
    q41 = [r for r in stats if r[3] == "I8" and r[4][-1] == 5120]
    dense = [r for r in stats if r[3] != "I8"]
    # Q4_K -> Q4_1 is an exact repack (lossless) => near-perfect cosine.
    # Other sources (Q5_K/Q6_K/IQ*/Q8_0) are dequantized then requantized to 4 bits,
    # so they lose precision on top of the source quantization (~0.995 cosine).
    q41_exact = [r for r in q41 if r[6] == "Q4_K"]
    q41_requant = [r for r in q41 if r[6] != "Q4_K"]
    print(f"checked={len(stats)}  q41={len(q41)} (exact Q4_K repack={len(q41_exact)}, requantized={len(q41_requant)})"
          f"  q80={len(q8)}  dense(BF16)={len(dense)}")

    def report(label, grp, th):
        if not grp:
            return True
        cs = np.array([r[0] for r in grp])
        j = int(np.argmin(cs))
        ok = bool(cs.min() >= th and np.isfinite(cs).all())
        print(f"  {label}: n={len(grp)} min_cos={cs.min():.6f} ({grp[j][2]}) median_cos={np.median(cs):.6f} >= {th}: {'OK' if ok else 'FAIL'}")
        return ok

    ok = report("q41 exact repack (Q4_K source)", q41_exact, 0.9999)
    ok &= report("q41 requantized (Q5_K/IQ*/... source)", q41_requant, 0.99)
    ok &= report("q80", q8, 0.9999)
    dmax = max(r[1] for r in dense) if dense else 0.0
    print(f"  dense: max_abs_diff={dmax:.3e} (0 = exact bf16 rounding)")
    ok &= (dmax == 0.0)
    by_src = {}
    for r in q41_requant:
        by_src.setdefault(r[6], []).append(r[0])
    print("  requantized q41 by source:", {k: f"{len(v)} min_cos={min(v):.5f}" for k, v in sorted(by_src.items())})
    if not ok:
        print("worst q41/q80 tensors:")
        for r in sorted(worst)[:10]:
            print("   cos=%.5f max=%.4f rel=%.5f src=%s %s" % (r[0], r[1], r[5], r[6], r[2]))
    print("RESULT:", "PASS" if ok else "CHECK")
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
