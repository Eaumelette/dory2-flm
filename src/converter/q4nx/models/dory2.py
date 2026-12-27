# Copyright (c) 2026 dory2-flm contributors.
# Dory 2.0 (NVIDIA-Nemotron-Labs-Dory2.0-4B) -> Q4NX converter.
#
# GGUF layout follows llama.cpp PR #32766 (architecture "dory2"):
#   blk.{i}.attn_q/k/v/output.weight   full-attention layers (pattern '*')
#   blk.{i}.attn_gate.weight           GDP z_proj (pattern 'M')
#   blk.{i}.ffn_up/down.weight         MLP relu2 layers (pattern '-')
#   blk.{i}.ssm_{alpha,beta,conv1d,norm,out,dt,a}   GDP mixer (pattern 'M')
#   blk.{i}.loop_{gamma,beta,gate,adapter_*}        loop conditioning (layers >= n_input)
#   loop_*, state_*                    global loop seam / state update
#
# The Q4NX tensor names are the project's own convention (configs/dory2.json).

from gguf import GGUFReader, GGMLQuantizationType, dequantize, quantize
import torch
import numpy as np
from ..model_converter import __Q4NX_Converter
from ..constants import ModelArch
from ..gguf_tensor import GGUFTensor


def _is_unquantized(t: GGMLQuantizationType) -> bool:
    return t in (GGMLQuantizationType.BF16, GGMLQuantizationType.F16, GGMLQuantizationType.F32)


class Dory2(__Q4NX_Converter, model_arch=ModelArch.DORY2):
    """Converter for Nemotron-Labs Dory 2.0 4B (looped hybrid GDP + attention)."""

    def __init__(self, gguf_reader: GGUFReader):
        self.gguf_reader = gguf_reader
        self.gguf_tensors = []
        self.initialize()

    def initialize(self):
        super().initialize()
        # `ssm_a` ships without the `.weight` suffix in llama.cpp PR #32766
        # (pattern_ssm_a = "blk\\.\\d*\\.ssm_a"); some export tools add it.
        # The config declares both spellings; drop the unused alias so a
        # missing tensor never looks like an error.
        for bid in range(self.num_layers):
            a = f"blk.{bid}.ssm_a"
            aw = f"blk.{bid}.ssm_a.weight"
            if a in self.gguf_tensors and aw in self.gguf_tensors:
                raise ValueError(f"both {a} and {aw} present in the GGUF")

    # ---- helpers -----------------------------------------------------------

    @staticmethod
    def _canonical_array(w: np.ndarray) -> np.ndarray:
        """GGUFReader exposes 4-D storage with leading singleton dims.  Squeeze it
        to the canonical dense shape: [n] for vectors and [conv_dim, k] for conv1d,
        [rows=out, cols=in] for matrices (GGUF stores [cols, rows] = ne0, ne1)."""
        a = np.squeeze(np.asarray(w))
        if a.ndim not in (1, 2):
            raise ValueError(f"unexpected dense tensor rank {a.ndim}: shape {np.asarray(w).shape}")
        return np.ascontiguousarray(a)

    def _dense_bf16(self, t: GGUFTensor) -> torch.Tensor:
        w = dequantize(t.data, t.tensor_type)
        return torch.from_numpy(self._canonical_array(w)).to(torch.bfloat16)

    @staticmethod
    def _quantize_dense(w: torch.Tensor, target: GGMLQuantizationType) -> GGUFTensor:
        """Quantize a dense canonical [rows, cols] tensor to a GGUF type via ggml's encoder."""
        w32 = np.ascontiguousarray(np.squeeze(w.to(torch.float32).numpy()))
        if w32.ndim != 2:
            raise ValueError(f"cannot quantize rank-{w32.ndim} tensor to {target.name} (shape {w32.shape})")
        data = quantize(w32, target).copy()
        rows, cols = w32.shape
        # GGUFTensor.shape follows GGUFReader: (columns, rows); data is [rows, bytes/row].
        return GGUFTensor(name="", shape=(int(cols), int(rows)), data=data, tensor_type=target)

    def _repack(self, t: GGUFTensor, target: GGMLQuantizationType) -> GGUFTensor:
        """Return a GGUFTensor whose storage is exactly `target`."""
        if t.tensor_type == target:
            return t
        if target in (GGMLQuantizationType.BF16, GGMLQuantizationType.F16, GGMLQuantizationType.F32):
            raise AssertionError("unquantized targets are handled by _dense_bf16")
        # GGUFReader shape = (ne0=cols, ne1=rows, ...); the unpack/repack helpers take columns.
        columns = int(t.shape[0])
        if t.tensor_type == GGMLQuantizationType.Q4_K and target == GGMLQuantizationType.Q4_1:
            data = GGUFTensor.repack_q4_k_as_q4_1(t.data, columns)
            return GGUFTensor(name=t.name, shape=t.shape, data=data, tensor_type=target)
        # Any other source -> dequantize to dense float, requantize with ggml's encoder.
        # (Q5_K/Q6_K/IQ*/MXFP4/... and unquantized BF16/F32 sources all take this path.)
        if _is_unquantized(t.tensor_type):
            w = dequantize(t.data, t.tensor_type)
            d = torch.from_numpy(self._canonical_array(w))
        elif t.tensor_type in (GGMLQuantizationType.Q4_0, GGMLQuantizationType.Q4_1,
                               GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q4_K,
                               GGMLQuantizationType.Q5_K, GGMLQuantizationType.Q6_K):
            w = dequantize(t.data, t.tensor_type)
            d = torch.from_numpy(self._canonical_array(w))
        else:
            # other k-quants / i-quants / MXFP4: gguf.dequantize supports them, let it raise if not.
            w = dequantize(t.data, t.tensor_type)
            d = torch.from_numpy(self._canonical_array(w))
        return self._quantize_dense(d, target)

    def _convert_tensor(self, t: GGUFTensor, target: GGMLQuantizationType) -> torch.Tensor:
        if t.name == "token_embd.weight" or target in (
                GGMLQuantizationType.BF16, GGMLQuantizationType.F16, GGMLQuantizationType.F32):
            return self._dense_bf16(t)
        if t.tensor_type == target:
            unpacked = t.unpack(target)
            return self._pack(*unpacked, tensor_type=target)
        tq = self._repack(t, target)
        unpacked = tq.unpack(tq.tensor_type)
        return self._pack(*unpacked, tensor_type=tq.tensor_type)

    # ---- entry point -------------------------------------------------------

    def convert(self, q4nx_path: str, weights_type: str = 'language'):
        if weights_type != 'language':
            raise ValueError(f"Dory 2.0 has no '{weights_type}' tower")

        self.q4nx_tensors = {}
        unmapped = [n for n in self.gguf_tensors if n not in self.forward_name_map]
        if unmapped:
            raise ValueError(f"GGUF tensors with no Q4NX mapping ({len(unmapped)}): {unmapped[:8]}")

        for name, t in self.gguf_tensors.items():
            if not self.forward_name_map[name]:
                continue
            target = self.tensor_q4nx_type_map[name]
            out_name = self.forward_name_map[name]
            out = self._convert_tensor(t, target)
            if out_name in self.q4nx_tensors:
                raise ValueError(f"duplicate Q4NX output name: {out_name}")
            self.q4nx_tensors[out_name] = out

        self._export_q4nx_tensors(q4nx_path)
        self._extract_tokenizer_json(q4nx_path)
