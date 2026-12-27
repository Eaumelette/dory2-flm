# Draft PR for `ROCm/FastFlowLM`: Add NVIDIA Dory 2.0 4B NPU Engine (`dory2-npu`)

**Compare / 1-click PR URL:**
https://github.com/ROCm/FastFlowLM/compare/main...Eaumelette:FastFlowLM:dory2-npu

---

## Summary

This PR adds support for **NVIDIA-Nemotron-Labs-Dory2.0-4B** (looped hybrid Gated DeltaProduct + NoPE GQA attention, 52 physical layers: 14 input + 24 shared recurrent × `K=3` loops + 14 output) on **AMD Ryzen AI XDNA2 (NPU2 / Krackan)**.

### Key Features
1. **Custom AIE2P Q4_K kernels (zero-copy shared weight layout, 1.90 GB total BO)**:
   - `FLM_Xclbin/Dory2_mvm_q4k/` (v2) — 16-channel M=1 decode with backwards-compatible header flags (`FLAG_RELU2`, `FLAG_ACCUM_K4`) enabling fused `up + ReLU² + down_k4` MLP `xrt::runlist` (`0.62 ms`, `cos = 0.999998`, `lm_head` **`2.75 ms / 84.5–85.4 GB/s`**).
   - `FLM_Xclbin/Dory2_mvm8_q4k/` — 16-channel M=8 speculative verify & multi-agent decode (`cos = 0.999999`).
   - Reuse of wide Q4_K prefill GEMM (`dequant_mm_bfp16_rtm2_glu_512x512x512`) zero-copy on the same BOs.
   - Reuse of `generic_prefill_attention/attention_DH_128_GQA_1_3` as `dory2_attn_pf.xclbin` (**`43.3×` vs CPU at `L=512`**, `1.52 ms` vs `65.78 ms`, `cos = 0.999760`, `nonfinite = 0`).
   - `FLM_Xclbin/Dory2_gdp/` — 32-core full-FP32 (3-limb triangular `~6e-8`) Gated DeltaProduct recurrence kernel (`o_cos = s_cos = 1.000000, maxabs = 0.00000`) with warm switches (opt-in via `DORY2_NPU_GDP=1`).
2. **Passive low-CPU worker pool (`dory2_thread_pool.hpp`)**:
   - Eliminates MSVC OpenMP (`vcomp140.dll`) busy-wait spinning across all logical cores.
   - Zero-allocation thunk + `std::atomic` remaining counter + permanent worker IDs.
   - Real Windows CPU utilization on Ryzen AI 7 350 drops from **~95–100 % to ~7–10 %** (`DORY2_CPU_THREADS=4` default).
3. **Chunked exact `K=3` prefill (`DORY2_PREFILL_CHUNK=512`), KV trim-on-clear, & GQA group-shared attention**:
   - Slices `forward_batch` into 512-token chunks (eliminates `~290 MiB / 1k tok` float32 scratch explosion; **`32k` live RAM is `5.2 GiB` instead of `~14+ GiB`**) and keeps `gdp_batch` async NPU VKQZ overlap active for `L > 512`.
   - Shares every K/V BF16 DDR5 load across all 3 GQA query heads (`hk` outer loop with 24 ZMM accumulators): **`+21–40 %` prefill speedup** (`L=980: 73.6 → 101.6 tok/s`, `L=2436: 93.8 → 113.6 tok/s`, `L=4236: 80.1 → 101.0 tok/s`, `L=8436: 53.0 → 74.4 tok/s`).
   - Releases KV buffers `> 8192` tokens back to the OS on slot clear (`trim_kv_if_huge`).
   - Defaults to exact `K=3` prefill (`DORY2_PREFILL_LOOPS=0`) because cloning loop-0 KV/GDP into loops `1..K-1` degrades multi-token prompt recall / tool calling; `1|2` remains opt-in.
4. **Native Prefix Slot Cache (`flm_state_api` v2) & Smart Continuous Batching (`flm_batch_api` v2)**:
   - Dynamic 1024-token KV growth + `D2ST` snapshots (~54 MB at `L=209`).
   - Single-request mode retains zero-cost `n-gram` speculative decoding; 2–8 concurrent requests automatically switch to M=8 batched decode (`dory2_batch::batcher`, `DORY2_BATCH=8`).
5. **AutoModel & server wiring**:
   - `modeling_dory2.{hpp,cpp}`, `dory2_batch.hpp`, `builtin_frontends.cpp`, `builtin_backends.cpp`, `flm_backend.hpp`, `server_routes.cpp`, `rest_handler.{hpp,cpp}`, `model_list.json` (`dory2:4b`).
   - No changes to unrelated engines (`dequant.cpp` is untouched vs `main`).

### Benchmarks (AMD Ryzen AI 7 350, 8c/16t, Krackan XDNA2, Windows)
- **Solo `SOLO_FR_CHAT` / `SOLO_NGRAM`**: **`15.75`** / **`18.04 tok/s`** (`4.1–5.1 %` CPU; pure `DORY2_SPEC=0`: **`16.58 tok/s`**)
- **Prefill (`K=3` exact, chunk=512, NPU FlashAttn)**: `L=980: 193.4`, `L=2436: 195.3`, `L=4236: 194.7`, `L=8436: 191.2`, `L=15997: 180.8`, **`L=32017: 174.4 tok/s` (`183.6 s`, `4.9 GiB` post-trim)**
- **Prefix cache hit (`920/973` tokens)**: **`0.36 s` TTFT**, `15.44 tok/s` dec
- **4 concurrent sub-agents (`BATCH4`)**: **`34.73 tok/s`** agg (`6.1 %` CPU)
- **8 concurrent sub-agents (`BATCH8`)**: **`54.62 tok/s`** agg (`8.8 %` CPU)

### Verification
- Built cleanly with VS2022 (`MSVC 14.44`) + CMake (`dory2_npu.dll`, zero `VCOMP140.DLL` dependency).
- All 4 matched `.xclbin` files and `dory2.switches` built with `mlir-aie` + Peano 22 (`check_rtp: 128 RTP buffers OK`).
- Verified live via `flm serve dory2:4b --pmode turbo` and Lemonade Server (`dory2-4b-FLM`): HTTP 200 across solo spec, prefix cache HIT, `batch4` (`exact_match=True`), and `batch8`.
- `DORY2_NPU_PROBE=1` confirms `cos >= 0.99953` on prefill wide, `cos >= 0.999997` on M=1/M=8 Q4_K, and `o_cos = s_cos = 1.000000, maxabs = 0.00000` on FP32 `dory2_gdp`.
