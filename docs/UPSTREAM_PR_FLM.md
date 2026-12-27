# Draft PR for `ROCm/FastFlowLM`: Add NVIDIA Dory 2.0 4B NPU Engine (`dory2-npu`)

**Compare / 1-click PR URL:**
https://github.com/ROCm/FastFlowLM/compare/main...Eaumelette:FastFlowLM:dory2-npu

---

## Summary

This PR adds support for **NVIDIA-Nemotron-Labs-Dory2.0-4B** (looped hybrid Gated DeltaProduct + NoPE GQA attention, 52 physical layers: 14 input + 24 shared recurrent × `K=3` loops + 14 output) on **AMD Ryzen AI XDNA2 (NPU2 / Krackan)**.

### Key Features
1. **Custom AIE2P Q4_K kernels (zero-copy shared weight layout, 1.90 GB total BO)**:
   - `FLM_Xclbin/Dory2_mvm_q4k/` — 16-channel M=1 decode (`cos = 0.999997–0.999999`, `lm_head` `2.88 ms / 80.9 GB/s`).
   - `FLM_Xclbin/Dory2_mvm8_q4k/` — 16-channel M=8 speculative verify & multi-agent decode (`cos = 0.999999`).
   - Reuse of wide Q4_K prefill GEMM (`dequant_mm_bfp16_rtm2_glu_512x512x512`) zero-copy on the same BOs.
   - `FLM_Xclbin/Dory2_gdp/` — 32-core full-FP32 (3-limb triangular `~6e-8`) Gated DeltaProduct recurrence kernel (`o_cos = 1.000000, s_cos = 1.000000, maxabs = 0.00000, nonfinite = 0`) with `aie2p-launchlib` warm switches (opt-in via `DORY2_NPU_GDP=1`).
   - `FLM_Xclbin/Dory2_mvm_mix/` — legacy mixed Q4_1/Q8_0 16-ch M=1 fallback.
2. **Passive low-CPU worker pool (`dory2_thread_pool.hpp`)**:
   - Eliminates MSVC OpenMP (`vcomp140.dll`) busy-wait spinning across all logical cores.
   - Zero-allocation thunk + `std::atomic` remaining counter + permanent worker IDs.
   - Real Windows CPU utilization on Ryzen AI 7 350 drops from **~95–100 % to ~7–10 %** (`DORY2_CPU_THREADS=4` default).
3. **Optional split fast prefill (`DORY2_PREFILL_LOOPS=0` default; `1|2` opt-in)**:
   - Defaults to exact `K=3` prefill (`DORY2_PREFILL_LOOPS=0`) because cloning loop-0 KV/GDP states into loops `1..K-1` preserves 1st-token greedy logprobs but degrades multi-token prompt recall (exact file paths, JSON tool schemas) and triggers reasoning loops during tool calling.
   - Opt-in `DORY2_PREFILL_LOOPS=1|2` with `DORY2_PREFILL_TAIL=1` and `DORY2_PREFILL_LOOPS_MIN_L=32` remains available (`L=257: 126 → 215 tok/s`, `L=532: 119 → 203–219 tok/s`).
4. **Native Prefix Slot Cache (`flm_state_api` v2) & Smart Continuous Batching (`flm_batch_api` v2)**:
   - Dynamic 1024-token KV growth + `D2ST` snapshots (~54 MB at `L=209`).
   - Single-request mode retains zero-cost `n-gram` speculative decoding; 2–8 concurrent requests automatically switch to M=8 batched decode (`dory2_batch::batcher`, `DORY2_BATCH=8`).
5. **AutoModel & server wiring**:
   - `modeling_dory2.{hpp,cpp}`, `dory2_batch.hpp`, `builtin_frontends.cpp`, `builtin_backends.cpp`, `flm_backend.hpp`, `server_routes.cpp`, `rest_handler.{hpp,cpp}`, `model_list.json` (`dory2:4b`).
   - No changes to unrelated engines (`dequant.cpp` is untouched vs `main`).

### Benchmarks (AMD Ryzen AI 7 350, 8c/16t, Krackan XDNA2, Windows)
- **Solo `wl_fr_chat` / `wl_ngram`**: `7.2–9.8` / `8.7–17.3 tok/s` (`~6.8 %` CPU)
- **Prefill `L=257` / `L=532`**: `~74–126 tok/s` exact `K=3` default (`214.8` / `203.1–219.1 tok/s` with `DORY2_PREFILL_LOOPS=1` opt-in, `~9.3 %` CPU)
- **Prefix cache hit (`209/233` tokens)**: `~5.2 s` (`~7.5 %` CPU)
- **4 concurrent sub-agents (`batch4`)**: `17.0–24.3 tok/s` agg (`exact_match=True`, `~7.3 %` CPU)
- **8 concurrent sub-agents (`batch8`)**: `34.8–39.0 tok/s` agg (`~8.9–9.5 %` CPU)

### Verification
- Built cleanly with VS2022 (`MSVC 14.44`) + CMake (`dory2_npu.dll`, zero `VCOMP140.DLL` dependency).
- All 4 matched `.xclbin` files and `dory2.switches` built with `mlir-aie` + Peano 22 (`check_rtp: 128 RTP buffers OK`).
- Verified live via `flm serve dory2:4b --pmode turbo` and Lemonade Server (`dory2-4b-FLM`): HTTP 200 across solo spec, prefix cache HIT, `batch4` (`exact_match=True`), and `batch8`.
- `DORY2_NPU_PROBE=1` confirms `cos >= 0.99953` on prefill wide, `cos >= 0.999997` on M=1/M=8 Q4_K, and `o_cos = s_cos = 1.000000, maxabs = 0.00000` on FP32 `dory2_gdp`.
