# dory2-flm — NVIDIA Dory 2.0 4B on AMD Ryzen AI NPU (FastFlowLM / Lemonade)

Porting **NVIDIA-Nemotron-Labs-Dory2.0-4B** (looped hybrid **Gated DeltaProduct** + **NoPE GQA attention**, 52 physical layers = 14 input + 24 recurrent × `K=3` loops + 14 output) to **FastFlowLM (FLM)** and **Lemonade Server** on **Windows AMD Ryzen AI XDNA2 (Krackan)**.

The modified FLM engine and custom AIE2P kernels live on the upstream-ready fork branch:
**[Eaumelette/FastFlowLM (`dory2-npu`)](https://github.com/Eaumelette/FastFlowLM/tree/dory2-npu)**

## Highlights (AMD Ryzen AI 7 350, 8c/16t, Krackan XDNA2)

- **1.90 GB Q4_K weights + AWQ scaling** (`alpha=0.25, max=2.5`, logprob `" Paris"` **`−0.17627`**, `nonfinite=0`).
- **Custom AIE2P XDNA2 kernels** (zero-copy weight layout across all 3 GEMM kernels, zero RTP on M=1/M=8):
  - `dory2_mvm_q4k.xclbin` — 16-ch M=1 decode
  - `dory2_mvm8_q4k.xclbin` — 16-ch M=8 verify & batched multi-agent decode
  - `dory2_prefill_q4k.xclbin` — wide Q4_K prefill GEMM (`M=64..512`)
  - `dory2_gdp.xclbin` + `dory2.switches` — 32-core full-FP32 (3-limb triangular `~6e-8`) Gated DeltaProduct recurrence with control-packet warm switches (opt-in)
- **Passive low-CPU worker pool** (zero OpenMP / zero `VCOMP140.DLL`, `std::condition_variable` + fixed worker IDs): real Windows CPU dropped from **~95–100 % → `7–10 %`** (**~90 % CPU stays free** for other work).
- **Chunked prefill + GQA group-shared attention + KV trim-on-clear** (`DORY2_PREFILL_CHUNK=512` default): eliminates the `~290 MiB / 1k tok` scratch RAM explosion (`32k` context drops to **`~5.2 GiB` live RAM** vs `~14.2 GiB` unchunked), re-enables async NPU VKQZ overlap for `L > 512`, shares every K/V DDR5 load across 3 query heads (**`+21–40 %` prefill speedup**), and frees KV slots `> 8192` immediately on clear.
- **Prefix Slot Cache** (`flm_state_api` v2, `D2ST`) + **Smart Continuous Batching** (`flm_batch_api` v2, `DORY2_BATCH=8`): keeps `n-gram` speculative decoding for solo requests and automatically groups 2–8 concurrent sub-agents into one M=8 NPU pass.

## Measured Performance (`dory2-4b-FLM` on Ryzen AI 7 350)

| Workload | Throughput | Real `flm.exe` CPU% |
|---|---:|---:|
| Solo chat (`wl_fr_chat`) | `7.2–9.8 tok/s` | `~6.8 %` |
| Solo structured (`wl_ngram`, `n-gram` spec) | `8.7–17.3 tok/s` | `~6.8 %` |
| Prefill `L=2436` (exact `K=3`, chunk=512) | **`113.6 tok/s`** | `4.0 GiB` RAM |
| Prefill `L=4236` (exact `K=3`, chunk=512) | **`101.0 tok/s`** | `4.1 GiB` RAM |
| Prefill `L=8436` (exact `K=3`, chunk=512) | **`74.4 tok/s`** | `3.9 GiB` post-trim |
| Prefill `L=15997` (exact `K=3`, chunk=512) | **`50.8 tok/s`** | `4.6 GiB` live / `3.9 GiB` post-trim |
| Prefill `L=32000` (exact `K=3`, chunk=512) | CPU attn `O(L²)` bound | **`5.2 GiB` live** (pure KV!) |
| Prefix cache hit (`209/233` shared tokens) | `~5.2 s` (`54 MB` slot) | `~7.5 %` |
| 4 concurrent sub-agents (`batch4`, `exact_match=True`) | **`17.0–24.3 tok/s`** agg | `~7.3 %` |
| 8 concurrent sub-agents (`batch8`) | **`34.8–39.0 tok/s`** agg | `~8.9–9.5 %` |

## Runtime Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `DORY2_LOOPS` | `3` | Recurrent loop budget `K` (`1..4`). |
| `DORY2_QUANT` | `q4k` | Weight format: `q4k` (default when xclbins present), `mix`, `q4`, `q8`. |
| `DORY2_AWQ` | `1` | Load `<model_path>/awq_scales.bin` (`DORY2_AWQ_ALPHA=0.25`, `DORY2_AWQ_MAX=2.5`). |
| `DORY2_NPU_MVM8` | `1` | Enable M=8 batched Q4_K kernel (spec verify + multi-agent batching). |
| `DORY2_NPU_PREFILL_Q4K` | `1` | Enable wide Q4_K prefill GEMM (`DORY2_PREFILL_MIN_L=25`). |
| `DORY2_PREFILL_CHUNK` | `512` | Max tokens per prefill chunk (`32..4096`); caps scratch RAM and keeps async VKQZ overlap active. |
| `DORY2_PREFILL_LOOPS` | `0` | Exact `K` prefill by default (`1..K-1` opt-in experimental fast prefix + `K` tail; breaks multi-token prompt recall / tool calling). |
| `DORY2_PREFILL_TAIL` | `1` | Final tokens refined at full `K` during fast prefill (`1..16`). |
| `DORY2_PREFILL_LOOPS_MIN_L` | `32` | Minimum prompt length before split fast prefill triggers. |
| `DORY2_SPEC` | `1` | Single-request `n-gram` speculative decoding (`DORY2_SPEC_K1=0`). |
| `DORY2_BATCH` | `8` | Max concurrent sub-agents in `flm serve` (`1..8`). |
| `DORY2_CPU_THREADS` | `4` | Passive worker pool size (`2` for ~4.5–8.5 % CPU, `1` for ~3.8–5.4 % CPU). |
| `DORY2_CPU_LOW_PRIO` | `0` | Set `1` to run worker threads at `THREAD_PRIORITY_BELOW_NORMAL`. |
| `DORY2_NPU_GDP` | `0` | Opt-in `1`: run full-FP32 `dory2_gdp.xclbin` via `dory2.switches` (`DORY2_NPU_GDP_MIN_L=32`). |
| `DORY2_NPU_GDP_MULTI` | `0` | Opt-in `1`: use `dory2_gdp` in `batch8` at `L=1` (adds state DMA overhead). |
| `DORY2_NPU_PROBE` / `DORY2_XREF` / `DORY2_PROFILE` | `0` | Built-in kernel probes, logprob top-8 dump, and per-stage profiling. |

## Quick Start (Converter & Tests)

```powershell
uv pip install --python .venv\Scripts\python.exe -r src\converter\requirements.txt
.venv\Scripts\python.exe -m pytest tests -q
.venv\Scripts\python.exe src\converter\convert.py -i models\<dory2-bf16>.gguf -o out\dory2-bf16 -f dory2
```

For full architecture notes, build instructions, and history:
- [`docs/HANDOFF.md`](docs/HANDOFF.md) — complete technical state & build commands
- [`docs/UPSTREAM_PR_FLM.md`](docs/UPSTREAM_PR_FLM.md) — ready-to-submit PR description for `ROCm/FastFlowLM`
- [`docs/SPEC_Q4NX_DORY2.md`](docs/SPEC_Q4NX_DORY2.md) — Q4NX format specification for Dory 2.0
- [`docs/CARTOGRAPHIE.md`](docs/CARTOGRAPHIE.md) — repository layout
- [`docs/JOURNAL.md`](docs/JOURNAL.md) — chronological engineering log

## Multi-Agent Harness Recommendations

- **Max parallel NPU slots**: `8` (`DORY2_BATCH=8`, single weight read shared across all active agents); up to 28 queued HTTP sockets (`--socket 28`).
- **Best harnesses**: **LangGraph**, **OpenAI Agents SDK**, **PydanticAI**, or **CrewAI** (`max_concurrency=8`) for parallel workers; **OpenCode** or **Roo Code** for IDE/CLI subagents.
- Put shared system instructions and context first (byte-identical across subagents) to maximize Prefix Slot Cache hits (~90 % cached tokens).

## License & Credits

- Model: **NVIDIA-Nemotron-Labs-Dory2.0-4B** (follow NVIDIA's model license).
- Runtime: **FastFlowLM** (`ROCm/FastFlowLM`), **Lemonade Server**, and reference patches from llama.cpp PR #32766.
