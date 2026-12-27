# HANDOFF — dory2-flm (état au 2026-12-27)

## 0. But réel du projet
Faire tourner **NVIDIA-Nemotron-Labs-Dory2.0-4B** (hybride bouclé GDP + attention NoPE) sur **FLM (FastFlowLM) → NPU AMD Ryzen AI sous Windows**.
Lemonade Server n'est que le frontend ; ne pas y consacrer de temps tant que le NPU ne tourne pas dans `flm.exe` Windows.

Dernière mise à jour : 2026-12-27 (fin de session IA précédente). **Lire aussi** `PLAN.md`, `JOURNAL.md`, `SPEC_Q4NX_DORY2.md`, `NPU_PLAN.md`, `ENGINE_PLAN.md`, `CARTOGRAPHIE.md`, `refs/`.

---

## 1. Résumé exécutif — ce qui MARCHE / ce qui NE MARCHE PAS

### ✅ Acquis et vérifiés
| Élément | Preuve |
|---|---|
| Convertisseur Q4NX Dory 2.0 (`src/converter`) | 774 tenseurs convertis, round-trip PASS, 3 tests pytest verts |
| Paquet final `out/dory2-bf16/` (4,93 Go, Q8_0 corps + BF16 conditioning/seam/adapters, embed BF16, lm_head Q8_0, `parallel_size=32`, `keep_block_in_2D=true`) | Réf PyTorch sur Q4NX : **Paris(6993) −0,30691**, Berlin −3,415, the −3,429, ' ' −3,726, London −4,037, located −4,187, in −4,257, France −4,375. Vérité llama.cpp BF16 : −0,30178, −3,412, −3,477, −3,728, −4,006, −4,235, −4,248, −4,307 → top-8 ≤ ~0,07 |
| Réf PyTorch exacte (`scripts/ref_dory2.py`) | vs llama.cpp BF16 : écarts ≤ 0,012 (Paris −0,30162) |
| Réf C++ batch standalone (`src/engine_cpp/dory2_cpu.cpp`) | Paris −0,30619, 24,8 s / 5 tokens (OpenMP) |
| Engine FLM_DLL **host** (`vendor/FastFlowLM` branche `dory2`, `flm-dev-kit/FLM_DLL/detail/dory2_npu/`) | compile Linux (WSL g++-13) et Windows (VS2022) ; harness WSL : Paris −0,30886 (écarts ≤ 0,04 vs PyTorch) |
| `flm` Linux/WSL compilé + intégré (AutoModel `Dory2`, `builtin_frontends.cpp`, `builtin_backends.cpp`, `model_list.json`) | `flm run dory2:4b` et `flm serve dory2:4b` OK en host CPU ; métriques serve : 41 tok prefill 59,95 s, 12 tok générés 17,48 s |
| `flm.exe` **Windows** compilé (VS2022, WinSetup.ps1) + `dory2_npu.dll` Windows | `flm serve dory2:4b` Windows (host CPU, `FLM_DORY2_HOST=1` ou ancien traits) : 200, 41 tok prefill 32,93 s, 16 tok générés 13,84 s, `reasoning_content` cohérent |
| Lemonade (hors cible) | `LemonadeServer.exe --port 13305` + `lemonade cloud install wslflm --base-url http://127.0.0.1:52625/v1 --allow-insecure-http --api-key local` → `wslflm.dory2:4b` → 200 (passait par `flm serve` WSL host) |
| Toolchain kernels WSL | `/root/flm-toolchain` (mlir-aie commit `4143812c…` + Peano `22.0.0.2026090201+a36c62b9`) ; `xclbinutil` 2.25 ; kernels d'exemple `Dequant_Q4_0_w128x512` et `Dequant_Q8_0_w128x512` compilés (rc=0, `.xclbin` généré) |
| Amorçage NPU Windows | `src/out/xclbins/Dory2.0-4B-NPU2/` = **`prefill.xclbin` (copié de `Qwen3-ASR-1.7B-NPU2`, `qwen3_speech_prefill_mm` / `dequant_mm_mix_bfp16` avec `KERNEL_RNE_MASK=3`)** + `mm.xclbin` + `attn.xclbin` + `dequant.xclbin` ; traits `dory2` = NPU par défaut |
| **Matmul Q8_0 fusionné NPU (baseline précédente)** (`detail/dory2_npu/dory2_npu_mm.hpp`, `dory2_npu.cpp`, `prefill.xclbin`) | Validé sur NPU Windows (`K=4`, Q8_0) : `L0.gdp.VKQZ` `cos=0.999968` (1,47 ms), `Paris(6993) #1` à −0,31463, prefill `L=49` 65,4 tok/s / `L=267` 106,7 tok/s, decode `turbo` **2,65–2,67 tok/s** (377 ms/tok, 95 % NPU 8-ch) |
| **Mixte MSE-Q4_1 / Q8_0 + `K=3` par défaut (Stage 1)** (`dory2_npu_mm.hpp`, `dory2_npu.cpp`) | **VALIDÉ SUR NPU** : re-quantisation MSE-optimale (`shrink ∈ {1.00..0.80}`) en mémoire au `load_weights()` (0 octet supplémentaire sur disque !), `total_weight_bo = 2,57 Go` (vs ~5,2 Go Q8_0), chargé en **16,4–16,8 s**. MLP `up`/`down`, Attn `QKV`, GDP `VKQ` en **MSE-Q4_1** ; `o_proj`, `z_proj`, `out_proj`, `lm_head` en **Q8_0** ; conditioning/seam/adapters en **BF16**. `prefill.xclbin` seul : `L0.gdp.VKQZ` `cos=0.999943`, decode **3,17 tok/s** (315 ms/tok) |
| **Kernel decode custom 16 canaux `dory2_mvm_mix.xclbin` (Stage 2)** (`FLM_Xclbin/Dory2_mvm_mix/`, `dory2_npu_mm.hpp`, `dory2_npu.cpp`) | **VALIDÉ SUR NPU WINDOWS** : 8 col × 4 cores = 32 cores, **16 canaux shim MM2S poids**, broadcast X packet-switched (`X_PKT_ID=0`, `W_PKT_ID=1`), `W_SLOTS=4`, RTP runtime `[r0,u0,f0,r1,u1,f1,x_groups]` (`rtp_cfg_* = 49152`), **layout 10240 B identique à `prefill.xclbin` (zero-copy)**. Compilé WSL Peano (`text=3184 B`, `QMM_LIMB_PRECISION=1`, **263 Ko**). Probes `L=1` : `VKQZ` (mix) **`cos=0.999997` (0,61 ms)**, `down_relu2` (Q4_1) **`cos=0.999998` (0,52 ms)**, `out_proj` (Q8_0) **`cos=0.999998` (0,36 ms)**, `lm_head` (Q8_0) **`cos=0.999997` (6,94 ms, 72,6 GB/s ; 6,31 ms / 79,7 GB/s régime établi)**. Benchmark 89 tok (`turbo`) : prefill `L=32` **64,9 tok/s** (`492,8 ms`), decode **9,57 tok/s moy. / 9,72 tok/s établi** (`npu_mm=90,8`, `cond=6,97`, `gdp=5,63`, `seam=1,23`, `attn=0,36`, `pack=0,28 ms/tok`) → **~3,6–3,7× vs 2,65 tok/s** |
| **Paliers 1–3 : Q4_K zero-padding + AWQ + M=8 batched + Speculative Decoding (`n-gram` + `K=1` opt-in)** (`FLM_Xclbin/Dory2_mvm_q4k/`, `FLM_Xclbin/Dory2_mvm8_q4k/`, `dory2_npu_q4k.hpp`, `dory2_npu.cpp`, `modeling_dory2.cpp`) | **VALIDÉ SUR NPU WINDOWS & DÉPLOYÉ DANS LEMONADE** : `total_weight_bo = 1,90 Go` (vs 5,2 Go Q8_0 / 2,57 Go mix), **zéro RTP** (header 64 B `hdr[0]=rounds` dans `x`), 16 canaux shim MM2S (`W_SLOTS=4`). Fix arrondi `mg & 0xF0` avant `aie::downshift(4)` sous `conv_even` dans `dory2_mvm8.cc` → **toutes les sondes `L=1` et `L=8` à `cos = 0.999997–0.999999`, `nonfinite = 0`** (`lm_head L=1`: `3,45 ms`, `lm_head L=8`: `4,48 ms` soit `0,56 ms/tok`). `state_update.proj` Q4_K sur NPU, adapters `Int8Mat` AVX-512, `conv1d` mono-thread pour `L==1`. Packing `M=8` vectorisé AVX2 + OpenMP (**×15,5** : `L=5 pack` `150,3 → 9,7 ms`, `L=32 prefill` `24,3 → 51,0–54,0 tok/s`). AWQ calibré sur 16 prompts divers → `out/dory2-bf16/awq_scales.bin` (`2,14 Mo`, défaut `alpha=0.25, max=2.5`, logprob `" Paris"` **`−0,176`** vs `−0,251` sans AWQ, `fib_py` itératif propre). Spéculation `n-gram` prompt-lookup → verify `M=8` (`DORY2_SPEC_K1=0` défaut car `K=1` EMA `0,14–0,39`) : parité greedy exacte, **`+7,5 %` à `+95,8 %` vs `spec=OFF` sur les 6 charges** |
| **Intégration native Lemonade (`dory2-4b-FLM`)** | **VALIDÉ (Paliers 1–3 + Prefill wide + Prefix Cache + Continuous Batching `M=8`)** : jonction `%USERPROFILE%\.flm\models\Dory2.0-4B-NPU2` → `out\dory2-bf16` (inclut `awq_scales.bin`) ; tokenizer officiel HF (1 000 `added_tokens`) ; `flm.exe` + `dory2_npu.dll` + `dory2_prefill_q4k.xclbin` (211 Ko) + `dory2_mvm_q4k.xclbin` (229 Ko) + `dory2_mvm8_q4k.xclbin` (206 Ko) déployés dans `%USERPROFILE%\.cache\lemonade\bin\flm\npu\` (`version.txt = v1.0.17`, `dory2_mvm_mix.xclbin` et `prefill.xclbin` conservés en fallback). HTTP 200 sur `127.0.0.1:11434` : `wl_ngram` **`12,37 tok/s`** wall, `solo_0` **`13,19 tok/s`** wall, prefix cache **HIT** (`209/233` tokens), **4 sous-agents simultanés** **`25,35 tok/s`** agrégé (`exact_match=True`), **8 sous-agents simultanés** **`42,06 tok/s`** agrégé (`5,26 tok/s`/agent) |
| **Prefill Wide Q4_K (`dory2_prefill_q4k.xclbin`) + `cond` 4×4 AVX-512 + Dynamic KV** (`dory2_npu_q4k.hpp`, `dory2_npu.cpp`) | **VALIDÉ SUR NPU WINDOWS** : kernel `dequant_mm_bfp16_rtm2_glu_512x512x512` zero-copy sur les BOs Q4_K existants (1,90 Go). Probes `L=64/256` : `cos = 0.99953–0.99993`, `nonfinite = 0`. Optimisation `linear_i8_avx512` (`l`-outer / `r`-inner 4×4) + parallélisation `layer_batch` (`cond` `L=532` : **`987,0 → 345,1 ms`**, **×2,86**). Prefill : `L=32` **`91,29 tok/s`**, `L=57` **`110,64 tok/s`**, `L=132` **`150,32 tok/s`** (vs `52,71`, **×2,85**), `L=257` **`193,72 tok/s`** (**×3,7**), `L=532` **`176,55 tok/s`**. Logprob `" Paris"` inchangé (`−0,17627`). |
| **Prefix Slot Cache (`flm_state_api` v2) + Continuous Batching (`flm_batch_api` v2, `dory2_batch::batcher`)** (`dory2_batch.hpp`, `modeling_dory2.{hpp,cpp}`, `server_routes.cpp`, `rest_handler.{hpp,cpp}`) | **VALIDÉ SUR NPU WINDOWS & LEMONADE** : KV alloué dynamiquement par blocs de 1024 tokens ; snapshots `D2ST` (`51,8 Mo` à `L=209`) réutilisés entre requêtes et entre sessions de batching (`min_boundary=64`, `min_end_gain=32`). Ordonnancement intelligent `DORY2_BATCH=8` (défaut `flm serve` pour `family="dory2"`) : **1 requête active** → conserve spéculation `n-gram` (`10,29–13,43 tok/s` wall) ; **2–8 requêtes simultanées** → decode groupé `M=8` sur `dory2_mvm8_q4k.xclbin` (1 lecture poids pour tous les slots). `flm.exe` : 4 agents **`26,94 tok/s`** (`exact_match=True`), 8 agents **`42,31 tok/s`**. |
| **Option A : Pool passif bas-CPU (zéro OpenMP / zéro `VCOMP140.DLL`)** (`dory2_thread_pool.hpp`, `dory2_npu_mm.hpp`, `dory2_npu_q4k.hpp`, `dory2_npu.cpp`, `modeling_dory2.cpp`) | **VALIDÉ SUR NPU WINDOWS & DÉPLOYÉ DANS LEMONADE** : suppression complète d'OpenMP (`/openmp` retiré, `0` `#pragma omp` restants dans `detail/dory2_npu/`, `VCOMP140.DLL` absent de `dory2_npu.dll`). Pool `std::condition_variable` + thunk zéro-alloc + `std::atomic` `remaining_` + `wid` fixe par worker (zéro spin-wait, zéro race `next_worker_`). Défaut **`DORY2_CPU_THREADS=4`** (`DORY2_CPU_LOW_PRIO=0`) : CPU Windows réel tombé de **~95–100 % → `7,3 %–8,9 %`** en live Lemonade (**~91 % du CPU libre !**) avec `pf257` **`123,49 tok/s`**, `solo_0` **`8,78 tok/s`**, `batch4` **`23,98 tok/s`** (`exact_match=True`), `batch8` **`35,62 tok/s`** (38,97 pic). Options ultra-basse conso : `DORY2_CPU_THREADS=2` (`4,5 %–9,0 %` CPU) ou `1` (`3,8 %–5,4 %` CPU). |
| **Stage 2 : Split fast prefill `DORY2_PREFILL_LOOPS=1` + `DORY2_PREFILL_TAIL=1` (`min_L=32`)** (`dory2_npu.cpp`) | **VALIDÉ SUR NPU WINDOWS & DÉPLOYÉ DANS LEMONADE (DÉFAUT)** : pour `L >= 32`, exécute les `L - 1` tokens de préfixe à 1 boucle (clone KV/GDP vers `1..K-1`, sans `lm_head`) puis raffine le dernier token à `K=3` boucles complètes ; les prompts courts (`L < 32`) restent directement à `K=3`. Corrige totalement le décalage du 1er token : **9/9 top-1 identiques à `K=3`** (`L=5 " Paris" −0,17627`, `L=128/257/532` exacts, `recall262` `Paris/Berlin/391`, `py_bug` exact, même `L=5` forcé à `min_L=2` retourne `" Paris."`). Prefill : `L=257` **`214,8 tok/s`** (`126,3` avant), `L=532` **`203,1–219,1 tok/s`** (`118,6` avant), `L=262` **`224,3 tok/s`**. Live Lemonade : `wl_ngram` **`14,27 tok/s` (`5,7 %` CPU)**, `batch4` **`21,39 tok/s` (`exact_match=True`, `6,6 %` CPU)**, `batch8` **`38,45 tok/s` (`9,2 %` CPU)**. |
| **Option C : Kernel AIE2P custom `dory2_gdp.xclbin` FP32 + warm switches (`dory2.switches`)** (`FLM_Xclbin/Dory2_gdp/`, `dory2_npu_q4k.hpp`, `dory2_npu.cpp`) | **VALIDÉ SUR NPU WINDOWS, OPT-IN (`DORY2_NPU_GDP=0` défaut)** : 8 col × 4 lignes = 32 cores (zéro RTP, `S_local` 24 Ko, **FP32 complet** `2 × 1536 B`/token + **MAC 3-limb triangulaires `~6e-8`**, `259 Ko`), warm switches `aie2p-launchlib` (`dory2.switches`, `695 Ko`, 9 transitions). Sondes réelles : **`o_cos=1.000000`, `s_cos=1.000000`, `maxabs=0.00000`, `nonfinite=0`** sur les 3 cas (`pf64` `4,15 ms` vs `25,24 ms` CPU), `L=5 " Paris"` **`#1 −0,17627`** (bit-identique CPU), **`gdp1_b0 == gdp0_b0` (`True`)**, `solo0 == solo1` (`True`), `min_L=250` `exact_match=True`. Un seul mot diverge au car. 262 entre `solo` (`M=1`) et `batch4` (`M=8`) (tie-break ~1e-7 AIE2P `conv_even` vs AVX-512 FMA). À 4t, `GDP=0` reste plus rapide (`123,49` vs `98,11` prefill, `36,01` vs `32,40` batch8) ; `dory2_gdp.xclbin` + `dory2.switches` déployés et prêts en opt-in (`DORY2_NPU_GDP=1`). |

### Variables d'environnement utiles
- `DORY2_LOOPS=1..4` (défaut `3`)
- `DORY2_QUANT=q4k|mix|q4|q8` (défaut `q4k` si `dory2_mvm_q4k.xclbin` présent, sinon fallback `mix`)
- `DORY2_AWQ=0|1` (défaut `1`, charge automatiquement `<model_path>/awq_scales.bin`)
- `DORY2_AWQ_ALPHA=<float>` (défaut `0.25`), `DORY2_AWQ_MAX=<float>` (défaut `2.5`)
- `DORY2_DUMP_AWQ=<path>` (accumule les stats d'activations `mean|x|` et écrit `awq_scales.bin`)
- `DORY2_NPU_MVM8=0|1` (défaut `1` si `dory2_mvm8_q4k.xclbin` présent)
- `DORY2_SPEC=0|1` (défaut `1`), `DORY2_SPEC_K1=0|1` (défaut `0` : `n-gram` pur ; `1` réactive l'auto-draft `K=1` adaptatif)
- `DORY2_NPU_PREFILL_Q4K=0|1` (défaut `1` si `dory2_prefill_q4k.xclbin` présent : prefill GEMM wide zero-copy `M=64..512`)
- `DORY2_PREFILL_MIN_L=<int>` (défaut `25` : seuil minimal de tokens pour router le prefill vers `dory2_prefill_q4k.xclbin`)
- `DORY2_BATCH=<1..8>` (défaut `8` via `dory2_serve_defaults` dans `flm serve` pour `family="dory2"`, `1` sinon : continuous batching `M=8` + spéculation `n-gram` solo)
- `DORY2_CPU_THREADS=<1..hw>` (défaut `4` : taille du pool passif sans spin-wait ; `2` = mode basse conso `4,5–9 %` CPU, `1` = `3,8–5,4 %` CPU)
- `DORY2_CPU_LOW_PRIO=0|1` (défaut `0` : `1` passe les workers du pool en `THREAD_PRIORITY_BELOW_NORMAL`)
- `DORY2_PREFILL_LOOPS=0..K` (défaut `1` : split fast prefill `L - tail` tokens à 1 boucle + `tail` tokens raffinés à `K=3` ; `0` = exact `K=3` sur tous les tokens)
- `DORY2_PREFILL_TAIL=<1..16>` (défaut `1` : nombre de tokens finaux raffinés à `K=3` ; `1` préserve la parité `batch4 exact_match=True`)
- `DORY2_PREFILL_LOOPS_MIN_L=<int>` (défaut `32` : seuil minimal `L` pour activer le split fast prefill ; `< 32` reste directement en `K=3` exact)
- `DORY2_NPU_GDP=0|1` (défaut `0` : opt-in `1` pour activer `dory2_gdp.xclbin` via warm switches `dory2.switches` ; `0` requis pour la parité greedy exacte cross-boundary)
- `DORY2_NPU_GDP_MIN_L=<int>` (défaut `32` : seuil minimal de chunk `L` envoyé au kernel NPU `dory2_gdp`)
- `DORY2_NPU_GDP_MULTI=0|1` (défaut `0` : `1` autorise `dory2_gdp` dans `gdp_batch_multi` à `L=1`, déconseillé car DMA état 6,1 Mo/couche)
- `FLM_DISABLE_SPECULATION=1` (désactive le wrapper spéculatif dans `modeling_dory2.cpp` et dans `dory2_batch::batcher`)
- `DORY2_LMHEAD_Q4=0|1` (défaut `0`, mode `mix` uniquement)
- `DORY2_NPU_MVM=0|1` (défaut `1`, mode `mix` uniquement)
- `FLM_DORY2_HOST=1` (force le chemin CPU pur)
- `DORY2_NPU_PROBE=1`, `DORY2_XREF=1`, `DORY2_PROFILE=1|2` (diagnostics + log `[dory2-spec]`)

### ⚠️ Ce qui reste (limites matérielles / prochaines pistes)
1. **Goulots restants au decode (`102,9 ms/tok` établi)** : `npu_mm` **90,8 ms** (bande passante DDR ~53–80 GB/s), `cond` BF16 CPU **7,0 ms**, `gdp` CPU **5,6 ms**, `seam` **1,2 ms**, `attn` **0,36 ms**. Passer `DORY2_LMHEAD_Q4=1` ou déporter `cond`/`gdp` sur NPU pourrait grappiller encore quelques ms/tok.
2. **Prefill longs prompts** : encore accélérable via `attn.xclbin` DH128 GQA 1:3 si besoin.
3. **Ancien chemin `Dequant_Q8_0_w128x512 + mm.xclbin`** : conservé de côté mais inutile désormais (`dequant.cpp` restauré à `8c8f4ba`).
4. **Backup Lemonade v1.0.17** : stocké dans `work\lemonade_flm_v1017_backup\` en cas de rollback ou mise à jour Lemonade (qui écrasera `.cache\lemonade\bin\flm\npu\`).

---

## 2. Arborescence & où trouver quoi

```
<REPO_ROOT>\
├─ docs\
│  ├─ HANDOFF.md (ce fichier)  PLAN.md  JOURNAL.md  CARTOGRAPHIE.md  ENGINE_PLAN.md  NPU_PLAN.md  SPEC_Q4NX_DORY2.md
│  └─ refs\llama.cpp-pr32766\  (conversion/dory2.py, src/models/dory2.cpp, patches gguf/ops…)
├─ src\
│  ├─ converter\              copie de travail FLM_Q4NX_Converter + configs/dory2.json + q4nx/models/dory2.py (modifs Dory)
│  └─ engine_cpp\dory2_cpu.cpp  réf C++ batch standalone (lit model.q4nx direct, OpenMP) — modèle pour le batch host
├─ scripts\                   voir §2.1
├─ tests\test_dory2_converter.py (3 tests)
├─ models\
│  ├─ dory2-4b-hf-files\      config.json (flm_version ajouté), tokenizer*, chat_template, index
│  └─ Dory2.0-4B-NPU2\        ← jonction NTFS vers ..\out\dory2-bf16 (créée par mklink /J)
├─ out\dory2-bf16\            PAQUET FINAL (4,93 Go) : model.q4nx, tokenizer.json, config.json (flm_version=1.0.17),
│                             tokenizer_config.json (bos_token_id=1, eos_token_id=[11,2], pad_token_id=11),
│                             chat_template.jinja, special_tokens_map.json, generation_config.json. NE PAS SUPPRIMER.
├─ work\                      vérités logprobs (ref_*.json), dumps llama_layers*, logs de debug (ignoré git)
├─ vendor\FastFlowLM\         clone depth 1 (+ sous-modules récursifs tokenizers-cpp/xgrammar), branche `dory2`
└─ .venv\                     Python 3.12 + deps convertisseur + cmake/ninja + pytest
```

### 2.1 Scripts importants
| Script | Rôle |
|---|---|
| `scripts/wsl_setup_mlir_aie.sh` (+`wsl_run_setup.sh`) | installation toolchain kernels WSL (déjà faite) |
| `scripts/wsl_fix_crlf.sh` | convertit LF les scripts/build flm-dev-kit sous WSL (le clone Windows est en CRLF) |
| `scripts/wsl_test_kernel.sh` | build kernel exemple `Dequant_Q4_0_w128x512` |
| `scripts/wsl_build_dq_q80.sh` | build `Dequant_Q8_0_w128x512` (utilisé pour `dequant.xclbin` Dory) |
| `scripts/wsl_build_engine.sh` | copie FLM_DLL dans `/root/flm/FastFlowLM` (LF) + build `dory2_npu.so` + `dory2_host_run` + xrtroot |
| `scripts/wsl_run_engine.sh` | lance `dory2_host_run` (repo WSL `/root/flm/...`) |
| `scripts/wsl_build_flm.sh` | build `flm` Linux/WSL dans `/root/flmapp` (déjà construit ; build dir supprimé pour le disque → rebuild nécessaire via ce script) |
| `scripts/wsl_runflm.sh` / `wsl_serveflm.sh` | `flm run/serve dory2:4b` WSL (host) |
| `scripts/wsl_setup_xrtroot.sh` | reconstruit `/root/xrtroot` (XRT 2.25 Debian + `xrt.pc`) depuis `/root/xrt225` |
| `scripts/ref_dory2.py`, `scripts/compare_logprobs.py`, `scripts/llama_dump_layers.cpp` | références & comparaison |
| `scripts/wsl_syntax_check.sh` | vérif syntaxe des .cpp AutoModel modifiés |
| `scripts/debug/` | sondes one-shot (archivées) |

### 2.2 Commits
- `dory2-flm` (git projet) : voir `git log` (dernier : `319f3e4 docs…`, `8bf1d87` Lemonade, `a46714d` NPU_PLAN, `4316e34` flm run/serve, `ada2264` host engine, `28e11bc` base).
- `vendor/FastFlowLM` branche `dory2` (dernier `1ea9032`) : cf. `git log --oneline main..dory2`. Contient : headers/modèles `dory2`, engine host + probe NPU, CMakeLists Windows, AutoModel `modeling_dory2.*`, enregistrements fronts/backends, `model_list.json` (entrée `dory2:4b`), `cmake` liste `dory2_npu`, `flm_backend.hpp` (accepte npu nul), patch WIP `detail/dequant/dequant.cpp`, binaires Windows `src/lib/xrt/dory2_npu.{dll,lib}`.

---

## 3. Environnement (à ne pas refaire)

### Windows (hôte, NPU présent)
- VS **2022 Build Tools 17.14 / MSVC 14.44** : `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat` (VS2019 encore installé mais **inutilisable** : `aiebu_static.lib` compilé v143 → symboles `__std_find_trivial_1`…).
- CMake 4.5.1 / Ninja 1.13 dans `dory2-flm\.venv\Scripts`.
- Rust 1.101 (rustup) dans `%USERPROFILE%\.cargo\bin`.
- `C:\dev` : Boost 1.88 (headers + `boost_program_options`), XRT headers (commit `77c7088d…`), `xrtNPUfromDLL\xrt_coreutil.lib` (via `.github/script/ci/setup_windows_deps.ps1`, déjà fait).
- Sortie `flm` Windows : `vendor\FastFlowLM\src\out\flm.exe` (+ DLLs, `xclbins\`, `model_list.json`) et build tree `src\build\` (≈ plusieurs centaines de Mo, ne pas supprimer sans rebuild).
- NPU : `C:\Windows\System32\AMD\xrt-smi.exe` (Krackan).
- Paquet modèle : jonction `models\Dory2.0-4B-NPU2` → `out\dory2-bf16`. Env pour `flm.exe` :
  `FLM_MODEL_PATH=<REPO_ROOT>`, `FLM_XCLBIN_PATH=…\vendor\FastFlowLM\src\out\xclbins`, `FLM_SERVE_PORT=52626` (optionnel), `FLM_DORY2_HOST=1` pour forcer host, sinon **NPU par défaut**.

### WSL Ubuntu 24.04 (`wsl -d Ubuntu-24.04 -u root`)
- `/root/flm-toolchain` (mlir-aie + Peano 22, 8,2 Go) — intact.
- `/root/xrtroot` (XRT 2.25 headers + libs + `xrt.pc`) ; `/root/xrt225` (extraction debs, root supprimé) ; `xclbinutil` 2.25 dans `/usr/local/bin` + libs `/usr/local/lib/xrt225` (`/etc/ld.so.conf.d/xrt225.conf`).
- `/root/flmapp` : copie de l'app FLM pour le build WSL ; `build/` supprimé (disque) → relancer `scripts/wsl_build_flm.sh` si besoin (Rust via `/root/.cargo/bin`, sous-modules déjà copiés depuis vendor).
- `/root/flm/FastFlowLM` : copie LF de FLM_DLL pour `wsl_build_engine.sh`.
- apt ajoutés : build-essential g++-13 lld ninja-build cmake git curl zstd python3.12{,-venv,-dev} libboost-program-options-dev libboost-filesystem-dev unzip libssl-dev libxrt-utils libxrt-dev pkg-config libedit-dev libjpeg-dev libpng-dev libopus-dev libogg-dev libvorbis-dev uuid-dev libdrm-dev cargo rustc (WSL Rust 1.75 inutilisé, rustup 1.101 dans `/root/.cargo`).

### Commandes de référence
```powershell
# Convertir (déjà fait) : cd src\converter ; ..\..\.venv\Scripts\python.exe convert.py -i ..\..\models\<BF16.gguf> -o ..\..\out\dory2-bf16
# Tests convertisseur
<REPO_ROOT>\.venv\Scripts\python.exe -m pytest tests -q
# Réf PyTorch paquet
$env:DORY2_PKG="out\dory2-bf16"; .venv\Scripts\python.exe scripts\ref_dory2.py --prompt "The capital of France is" --source q4nx --top 8
```
```powershell
# Build engine Windows (dory2_npu.dll) — rebuilds priority units incrémental
$env:PATH="<REPO_ROOT>\.venv\Scripts;$env:PATH"
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul && powershell -NoProfile -ExecutionPolicy Bypass -File `"<REPO_ROOT>\vendor\FastFlowLM\flm-dev-kit\FLM_DLL\build.ps1`" -Engines dory2_npu"
# copier vers runtime (arrêter flm.exe avant !)
Copy-Item -Force vendor\FastFlowLM\flm-dev-kit\FLM_DLL\build\dory2_npu\lib\dory2_npu.{dll,lib} vendor\FastFlowLM\src\lib\xrt\
Copy-Item -Force vendor\FastFlowLM\flm-dev-kit\FLM_DLL\build\dory2_npu\lib\dory2_npu.dll, vendor\FastFlowLM\flm-dev-kit\FLM_DLL\build\dequant\lib\dequant.dll vendor\FastFlowLM\src\out\
# (si builtin_backends/CMake changés : relancer src\WinSetup.ps1 -NoOgaHipep, puis recopier src\build\flm.exe → src\out\flm.exe)
```
```powershell
# Lancer flm Windows en serveur (env) :
$env:FLM_MODEL_PATH="<REPO_ROOT>"; $env:FLM_XCLBIN_PATH="<REPO_ROOT>\vendor\FastFlowLM\src\out\xclbins"; $env:FLM_SERVE_PORT="52626"
# [optionnel] $env:DORY2_NPU_PROBE="1"  → log probe dans stderr ;  $env:FLM_DORY2_HOST="1" → host pur
& vendor\FastFlowLM\src\out\flm.exe serve dory2:4b     # puis POST http://127.0.0.1:52626/v1/chat/completions
```
```powershell
# WSL : build harness/engine, kernels, flm serve
wsl -d Ubuntu-24.04 -u root -- bash <WSL_REPO_ROOT>/scripts/wsl_build_engine.sh
wsl -d Ubuntu-24.04 -u root -- bash <WSL_REPO_ROOT>/scripts/wsl_run_engine.sh
wsl -d Ubuntu-24.04 -u root -- bash <WSL_REPO_ROOT>/scripts/wsl_build_dq_q80.sh
wsl -d Ubuntu-24.04 -u root -- bash <WSL_REPO_ROOT>/scripts/wsl_serveflm.sh
```

---

## 4. Reprise NPU — par où commencer (ordre recommandé)

### Étape A — réparer le probe NPU (priorité absolue, sans ça rien ne sert d'aller plus loin)
Fichiers : `vendor/.../detail/dory2_npu/dory2_npu.cpp::npu_probe()` (≈ lignes 430-500) ; `flm-dev-kit/FLM_DLL/detail/dequant/dequant.cpp` (fonction `generate_dequant_q80_packed_in_q4nx_seq`, lignes 19-165, patch WIP constants Q8) ; kernels `FLM_Xclbin/Dequant_Q8_0_w128x512/{kernel/dequant.cc, iron/dequant_aie.py, host/dequant.cpp}` ; `include/modules/dequant.hpp` / `gemm.hpp`.
Pistes :
1. Valider d'abord le **déquant seul** : lire `wbuf` (bf16) et comparer à un déquant Q8_0 côté host (à écrire) en cosinus ; chercher le bon layout d'entrée (blocs 8704 B : scales bf16[8][32] + int8 [256][32] ou 2 plans 16 lignes ; ordre des blocs ; tailles `qw_size` IRON 5120 incohérente avec kernel 8704 → vérifier si le kernel Dequant_Q8_0 compilé correspond réellement au code source ou si le projet a un bug ; regarder comment un modèle qui utilise `Dequant_Q8_0_w128x512` (kernel_assignment.md cite `qwen3:4b`/`qwen3-it:4b`/`qwen3-tk:4b`, mais le convertisseur qwen3.json est Q4_1 : énigme à élucider, peut-être un autre projet/kernel `Dequant_...chunk_reorder` ou un generateur dans qwen3).
2. Alternative pragmatic : générer un **paquet Q4_1** de Dory depuis le GGUF BF16 officiel (re-télécharger 7,9 Go — ATTENTION disque) et utiliser le chemin `Dequant_Q4_1_w128x512` + `generate_dequant_q4_1_seq` qui est éprouvé (LFM3/Qwen3) — qualité un peu dégradée (Paris −0,53) mais permettrait de valider toute la chaîne NPU (dequant, gemm, attention, batch) ; ensuite revenir au Q8_0.
3. Autre piste : kernels **fused `dequant_mm`** (lisent les poids Q4NX directement ; `generic_decoding_layer/kernels/model_spec.h` + `aie_array_layout.h` documentent le layout Q8_0 `PARALLEL_ROWS=32` = notre paquet ; voir `flm-dev-kit/FLM_Xclbin/generic_decoding_layer/README.md`, `detail/bonsai_npu/bonsai_npu_prefill.cpp::gen_dequant_mm_rtm`, `detail/d3_npu_sequence.cpp::gen_dequant_mm_512`, `include/npu_sequences/*`).
   Critère de réussite probe : `cos ≥ 0.999` et `got0 ≈ ref0`.

### Étape B — prefill NPU batché (M=256) dans l'engine
Contraintes lues dans le code : `Gemm` (`detail/gemm/gemm_detail.hpp`) : `m=64, k=512, n=128, total_rows=4` → **M multiple de 256, K multiple de 512, N multiple de 128** (toutes les dims Dory conviennent : H=3072, FF=12288, N q=512/k=1536/v=9216/z=3072/o=3072/qk=1024/kv…, lm_head N=131072 ✓). Attention : `MHA` type **`mha_d128_q3`** (cf. `include/modules/mha.hpp`), `get_chunk_size()`, `generate_mha_sequence(app.seq(), L_begin, L_end, MAX_L, false, -1)`, kv_cache à allouer `2 * desc.kv_cache_elems(MAX_L)` (voir `lfm3_npu.cpp` lignes ~49-59 et `lfm3_prefill.hpp`/`lfm3_prefill_npu.cpp` comme gabarit complet : Dequant → host norm → Gemm q/k/v → host attention/rope → attention NPU → o Gemm → host post-norm → up/down Gemm).
- Structure à écrire : `prefill_npu(ids)` : M=256 (min), X BO `[256][K]` bf16, réutiliser `Gemm`/`Dequant`/`MHA` (1 app par matrice), poids Q4NX bruts dans BO `u8` par tenseur (ou par couche), `Dequant` par couche/matrice, `Gemm` pour q/k/v/o/z/out/up/down, `MHA` pour les 6 couches full-attn (avec caches par boucle/physique : 15 caches au total), tout le reste (RMS, cond, seam, GDP conv+recurrence, gates, SiLU, RMS groupes, MLP relu2 post-mul, lm_head) sur host en batch (adapter de `src/engine_cpp/dory2_cpu.cpp` qui est déjà batch L).
- Boucle : couches 0..13 → seam/loop_input → k=0..3 (couches 14..37 avec même poids, état GDP/conv par boucle + KV par boucle) → seam state update → couches 38..51 → norm → lm_head (host d'abord).
- **Décodage après prefill** : soit recopier les KV (layout du cache NPU : voir `lfm3` kv_layout) et les états GDP/conv batch dans les structures host pour que `forward_token()` continue ; soit faire aussi le décodage NPU (plus tard).
- Validation : logits prompt 5 tokens « The capital of France is » : Paris top-1 ; cos ≥ 0,999 vs host sur logits.

### Étape C — Lemonade natif / perf / packaging
- `src\out\xclbins\Dory2.0-4B-NPU2` déjà rempli (mm, attn, dequant) ; garder `FLM_XCLBIN_PATH` ou copier dans install FLM.
- Lemonade Windows : recette/catalogue (`server_models.json` de Lemonade) ou provider local ; pas commencé.
- Nettoyer le code de probe (garder gardé par env ou retirer), supprimer traces debug.

---

## 5. Contraintes & pièges connus (déjà payés)
- **Disque C: ~1 Go libre** : ne lancer aucun build/téléchargement sans libérer d'abord (candidats : `src\build` de flm après copie de flm.exe, caches, WSL vhdx non rétréci automatiquement — le compactage demande admin). `out\dory2-bf16` (4,9 Go) est vital.
- **Git / CRLF** : `vendor/FastFlowLM` sous Windows avait des scripts CRLF → `scripts/wsl_fix_crlf.sh` avant tout build WSL (les makefiles doivent être LF) ; vérifier `git -C vendor/FastFlowLM status`.
- **-ffast-math** : interdit dans `dory2_npu.cpp` (update d'état NaN) ; en MSVC `/fp:precise` (déjà dans `detail/dory2_npu/CMakeLists.txt`). Attention : le Makefile Linux n'a pas `-ffast-math` non plus.
- **`PATTERN`** est un macro `wingdi.h` sous Windows → `LAYER_PATTERN`.
- **XRT** : Ubuntu `libxrt-utils` 2.13 est cassé ; utiliser `/root/xrtroot` (XRT 2.25 Debian) + `xclbinutil` 2.25 dans `/usr/local/bin` ; sur WSL `pkg-config` Ubuntu pointe `/usr/usr/include` → `PKG_CONFIG_PATH=/root/xrtroot/lib/pkgconfig` ; headers plats à `include/xrt/xrt_bo.h` + `xrt_ext.h`.
- **VS2022 requis** pour `aiebu_static.lib` (v143).
- **`Q4NX`** prend le **dossier** modèle (`.../out/dory2-bf16`), pas le fichier ; Windows `flm` attend `FLM_MODEL_PATH=<racine>` avec `models\<name>` dessous (jonction NTFS utilisée), `FLM_XCLBIN_PATH` vers le dossier parent des xclbins.
- **tokenizer_config.json** du paquet doit contenir `bos_token_id` entier (1), `eos_token_id` tableau ([11,2]), `pad_token_id` (11) ; `config.json` doit contenir `"flm_version":"1.0.17"` ; `chat_template.jinja` présent dans le dossier modèle.
- **Traits `dory2`** : NPU par défaut ; `FLM_DORY2_HOST=1` remet le host pur (nécessaire sous WSL/Linux sans NPU). `FlmBackend` a été modifié pour tolérer `context.npu == nullptr`.
- **flm Windows lié** : `flm.exe` importe `dory2_npu.dll` ; remplacer une DLL pendant que `flm.exe` tourne échoue (Permission denied) → tuer `flm` avant copie.
- **Lemonade** : la découverte d'un provider cloud exige une clé API résolvable même factice (`--api-key local` ou `LEMONADE_<PROVIDER>_API_KEY`) ; modèles nommés `<provider>.<id>` (`wslflm.dory2:4b`).
- **Hors cible** : ne pas repartir sur Lemonade tant que le NPU ne tourne pas dans `flm.exe`.

---

## 6. État des processus à la fin de session
- `flm.exe` (Windows) arrêté ; `LemonadeServer.exe` arrêté ; serveur `flm serve` WSL arrêté. Rien ne tourne.
- Fichiers temporaires nettoyés (`DiagOutputDir`, `flm117`, `flm-windows-deps`, `lemonsrc`, `windowssdk` dans %TEMP% supprimés ; caches uv/pip nettoyés). `work/` contient les vérités logprobs et logs de debug (ignoré git).
