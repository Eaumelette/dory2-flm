# Plan complet — Dory 2.0 sur FLM / Lemonade (NPU XDNA2)

> Plan vivant. Mis à jour à chaque découverte (voir aussi `JOURNAL.md`).
> Dernière révision : 2026-12-25, phase P1 en cours.

## 0. Ce qu'on sait (vérifié le 25/12/2026)

| Sujet | État |
|---|---|
| FLM (dernier release) | **v1.0.17** (21/12). Aucun Dory dans le catalogue, 0 commit/issue/PR « dory ». Doc annonce déjà des modèles « v1.0.18+ » (Qwen4 lowmem DFlash2, LFM2.5 TK, Qwen3-ASR/TTS) sans Dory. |
| Lemonade | **v2026.52.0** (23/12) bump FLM v1.0.16 ; catalog `src/cpp/resources/server_models.json` sur `main` = 362 modèles, 0 Dory. |
| llama.cpp | PR **#32766** « Add Dory 2.0 support » **draft ouverte** (branche `shan18/llama.cpp`, 36 fichiers), dépend de la PR **#32765** « Support rectangular gated delta net states » (ouverte). Rien dans `master`. |
| Dory 2.0 | NVIDIA Nemotron Labs, 4B, 52 couches physiques = 14 input + 24 récurrentes partagées + 14 output. Boucles k=1..4. Licence **OpenMDW 1.1**. HF : BF16 (2 shards 5,1+2,75 Go), NVFP4, GGUF BF16 (7,9 Go); GGUF Q4_K_M communautaire ~2,6 Go. Pas de code `dory2` dans transformers main. |
| Machine | Ryzen AI 7 350, 31 Go RAM, CPU AVX-512, NPU XDNA2 OK, VS 2019 BuildTools, **pas de cmake**, **WSL2 désactivé**, 26,8 Go libres. |
| Dev kit FLM | Open source MIT, doc `ADDING_A_NEW_MODEL.md` : engine C++20 + `.xclbin` IRON/MLIR-AIE/Peano + convertisseur Q4NX. Kernels : Linux seulement. |

## 1. Architecture Dory 2.0 (cookie = 14 + 24 + 14)

- `n_input=14`, `n_recurrent=24`, `n_output=14`, `n_recurrent_loops=4` (défaut 4, réglable par requête), `max_loops=4`.
- `layer_pattern` (52) : 4 motifs `-` (MLP `relu2`) et `*` (full attn GQA 24 têtes / 8 KV, head_dim 128) en input/output ; bloc récurrent = alternance `M` (GDP linear attn) et `-` (MLP) ; `*` aux couches 5, 12, 19, 26 de chaque bloc 14 (pattern identique).
- **GDP (Gated DeltaProduct)** : `hidden=3072`, heads value `hv=96` × `sv=32`, key heads `hk=8` × `sk=64`, `m=3` Householder, conv1d k=4 sur `m*vd + (m+1)*kd` = 3*3072 + 4*512 = **11264** canaux. State récurrent : `sk × sv × hv` = 64×32×96 = 196 608 bf16 par couche et par boucle (≈384 Ko), **state par boucle** (pas partagé).
- **Loop conditioning** : `n_cond=256` (embed type sinusoidal base 100, `progress=(k+1)/n_loops`, `budget=min(loops,max_loops)/max_loops`), MLP `2*n_cond -> n_cond (silu) -> n_cond`. Par couche récurrente+output (`p >= n_input`) : `gamma_head`, `beta_head`, `gate_head` (256→3072) + adapter bas rang (`adapter_gate` 256→256, `up` 256→3072, `down` 3072→256), appliqué sur `norm(x)` avant le mixer ; `gate` multiplie la sortie du mixer avant la résiduelle.
- **Seam** : `entry_norm` (RMS) + `entry_gamma`/`entry_beta` (256→3072) + `input_mix` (256→3072, `loop_input_mixing=true`) pour k>0 ; `state_update.proj` (3072→3072) + `base_alpha_raw` (softplus) ; `exit_gate` (256→3072) ; `state ← state + (new_state - state) * gate`, avec état initial = sortie du bloc input.
- **KV cache** : `per_loop` par défaut (cache distinct par boucle) ou `last_loop` (un seul cache partagé pour l'attention récurrente, la dernière boucle écrase).
- Sortie : `norm_f` RMS puis `lm_head` (vocab 131072, non lié). Embeddings en bf16.
- 96 tenseurs par couche récurrente (dont 9 de loop conditioning), 774 tenseurs au total (d'après l'index HF).

## 2. Phases

### P0 — Cadrage & environnement ✅ (25/12)
- [x] Vérifier upstream FLM/Lemonade/llama.cpp/HF.
- [x] Créer `dory2-flm` (git), structure `docs/ src/ vendor/ models/ out/ work/ scripts/ tests/`.
- [x] Cloner FastFlowLM (shallow) dans `vendor/FastFlowLM` ; copier le convertisseur dans `src/converter/`.
- [x] `.venv` Python 3.12 + deps épinglées du convertisseur (`torch 2.13.0+cpu`, `transformers 5.22.2`, `gguf 0.19.0`, `safetensors 0.8.0`, `numpy 2.2.6`, `einops 0.8.2`, `mpmath 1.3.0`, `huggingface-hub 2.4.0`).
- [x] Télécharger les fichiers HF légers (`config.json`, `tokenizer.json`, index safetensors, chat template, README) dans `models/dory2-4b-hf-files/`.
- [ ] (à demander) Télécharger un GGUF de test Q4_K_M (~2,6 Go, `maternion/Nemotron-Labs-Dory2.0-4B-GGUF`) + éventuellement BF16 GGUF (7,9 Go) plus tard.

### P1 — Convertisseur Q4NX pour Dory 2.0 (EN COURS)
- [x] Cartographier les noms GGUF (PR llama.cpp #32766 : `blk.{bid}.ssm_*`, `loop_*`, `state_*`).
- [x] Ajouter `ModelArch.DORY2 ["dory2", "dory2.0"]` + `ModelArchConfigs -> dory2.json`.
- [x] Créer `configs/dory2.json` (name map HF/GGUF → noms Q4NX, types : Q4_1 défaut, Q8_0 pour lm_head/loop conditioning, BF16 pour norms/scalaires/a_proj/b_proj).
- [x] Créer `q4nx/models/dory2.py` (sous-classe `__Q4NX_Converter` ; gestion des sources BF16/Q4_K/Q5/Q6 → cible Q4_1/Q8_0/BF16 ; refus des tenseurs non mappés).
- [x] Convention de nommage Q4NX documentée dans `docs/SPEC_Q4NX_DORY2.md` + test statique de couverture des 774 tenseurs HF (`tests/test_dory2_converter.py`, 3 tests verts).
- [ ] Round-trip de tous les tenseurs (décoder Q4NX vs GGUF source) sur un GGUF Dory 2.0 réel (**en attente accord téléchargement Q4_K_M ~2,6 Go**).
- [ ] Émettre un `config.json` Dory2 complet + tokenizer dans le paquet (`model.q4nx`, `dory2_config.json`).
- [x] WSL : composants `Microsoft-Windows-Subsystem-Linux` et `VirtualMachinePlatform` activés (`wsl --install --no-distribution`), **reboot en attente** pour que WSL2 démarre.
- [x] cmake + ninja installés dans `.venv` (pour build llama.cpp PR #32766 sous Windows).

### P2 — Référence CPU Dory 2.0 (sans NPU) ✅
- [x] Porter le graphe de `src/models/dory2.cpp` (PR #32766) en référence PyTorch CPU (`scripts/ref_dory2.py`, GDP m=3, états 64×32, 96 têtes, boucles, seam, conditioning, attention NoPE).
- [x] Valider contre llama.cpp PR #32766 compilé dans WSL (`/root/llama.cpp/build/bin/llama-server`, outil `scripts/llama_dump_layers.cpp` qui dumpe les `l_out-*`).
- [x] Bug clé trouvé : gates de couche et `exit_gate` = `1 + linéaire(c)` SANS sigmoïde.
- [x] GGUF BF16 officiel (8,24 Go) téléchargé ; vérité llama.cpp BF16 = Paris −0,3018 ; réf PyTorch sur GGUF BF16 = Paris −0,3016 (écarts ≤ 0,012 sur le top-8).
- [x] Q4NX issu de BF16 : Paris −0,5348 (top-1 conservé, rangs 2-5 bruités) ; Q4NX issu de Q4_K_M communautaire : inutilisable (double quantification).
- [ ] Variante HQ (loop conditioning/seam/adapter en BF16) : reconversion en cours, à re-mesurer.

### P2b — Précision du paquet Q4NX (qualité) ✅
- [x] Prouvé que la double quantification Q4_K/Q5_K→Q4_1 casse le modèle (chaotique, activations jusqu'à ~6000, relu2).
- [x] Budget de bits fixé : **Q8_0 pour toutes les matrices du corps**, BF16 pour loop conditioning/seam/adapters/embed/norms, `lm_head` Q8_0 → **4,93 Go**, top-8 à ≤ 0,07 de la vérité BF16. Q4_1 (3,41 Go) rejeté (−0,5348).
- [x] Layout aligné kernels FLM : `parallel_size=32`, `keep_block_in_2D=true` ; paquet final `out/dory2-bf16` re-vérifié par la réf PyTorch (logprobs identiques). Source = GGUF BF16 officiel (OpenMDW 1.1), supprimé après conversion.
- [ ] (optionnel) préserver le GGUF BF16 ou un script de re-téléchargement si besoin de re-vérifier vs GGUF.

### P3 — Engine FLM_DLL + kernels NPU
- [x] Toolchain kernels WSL prête : `/root/flm-toolchain/{mlir-aie,peano}` (mlir-aie commit `4143812…`, Peano `22.0.0.2026090201+a36c62b9`), deps `unzip`, `libssl-dev` ajoutées.
- [x] Branche `dory2` créée dans `vendor/FastFlowLM` ; design engine dans `docs/ENGINE_PLAN.md`.
- [x] Fins de ligne LF (`scripts/wsl_fix_crlf.sh`), `xclbinutil` 2.25 installé (Debian xrt + boost 1.92), **build kernel d'exemple OK** (`Dequant_Q4_0_w128x512/build/xclbins/dequant.xclbin`).
- [x] **Cœur CPU C++ `src/engine_cpp/dory2_cpu.cpp`** : lit `model.q4nx` (safetensors + Q8_0 parallel 32 + BF16), forward complet K=4, sortie Paris −0,3062 (réf PyTorch −0,3069, écarts ≤0,02), 25 s en OpenMP.
- [x] **Engine FLM_DLL host** (`detail/dory2_npu/dory2_npu.cpp` + Makefile + harness, branche vendor `dory2` commit `9073418`) : compile en `.so` avec g++-13 dans WSL, decode token par token (KV 15 caches, états GDP/conv par couche/boucle, seam, checkpoint), logits Paris −0,30886 vs réf PyTorch −0,30691 (écarts ≤ 0,04), 58 s / 5 tokens. Piège : `-ffast-math` rendait l'update d'état NaN → retiré.
- [ ] Brancher AutoModel (`modeling_dory2.*`, `builtin_frontends.cpp`), `model_list.json`, build `flm`, recette Lemonade (P4).
- [ ] P3b/P3c : NPU.
- [ ] Chemins NPU (P3b : matmuls/attention xclbins existants, GDP/boucles host ; P3c kernels custom GDP/boucle).
- [ ] Étudier `FLM_DLL/ADDING_A_NEW_MODEL.md` + `detail/qwen3_5vl_npu` (delta-net) + `detail/gemma4_12b_npu` (pattern récent).
- [ ] `dory2_npu_def.hpp` : config.json → dims + descripteurs (weights partagés, loop_conditioning par couche physique).
- [ ] Chemin CPU complet de l'engine (PREFILL_MM=cpu, PREFILL_ATTN=cpu) : loop scheduling (mapping virtuel → physique), seam, GDP host, attention full, MLP relu2.
- [ ] Bring-up NPU : `dequant_mm.xclbin` (matmuls), `layer.xclbin`/attention existants si réutilisables ; GDP + seam sur host dans un premier temps.
- [ ] Kernels custom GDP (produit de 3 Householder, state par boucle) et boucle — **nécessite une machine Linux** (WSL désactivé) pour compiler les `.xclbin`.
- [ ] Tests xref (cosinus ≥ 0.999) par étape, puis benchmarks Strix/Krackan.

### P4 — Intégration Lemonade / FLM
- [ ] `src/AutoModel/modeling_dory2.*`, `all_models.hpp`, `model_list.json`, `dory2_config.json`, dossier `xclbins/Dory2.0-4B-NPU2/`.
- [ ] Ajout au catalogue Lemonade (`server_models.json`) ou recette custom locale ; test via l'API OpenAI-compat de Lemonade.
- [ ] Comparer qualité/sorties vs llama.cpp, mesurer tokens/s, mémoire, boucle=1..4.

### P5 — Publication (optionnel)
- [ ] PR upstream FLM (convertisseur + engine + kernel) et/ou Lemonade (catalogue) ; noter licence OpenMDW 1.1.

## 3. Risques & points de décision

| Risque | Impact | Mitigation |
|---|---|---|
| Aucun kernel NPU pour DeltaProduct/Householder ni récurrence bouclée | Élevé | Commencer par matmuls NPU + host fallback ; kernels custom seulement après référence CPU validée |
| Compilation kernels = Linux uniquement, WSL2 off | Bloquant localement | Demander accord à l'utilisateur pour activer WSL2 (admin+reboot) ou machine/CI Linux |
| Pas de cmake dans PATH ; VS 2019 ancien | Moyen | installer cmake via pip/uv dans le venv ; VS 2019 à tester (docs visent VS récent) |
| Disque 26,8 Go : clones+GGUF+torch | Moyen | GGUF Q4_K_M seul d'abord ; purger `out/`/`work/` ; pas de clone llama.cpp complet |
| Layout Q4NX inconnu pour cette arch | Élevé | Définir notre spec + décoder Q4NX → logits vs GGUF llama.cpp |
| Modèles Q4NX non supportés par `flm` v1.0.17 (pas de famille dory2) | Élevé | engine custom compilé et branché sur `flm` buildé from source, puis PR upstream |
| Précision bf16/BFP16 NPU sur récurrence | Moyen | référence fp32 + tolérances cosine |
| Licence OpenMDW 1.1 | Faible | vérifier obligations de redistribution des poids dérivés avant publication |

## 4. Prochaine action immédiate
1. Finir P1 : squelette convertisseur + test d'import.
2. Demander l'accord pour télécharger le GGUF Q4_K_M (~2,6 Go).
3. Ensuite P2 : référence CPU.

## Etat reel au 2026-12-27 (fin de session)
- Voir docs/HANDOFF.md pour l'etat complet, les commandes, les pieges et la releve.
- Fait : P1/P2/P2b, engine host FLM_DLL (WSL + Windows VS2022), flm run/serve host (WSL + Windows), Lemonade cloud provider.
- En cours : NPU Windows (P3b/P3c). Probe NPU execute dequant+gemm sur NPU mais resultat faux (dequant Q8_0 a reparer). Pas de prefill batch M=256 ni decode NPU.
- Blocage pratique : disque C: ~1 Go libre.
