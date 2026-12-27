# Journal de bord — dory2-flm

## 2026-12-25
- Vérifié upstream : FLM v1.0.17 (21/12) sans Dory ; Lemonade v2026.52.0 (23/12) sans Dory, catalogue `main` 0 occurrence ; aucune issue/PR/commit « dory » côté FLM, Q4NX converter, Lemonade ; aucun paquet HF `q4nx/flm/npu` pour Dory.
- Découverte : llama.cpp PR #32766 « Add Dory 2.0 support » ouverte (draft), dépend de PR #32765 (GDN rectangulaire). Extrait `conversion/dory2.py`, `src/models/dory2.cpp`, `src/models/delta-net-base.cpp` et patches de mapping dans `docs/refs/llama.cpp-pr32766/`.
- Dory 2.0 : licence OpenMDW 1.1 ; config 52 couches (14+24+14), 4 boucles, `n_cond=256`, `adapter_rank=256`, GDP `m=3` Householder, `hidden=3072`, `vocab=131072`, `lm_head` non lié ; GGUF BF16 officiel 7,9 Go, NVFP4 ~3,3 Go, GGUF communautaires Q4_K_M ~2,6 Go.
- Créé l'arborescence `dory2-flm/`, git init, `.gitignore`, docs `PLAN.md`/`CARTOGRAPHIE.md`/`JOURNAL.md`.
- Cloné `ROCm/FastFlowLM` (shallow, commit 7332b59, 1,6 Go) dans `vendor/FastFlowLM`. Copié le convertisseur Q4NX dans `src/converter` (164 fichiers, 1,3 Mo).
- `.venv` créé (Python 3.12.13 via uv) + `requirements.txt` du convertisseur installé (torch 2.13.0+cpu, transformers 5.22.2, gguf 0.19.0, safetensors 0.8.0, numpy 2.2.6, einops 0.8.2, huggingface-hub 2.4.0, mpmath 1.3.0) + pytest/tqdm.
- Téléchargé fichiers HF légers (config, tokenizer, index, chat template, README) dans `models/dory2-4b-hf-files/`.
- Machine : Ryzen AI 7 350, 31 Go RAM, NPU OK, VS2019 BuildTools, pas de cmake, WSL2 désactivé, 26,8 Go libres.
- Convertisseur : `DORY2` ajouté (`constants.py`, `configs/dory2.json`, `q4nx/models/dory2.py`, `__init__.py`), spec dans `docs/SPEC_Q4NX_DORY2.md`. `tests/test_dory2_converter.py` : 3 passed (constantes/registre, couverture des 774 tenseurs HF via index safetensors, conversion synthétique d'un GGUF factice avec BF16/Q4_1/Q8_0). Commande : `.venv\Scripts\python.exe -m pytest tests -q`.
- Détails GGUF validés par code : `ssm_a` sans suffixe `.weight` (`pattern_ssm_a = blk\.\d*\.ssm_a`), `state_alpha.weight`, `loop_cond_up/down` (MLP condenseur : `mlp.0` et `mlp.2` HF).
- WSL : `wsl --install --no-distribution` a activé les features (VirtualMachinePlatform + WSL = Enabled) ; **reboot nécessaire** (RebootPending=True). wsl --status échoue encore en attendant le reboot.
- `cmake` + `ninja` installés dans `.venv` (pas de cmake système).
- GGUF t�l�charg� : `models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` (2 763 124 960 octets, source maternion/Nemotron-Labs-Dory2.0-4B-GGUF). Red�marrage Windows d�clench� pour activer WSL2 (reboot demand� par l'utilisateur).
- Apr�s reboot : WSL2 OK (aucune distro), installation Ubuntu-24.04 lanc�e. Build llama.cpp PR #32766 relanc� (VS2019 + cmake venv). GGUF r�el lu : arch `dory2` auto-d�tect�e, m�tadonn�es conformes au config HF (52 couches, pattern `M-M-M*-...`, 14/24/14, 4 boucles, ssm 64/96/8/3, n_cond 256, adapter 256). Types du GGUF communautaire Q4_K_M : F32 (norms), BF16 (seam/loop), Q5_K/Q4_K/Q8_0/IQ4_XS/IQ3_XXS/Q6_K. Bug corrig� : GGUFReader expose des tableaux 4-D ? squeeze canonique dans le convertisseur (`_canonical_array`), tests re-pass�s (3 passed).
- Ubuntu 24.04 install�e dans WSL2 (root, 16 c�urs, 15 Go RAM, /mnt/c OK). Build llama.cpp sous Windows (VS2019) �choue sur `llama-cli` (erreur interne compilateur convert.cpp) ? bascule du build de r�f�rence sur WSL (apt: g++-13, cmake, ninja, boost, python3.12 en cours). C: 20,7 Go libres avant toolchain WSL (mlir-aie ~8 Go) ? surveiller le disque.
- P2 : r�f�rence CPU PyTorch `scripts/ref_dory2.py` �crite (GDP 3 Householder, �tats sk=64�sv=32, 96 t�tes, boucles 1..4, seam, conditioning, attention NoPE). Bug trouv� : les gates de couche et exit_gate sont `1 + lin�aire(c)` SANS sigmo�de (`ggml_scale_bias`), pas des sigmo�des. Valid� contre llama.cpp (`scripts/llama_dump_layers.cpp`, WSL) : l_out-0..13 cos = 0.9998, puis 0.99998-1.00000 jusqu'� la couche 33, top-1 logprob Paris -0.2962 vs llama -0.2933 (source GGUF native).
- BF16 GGUF officiel t�l�charg� (8 243 634 912 o). V�rit� llama.cpp BF16 : Paris -0.30178, the -3.412, Berlin -3.477, ' ' -3.728, London -4.006. R�f CPU PyTorch sur GGUF BF16 : Paris -0.30162, the -3.424, Berlin -3.465, ' ' -3.721, London -4.003 ? **forward exact** (�carts = 0.012). Q4NX converti depuis BF16 (Q4_1 + BF16/Q8_0) : Paris -0.5348 (top-1 ok, perte ~0.23 et rangs 2-5 bruit�s) ? mod�le boucl� tr�s sensible, on garde d�sormais loop conditioning/seam/adapter en BF16 (variante HQ, reconversion en cours).
- D�couverte GRUF BF16 : le dump `dory2_dump` a aussi besoin du mod�le BF16 pour la v�rit� ; scripts `wsl_dump_bf16.sh`.
- Variante Q8_0 (corps entier en Q8_0, conditioning/seam/adapter BF16, embed BF16, lm_head Q8_0, 4 932 430 784 o) : Paris -0.30691, Berlin -3.415, the -3.429, ' ' -3.726, London -4.037, located -4.187, in -4.257, France -4.375 vs v�rit� BF16 llama.cpp Paris -0.30178, the -3.412, Berlin -3.477, ' ' -3.728, London -4.006, located -4.235, in -4.248, France -4.307 ? �cart = ~0.07, top-1 exact. **D�cision : paquet de r�f�rence = Q8_0 corps + BF16 conditionnement, 4,93 Go** (Q4_1 = 3,41 Go mais qualit� d�grad�e : Paris -0.533). GGUF BF16 supprim� (r�-t�l�chargeable), v�rit�s et dumps conserv�s dans work/.
- Layout align� sur les kernels FLM modernes (qwen4/minicpm5) : `parallel_size=32`, `keep_block_in_2D=true` (le kernel Q8_0 de generic_decoding_layer exige PARALLEL_ROWS==32). Config, d�codeurs ref/verify et tests mis � jour (3 passed). Re-t�l�chargement du GGUF BF16 en cours pour reconvertir le paquet final et re-mesurer.
- Layout final (parallel_size=32, keep_block_in_2D=true) : paquet `out/dory2-bf16` reconverti depuis BF16 (4 932 431 072 o, 4,70 GiB) ; r�f PyTorch sur le paquet final identique � la variante Q8 pr�c.: Paris -0.30691, Berlin -3.415, the -3.429, ' ' -3.726, London -4.037, located -4.187, in -4.257, France -4.375. GGUF BF16 supprim� (disque �tait � 0 o pendant la conversion, r�cup�r� � 7,7 Go).
- Toolchain kernels WSL install�e : /root/flm-toolchain (mlir-aie 8,2 Go + Peano 22.0.0+a36c62b9), scripts wsl_setup_mlir_aie.sh / wsl_run_setup.sh. Pi�ge d�couvert : le clone Windows de FastFlowLM avait des scripts en CRLF ? source setup.sh cass� ; normalisation LF en cours sur flm-dev-kit. Test kernel d'exemple � relancer ensuite. Branche git `dory2` cr��e dans vendor/FastFlowLM ; plan engine d�taill� dans docs/ENGINE_PLAN.md.
- Toolchain : xclbinutil manquant ? install� `libxrt-utils` + `libxrt-dev` (apt WSL, xclbinutil dans /usr/bin) ; scripts wsl_fix_crlf.sh (LF ok), wsl_test_kernel.sh sans set -u. Test kernel d'exemple relanc�.
- Kernel d'exemple : IRON -> MLIR -> Peano -> ELF -> bootgen OK, mais �chec final `xclbinutil` : le paquet Ubuntu 24.04 libxrt-utils (2.13) est cass� (/usr/bin/xclbinutil appelle /usr/bin/unwrapped/xclbinutil absent) ; XRT >= 2.19 requis par FLM, releases GitHub Xilinx/XRT sans .deb (source seulement). Blocage � r�soudre : installer XRT officiel AMD >= 2.19 avec xclbinutil fonctionnel (deb AMD / build source / paquet d'une distro plus r�cente).
- KERNEL VALID� : apres install xclbinutil 2.25 (Debian xrt 2.25.0 + libxrt2 + boost 1.92 dans /usr/local/lib/xrt225, ldconfig) le build Dequant_Q4_0_w128x512 passe (make_rc=0, build/xclbins/dequant.xclbin + from_iron/dequant.xclbin). Chaine complete IRON -> MLIR -> Peano -> bootgen -> xclbin op�rationnelle.
- P3a coeur CPU C++ : `src/engine_cpp/dory2_cpu.cpp` (lit directement model.q4nx : parseur safetensors + decodeur Q8_0 parallel 32 inline + BF16, OpenMP). Bug parseur data_offsets corrige (erase(0,1) supprimait le 1er chiffre de l'offset). Resultat prompt test k=4 : Paris(6993) -0.30619, Berlin -3.409, the -3.446, ' ' -3.703, London -4.046, located -4.195, in -4.266, France -4.380 (vs ref PyTorch -0.30691 etc, ecarts <=0.02). Wall 24.8 s (16 threads) sur le paquet 4.93 Go. Scripts wsl_build_dory2cpu.sh / wsl_run_dory2cpu.sh.
- Kernel toolchain : xclbinutil 2.25 (Debian) installe dans /usr/local/bin + libs /usr/local/lib/xrt225 (ldconfig) ; build Dequant_Q4_0_w128x512 OK (make_rc=0, xclbin genere).
- P3 debut : squelette engine cree sur branche vendor dory2 (commit 1511f55) : include/models/dory2/dory2_npu.hpp, detail/dory2_npu/dory2_model_def.hpp, README. Coeur hote valide = src/engine_cpp/dory2_cpu.cpp ; prochaines etapes listees dans detail/dory2_npu/README.md.
- P3a FAIT : engine `detail/dory2_npu/dory2_npu.cpp` (Impl host, decode token par token, KV caches 15 (attn 5/12/42 + recurrentes 19/26/33 x4 boucles), etats GDP/conv par couche et boucle, seam, checkpoint/restore, K configurable via DORY2_LOOPS). Makefile Linux + harness tools/dory2_host_run.cpp ; build WSL OK (g++-13, XRT headers Debian 2.25, libdrm-dev, uuid-dev, libq4_npu_eXpress prebuilt). Piege majeur : avec -ffast-math l'update d'etat devenait NaN -> retire des flags. Resultat harness : Paris(6993) -0.30886, the/Berlin -3.43386, ' ' -3.68386, London -4.05886, located -4.18386, in -4.24636, France -4.37136 (ref PyTorch Q4NX : -0.30691, -3.42893, -3.72583, -4.03674, -4.18682, -4.25704, -4.37540 ; ecarts <= 0.01-0.04), 58 s pour 5 tokens (token par token). Commits vendor dory2 : 1511f55 + ce commit.
- P4 (integration FLM) : ajoute branche vendor dory2 : src/common/AutoModel/modeling_dory2.cpp + include/AutoModel/modeling_dory2.hpp (frontend Dory2 : load_model/_shared_load_backend, insert, generate, apply_chat_template, sampler temp 1.0 top_p 0.95 top_k 20), src/include/models/dory2/flm/aie2p/dory2_npu.hpp, enregistrements builtin_frontends.cpp (Register<Dory2> 'dory2') et builtin_backends.cpp (RegisterFlm<dory2_npu> 'dory2'), entree catalogue model_list.json dory2:4b (family dory2, 4.93 Go, ctx 32768, Q8_0). Les 3 .cpp passent g++-13 -fsyntax-only (script wsl_syntax_check.sh). Fichiers paquet copi�s dans out/dory2-bf16 (config.json, tokenizer_config.json, chat_template.jinja, special_tokens_map.json, generation_config.json). Reste : build flm + copie libdory2_npu.so dans src/lib/xrt, test Lemonade.
- P4 : flm (Linux/WSL) compile et se lie avec libdory2_npu.so (Rust 1.101 via rustup, sous-modules recursifs tokenizers-cpp/xgrammar, XRT 2.25 Debian dans /root/xrtroot + xrt.pc, pkg-config libedit-dev, libcurl-dev, uuid-dev, libdrm-dev, cargo). `flm list` affiche dory2:4b ? (apres ajout flm_version=1.0.17 dans config.json). `flm run dory2:4b` echoue au chargement : ''No NPU device available'' (flm exige un device NPU/XRT meme pour un engine host ; WSL n'a pas le NPU). Options : build flm Windows (VS2022?) ou bypass device pour Dory2 host ; puis Lemonade.
- P4 SUITE : flm run ET flm serve dory2:4b FONCTIONNENT en WSL (host). Corrections : FlmBackend accepte npu nul ; enregistrement dory2 avec traits needs_npu_xclbin=false, needs_npu_device=false, supports_preemption=false ; FLM_XCLBIN_PATH=/root/flmapp/src/xclbins ; tokenizer_config.json du paquet complete (bos_token_id=1, eos_token_id=[11,2], pad_token_id=11). flm run : chargement 38.2 s, Chat format qwen_xml with reasoning, prefill 44 tokens, reponse ''The capital of France is Paris.''. flm serve (port 52625) : /v1/models liste dory2:4b, POST /v1/chat/completions 200 : 41 tokens prompt (prefill 59.95 s, 0.68 tok/s), 12 tokens generes (decode 17.48 s, 0.69 tok/s), reasoning_content present. Scripts wsl_runflm.sh / wsl_serveflm.sh. Reste : Lemonade (build flm Windows ou branchement du serveur flm WSL), puis NPU.
- P4 LEMONADE OK (contournement cloud/OpenAI-compat) : LemonadeServer 2026.51.5 lance sur 13305 ; `lemonade cloud install wslflm --base-url http://127.0.0.1:52625/v1 --allow-insecure-http --api-key local` decouvre 76 modeles (dont wslflm.dory2:4b) ; POST /v1/chat/completions sur Lemonade avec model wslflm.dory2:4b -> 200, reasoning_content + usage (41 tokens prompt prefill 72 s, 12 tokens decode 19.8 s). La cle API est requise pour la decouverte (cle runtime en memoire ; sinon env LEMONADE_WSLFLM_API_KEY). Pre-requis : serveur flm WSL (scripts/wsl_serveflm.sh) en marche. Limite : trafic Lemonade -> flm WSL en HTTP local, et moteur encore CPU host (pas NPU).
- Windows/NPU : VS2022 BuildTools installe (VS2019 ne linkait pas aiebu_static v143), deps C:\dev (Boost 1.88, XRT headers, xrt_coreutil.lib), dory2_npu.dll + flm.exe Windows construits (WinSetup.ps1), flm serve Windows OK 200 (host CPU, 41 tok prefill 32.9 s, 16 gen 13.8 s). Chemin NPU amorce : xclbins assembles dans src/out/xclbins/Dory2.0-4B-NPU2 (mm.xclbin + attn.xclbin de Llama-3.2-3B, dequant.xclbin build Dequant_Q8_0_w128x512 via toolchain WSL) ; traits dory2 = NPU par defaut (FLM_DORY2_HOST=1 pour host) ; probe DORY2_NPU_PROBE execute dequant+gemm sur le NPU Windows mais resultat faux (wbuf 49900/1.5M non nuls, NaNs) -> generate_dequant_q80_packed_in_q4nx_seq semble copie de Q4_1 (block 5120 au lieu de 8704, blocks_per_row *2) et layout Q8_0 (parallel_size 16 vs 32) a corriger ; puis prefill batch M=256 NPU.

## 2026-12-27 (reprise) — Matmul Q8_0 fusionné NPU (prefill.xclbin RNE) + prefill/decode batché VALIDÉS

- Cause du bug de l'ancien probe Dequant_Q8_0_w128x512 identifiée : FLM_DLL/detail/dequant/dequant.cpp n'écrivait pas le RTP Q_TYPE=1 (tombait silencieusement dans dequant_core_q4), et le patch WIP 1ea9032 avait remplacé à tort les demi-blocs 5120 B par 8704 B (dequant.cpp restauré à 8c8f4ba).
- Bascule vers **prefill.xclbin précompilé** (src/xclbins/Qwen3-ASR-1.7B-NPU2/prefill.xclbin, issu de qwen3_speech_prefill_mm / dequant_mm_mix_bfp16 avec KERNEL_RNE_MASK=3, arrondi round-to-nearest-even sur poids et sorties). Lit nativement nos blocs Q8_0 parallel_size=32 (8704 B paddés en unités 10240 B).
- Implémentation dans endor/FastFlowLM :
  - lm-dev-kit/FLM_DLL/detail/dory2_npu/dory2_npu_mm.hpp : séquence gen_dequant_mm_mix, pack_q80_units, pack_x_rne (AVX-512, boucle OpenMP plate compatible MSVC 2.0), fallback CPU linear_q80_from_units.
  - lm-dev-kit/FLM_DLL/detail/dory2_npu/dory2_npu.cpp : BOs par couche (52 + lm_head, sans dupliquer les 4,4 Go en RAM), projections empilées QKV/VKQZ, prefill/decode batché (orward_batch), clear_context() retiré de prefill(), flags DORY2_NPU_MM, DORY2_NPU_DECODE, DORY2_NPU_LMHEAD, DORY2_NPU_PROBE, DORY2_XREF, DORY2_PROFILE.
- Build Windows VS2022 (dequant.dll, dory2_npu.dll) OK du premier coup, déployé dans src/lib/xrt/ et src/out/.
- **Validation matérielle NPU Windows (lm.exe serve dory2:4b)** :
  - Probe : L0.gdp.VKQZ L=5 cos=0.999968 (1,52 ms vs 43,20 ms CPU), L=1 cos=0.999967 (2,52 ms vs 24,90 ms CPU), L1.mlp.down_relu2 L=5 cos=0.999987 (1,86 ms vs 32,42 ms CPU), 
onfinite=0.
  - /v1/completions « The capital of France is » (L=5) : **Paris (6993) #1 à −0,30435** (vs CPU unités −0,30462, PyTorch −0,30691, vérité llama.cpp BF16 −0,30178 ; top-8 identique, 0 NaN).
  - /v1/chat/completions (L=49, max_tokens=32) : prefill **3,08 s (15,90 tok/s)** vs baseline CPU 32,93 s (~11×) ; decode **1,77–1,96 tok/s** (508–586 ms/tok) vs 1,16 tok/s baseline CPU (et vs 0,48 tok/s DORY2_NPU_DECODE=0, 0,44 tok/s DORY2_NPU_MM=0).
  - Goulots restants (L=49) : 
pu_mm 513 ms, gdp host 625 ms, ttn host 562 ms, other ~1,3 s (BF16 state_update.proj, loop_conditioning, réallocations fvec).
- Tests convertisseur pytest tests -q : 3 passed.

## 2026-12-27 (optimisation NPU + Lemonade natif dory2-4b-FLM)

- **Optimisations NPU/engine** (dory2_npu_mm.hpp, dory2_npu.cpp) :
  - pack_x_row0_rne (ligne 0 seule sur x_bo_dec pré-zéroé, sync 1/4) : validé EXACT_MATCH vs pack_x_rne sur VKQZ, down, lm_head.
  - BOs fixes + handles lm_rt::run pré-construits (dec_run[2], dec_run_lmhead, cache pf_runs).
  - Overlap asynchrone VKQZ NPU / _proj + _proj host AVX-512 dans gdp_batch.
  - Précalcul de tout le conditionnement/seam et des poids BF16/norm/bias au chargement ; AVX-512 sur f16_to_f32_fast, linear_bf16_avx512, récurrence GDP (SK=64), attention (HEAD_DIM=128), ms_inplace_ptr ; buffers scratch réutilisés ; conservation du cache KV dans clear_context().
- **Benchmarks NPU Windows** :
  - L=5 : **455,0 ms (	urbo) / 503,5 ms (performance)**, Paris (6993) #1 à −0,31463, 
onfinite=0, decode **3,12 tok/s (perf) / 2,99 tok/s (	urbo)**.
  - L=49 chat : prefill **0,749 s (65,43 tok/s en 	urbo, ~44× vs CPU 32,93 s)**, decode **2,67 tok/s (374–385 ms/tok en 	urbo, 95 % NPU)** vs 2,05 tok/s en performance.
  - L=267 prompt long (performance) : prefill **2,50 s (106,74 tok/s)**, ttn 67,5 ms, 
onfinite=0.
- **Déploiement natif Lemonade** :
  - Backup v1.0.17 dans work/lemonade_flm_v1017_backup/.
  - Jonction NTFS %USERPROFILE%\.flm\models\Dory2.0-4B-NPU2 → out\dory2-bf16.
  - Déploiement de lm.exe, 63 DLLs alignées, model_list.json, model_info.json et xclbins\Dory2.0-4B-NPU2\prefill.xclbin dans %USERPROFILE%\.cache\lemonade\bin\flm\npu\ (ersion.txt = 1.0.17 conservé).
  - lemonade config set "flm.args=--pmode turbo".
  - Test E2E POST http://127.0.0.1:11434/api/v1/chat/completions (model="dory2-4b-FLM") : HTTP 200, **prefill 0,754 s (64,95 tok/s), decode 2,65 tok/s**, status=ready (device=npu, ecipe=flm, ctx=65536).

## 2026-12-27 (fix tokenizer.json)

- Bug repéré sur capture Lemonade : out/dory2-bf16/tokenizer.json (généré par convert.py) n'avait que **3 dded_tokens** (<s>, <|im_end|>, <unk>) au lieu des **1 000** du fichier officiel models/dory2-4b-hf-files/tokenizer.json. Les balises <|im_start|>, <think>, </think>, <tool_call> étaient découpées en caractères → fuites </tool_call> / <|im_include_start|> et blocage dans Reasoning.
- Corrigé en remplaçant out/dory2-bf16/tokenizer.json par models/dory2-4b-hf-files/tokenizer.json (1 000 dded_tokens) et en déchargeant/reloading dory2-4b-FLM dans Lemonade.
- Test salut (max_tokens=256, 	emperature=0.5) : HTTP 200, **prompt_tokens = 18**, prefill **0,46 s**, decode **2,54 tok/s**, raisonnement français parfaitement propre sans aucune fuite de balises spéciales (simplement coupé à max_tokens=256 car le modèle est verbeux en mode thinking).


## 2026-12-27 — Mixte MSE-Q4_1/Q8_0 (K=3) + kernel decode custom 16 canaux dory2_mvm_mix.xclbin
- **Stage 1 (MSE-Q4_1/Q8_0 en memoire, K=3 par defaut)** :
  - dory2_npu_mm.hpp : requant_q80_to_q41_mse_units (shrink in {1.00..0.80}), unit_bytes_q41/fmt, f32_to_bf16_fast, linear_mix_from_units.
  - dory2_npu.cpp : K=3 defaut, DORY2_QUANT=mix|q4|q8 (defaut mix : MLP/QKV/VKQ en MSE-Q4_1, o_proj/z_proj/out_proj/lm_head en Q8_0), DORY2_LMHEAD_Q4 optionnel, bandes mix_band par slot.
  - 0 octet extra sur disque (C: reste ~0,21 Go libre). total_weight_bo = 2,57 Go (charge en 16,4-16,8 s).
  - Probes prefill.xclbin : L0.gdp.VKQZ mix cos=0.999943 (L=5) / 0.999942 (L=1), L1.mlp.down_relu2 Q4_1 cos=0.999985, nonfinite=0. Decode prefill.xclbin : 3,17 tok/s (315 ms/tok).
- **Stage 2 (kernel custom 16 canaux M=1 dory2_mvm_mix.xclbin)** :
  - Nouveau projet FLM_Xclbin/Dory2_mvm_mix/ (8 col x 4 cores = 32 cores, 16 canaux shim MM2S poids, broadcast X packet-switched, W_SLOTS=4, RTP runtime rtp_cfg_*=49152, layout 10240 B zero-copy identique a prefill.xclbin).
  - Compile en WSL (Peano, 16 s) : dory2_mvm.o text=3184 B (QMM_LIMB_PRECISION=1), data=2 B, bss=1664 B, xclbin=263 Ko (268490 B). /tmp/dory2_mvm_mix nettoye aussitot.
  - Integration gen_dory2_mvm_seq + BO zero-copy partages dans dory2_npu.cpp (DORY2_NPU_MVM=1 par defaut).
  - Probes L=1 (--pmode turbo) : VKQZ mix cos=0.999997 (0,61 ms), down_relu2 Q4_1 cos=0.999998 (0,52 ms), out_proj Q8_0 cos=0.999998 (0,36 ms), lm_head Q8_0 cos=0.999997 (6,94 ms, 72,6 GB/s; 6,31 ms / 79,7 GB/s regime etabli).
  - Benchmark 89 tok (sans probe) : prefill L=32 = 492,8 ms (64,93 tok/s) ; decode = 9,57 tok/s moy. / 9,72 tok/s etabli (npu_mm=90,8, cond=6,97, gdp=5,63, seam=1,23, attn=0,36, pack=0,28 ms/tok) -> ~3,6-3,7x vs 2,65 tok/s.
- **Stage 3 (Lemonade natif)** :
  - dory2_npu.dll + dory2_mvm_mix.xclbin deployes dans .cache/lemonade/bin/flm/npu/ (version.txt=v1.0.17 preserve).
  - Test HTTP 200 (160 tok) sur dory2-4b-FLM : TTFT 0,45 s (64,46 tok/s), decode 9,40 tok/s.

## 2026-12-27 04:59 — Paliers 1–3 : Q4_K zero-padding + AWQ + M=8 + Speculative Decoding (Lemonade)
- **Kernels Q4_K zero-RTP 16 canaux (`W_SLOTS=4`)** : `Dory2_mvm_q4k` (`dory2_mvm_q4k.xclbin`, 229 Ko) et `Dory2_mvm8_q4k` (`dory2_mvm8_q4k.xclbin`, 206 Ko, `LMH_XSPLIT=1`). `total_weight_bo = 1.90 Go` (vs 5.2 Go Q8_0 / 2.57 Go mix).
- **Fix critique `dory2_mvm8.cc`** : sous `conv_even`, `aie::downshift(mg, 4)` arrondissait le nibble fort de +1 lorsque le nibble faible ≥ 8 (`cos = 0.31–0.58`). Masquage `mg & 0xF0` avant `downshift(4)` → toutes les sondes `L=1` et `L=8` à **`cos = 0.999997–0.999999`**, `nonfinite = 0` (`lm_head L=1`: `3.45 ms`, `lm_head L=8`: `4.48 ms` soit `0.56 ms/tok`).
- **Optimisation packing `M=8` (AVX2 + OpenMP)** : `bfp_pair8` vectorisé sans branchement + staging L2 + OpenMP sur `t` dans `dory2_npu_q4k.hpp` → `L=5 pack`: `150.3 ms → 9.7 ms` (**×15.5**), `L=32 prefill`: `24.3 → 51.0–54.0 tok/s`, `L=123 prefill`: `20.94 → 52.71 tok/s`.
- **Palier 2 — AWQ** : calibration sur 16 prompts divers (`DORY2_QUANT=mix`) → `out/dory2-bf16/awq_scales.bin` (`2 138 540 o`, `lm_n=361`). Défaut final `alpha=0.25, max=2.5` (configurable via `DORY2_AWQ_ALPHA`/`DORY2_AWQ_MAX`). Logprob `" Paris"` : `−0.17627` (vs `−0.25096` sans AWQ) ; `def fibonacci(n):` génère un code itératif propre.
- **Palier 3 — Spéculation (`n-gram` + `M=8` verify)** : `out_cond_k = K - 1`, snapshot GDP léger + replay exact, `DORY2_SPEC_K1=0` par défaut (car `K=1` EMA = `0.14–0.39`). Parité greedy vérifiée (`cap_fr` identique 80 tokens, `fib_py` bit-identique). Gains vs `spec=OFF` (wall-clock incluant prefill) :
  - `cap_en` (32 tok) : `9.90 → 19.38 tok/s` (`+95.8%`, `avg_accept=6.33–6.67`) ; final `alpha=0.25` : **`16.58 tok/s`**
  - `fib_py` (96 tok) : `10.18 → 10.94 tok/s` (`+7.5%`) ; final `alpha=0.25` : **`11.12 tok/s`**
  - `cap_fr` (80 tok) : `9.11 → 10.32 tok/s` (`+13.3%`) ; final `alpha=0.25` : **`10.08 tok/s`** (74 tok)
  - `wl_fr_chat` (160 tok) : `9.15 → 10.55 tok/s` (`+15.3%`, `avg_accept=3.50`)
  - `wl_py_code` (160 tok) : `9.56 → 11.04 tok/s` (`+15.5%`, `avg_accept=2.40`)
  - `wl_ngram` (160 tok) : `7.61 → 11.49 tok/s` (`+51.0%`, `avg_accept=3.11`)
- **Déploiement Lemonade natif (`%USERPROFILE%\.cache\lemonade\bin\flm\npu\`, `version.txt = v1.0.17`)** : `flm.exe`, `dory2_npu.dll`, `dory2_mvm_q4k.xclbin`, `dory2_mvm8_q4k.xclbin` déployés (`dory2_mvm_mix.xclbin` et `prefill.xclbin` préservés). Test live HTTP 200 sur `127.0.0.1:11434` (`dory2-4b-FLM`) :
  - `/api/v1/completions` (`"The capital of France is"` → `" Paris"`) : **`16.03 tok/s`** (`2.00 s` warm, 32 tok)
  - `/api/v1/chat/completions` (`fr_chat` 160 tok) : **`10.14 tok/s`** wall (`15.78 s`)
  - `/api/v1/chat/completions` (`py_code` 160 tok) : **`10.37 tok/s`** wall (`15.42 s`)
  - `/api/v1/chat/completions` (`ngram` 160 tok) : **`12.10 tok/s`** wall (`13.22 s`)

## 2026-12-27 13:55 — Prefill wide Q4_K (`dory2_prefill_q4k.xclbin`) + Prefix Slot Cache + Continuous Batching (`M=8`)
- **Wide Q4_K Prefill + optimisation `cond` CPU** :
  - `dory2_prefill_q4k.xclbin` (215 258 o, `dequant_mm_bfp16_rtm2_glu_512x512x512`, zero-copy sur les 1,90 Go de BOs Q4_K existants, `check_rtp` + `check_memtile_bds` OK) intégré via `DORY2_NPU_PREFILL_Q4K=1`, `DORY2_PREFILL_MIN_L=25`.
  - Sondes NPU réelles `L=64` et `L=256` : `L0.gdp.VKQZ.pf` `cos=0.999532–0.999533`, `L0.gdp.out_proj.pf` `cos=0.999837–0.999838`, `L1.mlp.down_relu2.pf` `cos=0.999931`, `nonfinite=0`.
  - `linear_i8_avx512` réécrit en tuilage `l`-outer (4) / `r`-inner (4) à 16 accumulateurs ZMM + parallélisation OpenMP des boucles `layer_batch` et `scale_rows_inplace` → `cond` à `L=532` ramené de **`987,0 ms` à `345,1 ms`** (**×2,86**).
  - Benchmarks prefill (`pf_q4k_v2`, logprobs bit-identiques à `v1`, `" Paris"` `-0.17627`) :
    - `L=32` : **`91,29 tok/s`** (`350,5 ms`) — avant ~52 tok/s
    - `L=57` : **`110,64 tok/s`** (`515,2 ms`)
    - `L=132` : **`150,32 tok/s`** (`878,1 ms`) — avant `52,71 tok/s` (**×2,85**)
    - `L=257` : **`193,72 tok/s`** (`1326,7 ms`) — (**×3,7**)
    - `L=532` : **`176,55 tok/s`** (`3013,4 ms`)
- **Dynamic KV + Native `PrefixSlotCache` (`flm_state_api` v2)** :
  - `KV` alloué dynamiquement par blocs de 1024 tokens ; `D2ST` `state_save`/`state_load` + `dory2_npu_state_api` attaché dans `Dory2::load_model()` (`min_boundary=64`, `min_end_gain=32`).
  - Vérifié sur `flm.exe` et Lemonade : préfixe système partagé de 209 tokens sauvé en boundary slot 1 (`54 315 008 o`), `pfx_2` et `pfx_3` font **HIT** (`cached=209/233`, 90 %).
- **Continuous Batching intelligent (`flm_batch_api` v2 + `dory2_batch::batcher`)** :
  - `DORY2_BATCH=8` activé par défaut dans `server_routes.cpp` pour `family="dory2"`.
  - Ordonnancement : **1 requête active (queue vide)** → conserve spéculation `n-gram` (`dory2_npu::speculate`) ; **2–8 requêtes actives** → `forward_multi_slot_step` sur `dory2_mvm8_q4k.xclbin` (1 seule lecture des 1,90 Go de poids pour tous les sous-agents).
  - Fix MSVC `SlotCtx` : `std::vector<std::unique_ptr<SlotCtx>> saved_slots` + `friend` sur `dory2_npu_{state,batch}_api`.
  - Validation `flm.exe` (`batch_verify_v1`) :
    - Solo `wl_fr_chat` : `10,29 tok/s` wall (`spec steps 14 / 23 tok`) ; `wl_ngram` : `13,10 tok/s` wall (`spec steps 29 / 79 tok`) ; `solo_0` : `13,43 tok/s` wall (`cached=209`).
    - 4 sous-agents simultanés : **`26,94 tok/s`** agrégé (`6,73 tok/s`/agent, `mean active slots 4`, **`exact_match=True`** vs `solo_0`).
    - 8 sous-agents simultanés : **`42,31 tok/s`** agrégé (`5,29 tok/s`/agent, `mean active slots 8`).
- **Déploiement Lemonade natif (`%USERPROFILE%\.cache\lemonade\bin\flm\npu\`, `version.txt = v1.0.17`)** :
  - `flm.exe`, `dory2_npu.dll`, `dory2_prefill_q4k.xclbin`, `dory2_mvm_q4k.xclbin`, `dory2_mvm8_q4k.xclbin` déployés (`dory2_mvm_mix.xclbin` et `prefill.xclbin` préservés).
  - Test live HTTP 200 sur `127.0.0.1:11434` (`dory2-4b-FLM`) : Lemonade forwarde bien les requêtes en parallèle :
    - `wl_ngram` : **`12,37 tok/s`** wall (`11,32 s`, 140 tok)
    - `pfx_1` miss (slot 1, 209 tok) → `pfx_2` / `pfx_3` **HIT** (`cached=209`)
    - `solo_0` : **`13,19 tok/s`** wall (`7,28 s`, 96 tok)
    - 4 sous-agents simultanés : **`25,35 tok/s`** agrégé (`6,34 tok/s`/agent, **`exact_match=True`**)
    - 8 sous-agents simultanés : **`42,06 tok/s`** agrégé (`5,26 tok/s`/agent)
- **Hygiène & tests** : WSL `/tmp` propre, `9,12 Go` libres sur `C:`, `pytest tests -q` : **`3 passed in 11.04s`**.

## 2026-12-27 15:15 — Option A (Pool passif bas-CPU), DORY2_PREFILL_LOOPS et Option C (dory2_gdp.xclbin + warm switches)
- **Option A — Élimination complète d'OpenMP (VCOMP140.DLL)** :
  - dory2_thread_pool.hpp (std::mutex + std::condition_variable, zéro spin-wait, thunk zéro-alloc, std::atomic emaining_, défaut DORY2_CPU_THREADS=4, DORY2_CPU_LOW_PRIO=0).
  - Suppression de tous les #pragma omp restants : 8 dans dory2_npu_q4k.hpp, 27 dans dory2_npu.cpp, et **8 oubliés dans dory2_npu_mm.hpp** (dont linear_bf16_avx512 _proj/_proj, 32_to_bf16_fast, f16_to_f32_fast qui tournaient en mono-thread après retrait de /openmp). Vérifié :   #pragma omp dans detail/dory2_npu/, VCOMP140.DLL absent de dory2_npu.dll (dumpbin /DEPENDENTS).
  - Seuils do_par ajustés pour éviter les réveils condvar inutiles sur L==1 (linear_i8_avx512, linear_bf16_avx512, ttn_batch).
- **Option C — Kernel AIE2P custom dory2_gdp.xclbin + warm switches dory2.switches** :
  - Topologie 8 col × 4 lignes = 32 cores (zéro RTP, S_local en buffer 24 Ko, 	ext=3712 B, bss=0 B), dory2_gdp.xclbin (209 Ko) + dory2.switches (689 Ko, ie2p-launchlib, 9 transitions).
  - Sondes NPU réelles : gdp.solo.mvm o_cos=0.999999 ( ,97 ms vs  ,90 ms), gdp.pf64.pf **o_cos=1.000000 (2,30 ms vs 24,99 ms CPU)**, gdp.bat4.mvm8 o_cos=0.999999 (1,93 ms vs 1,55 ms), 
onfinite=0, L=5 " Paris" #1 −0,17074.
  - Fix chunking L=257 (128+128 NPU + 1 CPU si < gdp_min_L=32) et DORY2_NPU_GDP_MULTI=0 par défaut (atch8 évite 6,1 Mo/couche de DMA état à L=1).
- **Benchmark A/B propre (NPU libre, Ryzen AI 7 350 8c/16t)** :
  - OpenMP 16t (réf précédente) : CPU ~95–100 %, pf257 193,72 tok/s, wl_fr_chat 10,29, wl_ngram 13,10, at8 42,31 tok/s.
  - 2_gdp0_t1 (1t, GDP=0) : pf257 56,30 (CPU 5,4%), spec 6,59 / 6,38 (CPU 3,8%), pfx_2 6,69s (CPU 4,1%), at8 22,97 (CPU 4,6%).
  - 2_gdp0_t2 (2t, GDP=0) : pf257 85,27 (CPU 9,0%), spec 7,41 / 7,62 (CPU 5,3%), pfx_2 5,75s (CPU 5,8%), at8 26,43 (CPU 7,0%).
  - 2_gdp1_t2 (2t, GDP=1 min_L=32) : pf257 86,19 (CPU 8,5%), spec 7,65 / 8,21 (CPU 4,5%), pfx_2 5,78s (CPU 5,6%), at8 28,25 (CPU 6,6%).
  - **2_gdp0_t4 (4t, GDP=0 — défaut retenu)** : pf257 **123,49** (CPU 13,0%), spec 7,55 / 8,33 (CPU 6,7%), pfx_2 **5,46s** (CPU 7,4%), at8 **36,01** (CPU 10,0%).
  - 2_gdp1_t4 (4t, GDP=1 min_L=32) : pf257 117,22 (CPU 13,7%), spec 7,97 / 8,45 (CPU 6,1%), pfx_2 5,71s (CPU 7,7%), at8 32,48 (CPU 10,1%).
  - **Parité greedy 4 agents (atch4)** : DORY2_NPU_GDP=0 → **exact_match=True** ; DORY2_NPU_GDP=1 → exact_match=False (écart d'arrondi BF16 q/k/v vs FP32 CPU sur split cached=209 + 22 CPU vs 128+103 NPU). Défaut final fixé à **DORY2_CPU_THREADS=4**, **DORY2_NPU_GDP=0** (opt-in 1).
- **Stage 2 — DORY2_PREFILL_LOOPS (2t, GDP=1 min_L=32)** :
  -   (exact K=3, défaut) : L=128 49,59, L=257 79,33, L=262 90,96, L=532 84,17 tok/s | L=5 " Paris" #1 -0.17627 | ecall233 exact | ib_py OK.
  - 1 (clone  →1,2) : L=128 **159,16** (×3,21), L=257 **167,83** (×2,12), L=262 **172,62** (×1,90), L=532 **156,35** (×1,86) | L=5 décalé (: " + ", #1=1058 -0.970) | ecall233 exact | ib_py OK.
  - 2 (clone 1→2) : L=128 64,92, L=257 88,15, L=262 119,54, L=532 111,47 tok/s | L=5 décalé (: " + ", #1=1058 -1.270) | ecall233 exact | ib_py OK.
- **Déploiement Lemonade natif (%USERPROFILE%\.cache\lemonade\bin\flm\npu\, ersion.txt = v1.0.17) & test live HTTP 200** :
  - Déployés : lm.exe, dory2_npu.dll (2 983 424 o), dory2.switches (704 549 o), dory2_gdp.xclbin (213 962 o), dory2_prefill_q4k.xclbin, dory2_mvm_q4k.xclbin, dory2_mvm8_q4k.xclbin (dory2_mvm_mix.xclbin et prefill.xclbin préservés).
  - Test live http://127.0.0.1:11434/api (dory2-4b-FLM, PID 19296, défauts cpu_threads=4, GDP=0) :
    - spec (wl_fr_chat 7,61, wl_ngram 8,70 tok/s) : **lm_cpu = 6,8 %** (1,09c)
    - prefix (pfx_2 **5,19 s** HIT 209/233, pfx_3 6,80 s HIT 209/234) : **lm_cpu = 7,5 %** (1,19c)
    - atch4 (solo_0 **9,37 tok/s**, atch4 **17,37 tok/s** agg, **exact_match=True**) : **lm_cpu = 7,2 %** (1,16c)
    - atch8 : **38,97 tok/s agg** (4,87 tok/s/agent, 19,71 s pour 768 tok) : **lm_cpu = 9,5 %** (1,52c)
- **Nouvelles variables d'environnement** : DORY2_CPU_THREADS (défaut 4), DORY2_CPU_LOW_PRIO (défaut  ), DORY2_PREFILL_LOOPS (défaut  ), DORY2_NPU_GDP (défaut  ), DORY2_NPU_GDP_MIN_L (défaut 32), DORY2_NPU_GDP_MULTI (défaut  ).
- **GitHub** : aucun commit ni push effectué (conformément à la demande de l'utilisateur).

## 2026-12-27 16:15 — Fix race PassivePool + Upgrade dory2_gdp en FP32 complet (3-limb ~6e-8)
- **Fix race PassivePool** (dory2_thread_pool.hpp) : suppression de std::atomic<int> next_worker_ au profit d'un wid permanent par thread worker (1..total_-1) pour éliminer tout risque de deadlock inter-génération.
- **Upgrade dory2_gdp en FP32 complet** (dory2_gdp.cc, dory2_npu_q4k.hpp, dory2_npu.cpp) :
  - 2 blocs d'entrée 1536 B par token (Block A : q[64], k[3][64], dec[3], beta[3][3] FP32 copiés sur pile ; Block B : [3][3][32] FP32), 1 seul buffer d'entrée verrouillé à la fois (zéro changement IRON).
  - MAC 3-limb triangulaires (mac_limbs3_f32_tri, mac_limbs3_tri, msc_limbs3_f32_tri) partout dans gdp_head_step.
  - Buffers gdp_sw_in portés à 16 Mo (PF/MVM8) et 2 Mo (MVM).
  - Recompilé proprement en WSL : dory2_gdp.xclbin (259 Ko), dory2.switches (695 Ko, check_rtp: 128 RTP buffers OK, /tmp/dory2_sw nettoyé).
- **Sondes NPU réelles (FP32)** :
  - gdp.solo.mvm (nst=1 L=1) : **o_cos=1.000000 s_cos=1.000000 maxabs=0.00000 nonfinite=0** (1,23 ms vs  ,39 ms)
  - gdp.pf64.pf (nst=1 L=64) : **o_cos=1.000000 s_cos=1.000000 maxabs=0.00000 nonfinite=0** (4,15 ms vs 25,24 ms CPU)
  - gdp.bat4.mvm8 (nst=4 L=1) : **o_cos=1.000000 s_cos=1.000000 maxabs=0.00000 nonfinite=0** (1,50 ms vs 1,56 ms)
  - L=5 " Paris" : **#1 -0.17627 (6993)** (bit-identique CPU FP32, vs -0.17074 en BF16).
  - L=22 (solo_0 vs gent_0) : top-8 logprobs bit-identiques (#1 -0.07954, #2 -2.57954).
- **Isolation exacte de la parité atch4** :
  - gdp0_b0 == gdp1_b0 : **True** (le batch 4 agents sous FP32 GDP=1 est 100 % identique à GDP=0).
  - solo0 == solo1 : **True** ; min_L=250 (switches chargés, GDP CPU) : **exact_match=True**.
  - Un seul mot diverge au car. 262 ("obey them strictly" vs "obey formatting constraints strictly") entre solo (M=1) et atch4 (M=8) — y compris avec DORY2_SPEC=0 — par tie-break irréductible ~1e-7 (1 ULP FP32) entre 3-limb AIE2P conv_even et FMA AVX-512.
- **Benchmark vitesse & CPU% (b_bench.ps1)** :
  - p32_gdp1_t4 (4t, FP32 GDP=1 min_L=32) : pf257 98,11 tok/s (CPU 11,2%), spec 7,82 / 8,22 (CPU 6,6%), pfx_2 5,54 s (CPU 7,6%), at8 32,40 tok/s (CPU 10,4%).
  - p32_gdp1_t2 (2t, FP32 GDP=1 min_L=32) : pf257 48,09 tok/s (CPU 8,6%), spec 7,35 / 7,56 (CPU 5,1%), pfx_2 5,71 s (CPU 5,4%), at8 26,26 tok/s (CPU 7,2%).
  - Défauts conservés : **DORY2_CPU_THREADS=4**, **DORY2_NPU_GDP=0** (opt-in 1 désormais FP32-exact).
- **Redéploiement & test live Lemonade (ersion.txt = v1.0.17)** :
  - dory2_npu.dll (2 983 936 o), dory2.switches (711 679 o), dory2_gdp.xclbin (264 650 o) déployés (dory2_mvm_mix.xclbin et prefill.xclbin préservés).
  - Test live http://127.0.0.1:11434/api (dory2-4b-FLM) : warmup HTTP 200 (" Paris."), solo_0 8,78 tok/s, atch4 **23,98 tok/s agg** (exact_match=True, **lm_cpu = 7,3 %**), atch8 **35,62 tok/s agg** (lm_cpu = 8,9 %).
- **GitHub** : aucun commit ni push.

## 2026-12-27 17:17 — Split fast prefill par défaut (DORY2_PREFILL_LOOPS=1, TAIL=1, MIN_L=32) + déploiement Lemonade
- **Correction du décalage du 1er token** (dory2_npu.cpp) : découpe tout prefill L >= 32 en L - tail tokens exécutés à 1 boucle (clone KV/GDP vers 1..K-1, skip_lmhead=true) suivis des 	ail derniers tokens raffinés à K=3 boucles complètes. Les prompts courts (L < 32) passent directement en K=3 exact.
- **Benchmark (	ask-1747, 4t, GDP=0, NPU libre)** :
  - k3_exact (pl=0) : L=128 123,91, L=257 126,26, L=532 118,59, L=262 131,39 tok/s (pf_cpu=12,4%) | atch4 24,29 (exact_match=True), atch8 33,19.
  - **pf1_t1 (pl=1, tail=1, défaut retenu)** : L=257 **147,58–214,77**, L=532 **203,09–219,14**, L=262 **224,34 tok/s** (pf_cpu=9,3%) | **9/9 top-1 identiques à K=3** (L=5 " Paris" #1 -0.17627, ecall262 exact, py_bug exact) | wl_ngram **17,28 tok/s** | atch4 **exact_match=True** | atch8 **34,78**.
  - pf1_t1_L5 (min_L=2, tail=1) : même à L=5, "The capital of France is" retourne **" Paris." (#1 = 6993)** (décalage corrigé).
  - pf1_t4 / pf1_t8 : exact_match=False (pf1_t4 boucle sur ecall262) → 	ail=1 clairement supérieur.
- **Test live Lemonade (dory2-4b-FLM, ersion.txt = v1.0.17, défauts cpu_threads=4, GDP=0, prefill_loops=1, tail=1)** :
  - warmup : HTTP 200 (" Paris." -> ")
  - spec : wl_fr_chat = 7,57, **wl_ngram = 14,27 tok/s** — **lm_cpu = 5,7 %** ( ,92c)
  - prefix : pfx_2 HIT 209/233, pfx_3 6,28 s HIT 209/234 — **lm_cpu = 6,4 %** (1,03c)
  - atch4 : solo_0 = 7,29, **atch4 = 21,39 tok/s agg** (exact_match=True) — **lm_cpu = 6,6 %** (1,06c)
  - atch8 : **38,45 tok/s agg** (4,81/agent, gent_4 Au / 79) — **lm_cpu = 9,2 %** (1,47c)
- **Guide PR upstream** : docs/UPSTREAM_PR_FLM.md créé pour ROCm/FastFlowLM.
