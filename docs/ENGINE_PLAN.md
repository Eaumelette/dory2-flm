# Plan engine FLM_DLL pour Dory 2.0 (P3)

> Rédigé le 25/12/2026 à partir de `vendor/FastFlowLM/flm-dev-kit/FLM_DLL/ADDING_A_NEW_MODEL.md`,
> `detail/qwen3_5vl_npu` (hybride attention + delta-net) et `detail/gemma4_12b_npu` (xref, 2e gén.).

## 0. Stratégie

1. Travailler dans `vendor/FastFlowLM` sur une branche git `dory2` (le clone reste la référence
   upstream : `git diff main` = notre patch PR).
2. Commencer par un **engine 100 % host** (CPU) compilable et testable sans NPU, branché sur
   `flm` ou testé via un harness `detail/dory2_npu/test_cpu`. On valide les logits contre
   `scripts/ref_dory2.py` (déjà exact vs llama.cpp BF16).
3. Ensuite seulement, ajouter les chemins NPU en réutilisant les xclbins existants
   (`dequant_mm`, attention générique) avec fallback host pour GDP/boucles.

## 1. Fichiers à créer/copier (miroir de gemma4_12b_npu)

```
vendor/FastFlowLM/
  flm-dev-kit/FLM_DLL/
    include/models/dory2/dory2_npu.hpp        classe dory2_npu : causal_lm (pimpl)
    detail/dory2_npu/
      dory2_npu_def.hpp       config.json -> dims + weight_desc_t (noms=Q4NX) + inv_freq (pas de RoPE)
      dory2_npu_detail.hpp    struct Impl (buffers, états par virtuel, KV par couche)
      dory2_npu.cpp           forward (decode 1 token), prefill, load_weights, clear_context, ...
      dory2_npu_sequence.cpp  gen_layer_seq etc (plus tard)
      dory2_cpu.hpp           noyau de référence host (RMS, cond, seam, GDP, attn, MLP)
      Makefile / CMakeLists.txt
    build_dory2.sh
  flm-dev-kit/FLM_Xclbin/Dory2/...            kernels (plus tard, voir §5)
  src/include/AutoModel/modeling_dory2.hpp
  src/common/AutoModel/modeling_dory2.cpp
  src/include/AutoModel/all_models.hpp        enum + tag "dory2:4b" + factory
  src/model_list.json, flm-dev-kit/FLM_DLL/model_list.json
  src/xclbins/Dory2.0-4B-NPU2/                xclbins
```

## 2. Dimensions (config.json / GGUF dory2.*)

`H=3072, V=131072, L_in=14, L_rec=24, L_out=14, max_loops=4, nc=256, adapter_rank=256,
nh=24, nkv=8, hd=128, hv=96, sv=32, hk=8, sk=64, m=3, kd=512, vd=3072, cd=11264 (conv k=4)`
`intermediate=12288, eps=1e-5, pattern = M-M-M*-...` (23 M, 23 -, 6 *), gates sans sigmoïde,
attention NoPE, RMSNorm groups 384 (12 têtes) dans GDP.

## 3. Chargement des poids depuis model.q4nx

- Layout Q4NX : `row_block=32, col_block=256, parallel_size=32, keep_block_in_2D=true`.
  - Q8_0 : bloc 8704 B = bf16 scales[8][32] (groupe-major) + int8 qs[256 cols][32 rows]
    (identique à `generic_decoding_layer/kernels/model_spec.h` Q8_0, `PARALLEL_ROWS=32`).
  - BF16 dense : vecteurs `[n]`, matrices `[rows=out, cols=in]`.
  - Cas particuliers : `mixer.conv1d.weight` `[11264, 4]` ; `mixer.a_proj` `[96, 3072]` ;
    `mixer.b_proj` `[288, 3072]` ; `ssm_a` `[96]` (déjà = -exp(A_log)) ; `lm_head` Q8_0
    `[131072, 3072]` ; `embed_tokens` BF16 `[131072, 3072]`.
- `weight_desc_t` : un set par type de couche (input GDP/MLP/attn, récurrent avec loop
  conditioning, output avec loop conditioning). Noms = clés Q4NX exactes de `SPEC_Q4NX_DORY2.md`.
  Les couches 14..37 sont partagées entre les boucles : ne charger que 52 sets physiques.
- `load_weights` : `embed` mappé bf16 (lookup par ligne), `lm_head` en Q8, `output_norm` en x.

## 4. Implémentation CPU de référence (`dory2_cpu.hpp`) — port de scripts/ref_dory2.py

Ordre de préfill (batch L tokens en fp32/bf16) :
1. `x = embed[ids]`
2. 14 couches d'entrée (pattern 0..13, sans conditioning).
3. `h_in = x ; state = x` ; conditions `c_k = cond_mlp(embed_sin(progress=(k+1)/K, budget=1))`
   pour k=0..K-1 (K=4 par défaut ; K paramétrable 1..4).
4. Pour k=0..K-1 :
   - `loop_input = state + h_in` ; `cur = loop_input`
   - si k>0 : `cur = rms(entry_norm) * (1+entry_gamma(c)) + entry_beta(c) + h_in * input_mix(c)`
   - 24 couches 14..37 avec condition `c` (gamma/beta + adapter + gate `1+lin(c)` sans sigmoïde)
   - `beta = sigmoid(state_update(loop_input)) * softplus(base_alpha_raw)`
     `new_state = state + beta*(cur-state)` ; `gate = exit_gate(c) + (k==0)` ; `state += gate*(new_state-state)`
5. `cur = state` ; 14 couches 38..51 avec `c_{K-1}` ; `rms(norm_f)` ; `lm_head` (dernier token).

Cache par appel (prefill) :
- Attention pleine : KV cache par couche virtuelle si `per_loop` (24*4 = 96 caches max), sinon
  partagé `last_loop` (les couches physiques 19,26,33,40,47,54 → 6 caches). Allouer
  `cache_layer[il]` comme dory2.cpp (`cache_layer= p` pour attn récurrente en last_loop).
- GDP : état récurrent `S[hv=96, sv=32, sk=64]` fp32 **par couche physique ET par boucle**
  (k distinct pour per_loop ; en pratique réinitialiser au début de chaque séquence) +
  conv state `[cd, k-1]` par couche et boucle.
- `checkpoint()/restore()` : sauver/restaurer state + KV + conv states (mêmes règles).

## 5. NPU (P3b/P3c)

- Décodage 1 token : `dequant_mm` / attention réutilisables ? Vérifier `kernel_assignment.md` :
  `dequant_mm.xclbin` (matmul bf16/Q8/Q4_1), `attn.xclbin` famille `generic_prefill_attention`
  (DH=128, GQA 1:3 → parfait pour 24/8=3), `layer.xclbin` (generic_decoding_layer, nécessite
  MODELE + model_spec ; Q8_0 body supporté si PARALLEL_ROWS=32 — c'est maintenant le cas).
- First light : matmuls via NPU et GDP (récurrence, conv, seam, condition) sur host.
- Puis kernels custom GDP (m=3 Householder, state rectangulaire 64×32) et boucle.
- Contrainte : kernel build Linux uniquement (WSL toolchain : `/root/flm-toolchain`), exécution
  NPU côté Windows via `flm`. Ne pas oublier : `.xclbin` et engine ne valident rien entre eux ;
  tout mismatch = sortie fausse silencieuse → tests xref cosinus ≥ 0.999 par étage.

## 6. Ordre d'exécution recommandé

1. Branche `dory2` dans vendor/FastFlowLM.
2. `dory2_npu_def.hpp` + test de chargement de tous les `weight_desc_t` (verify `ready()`).
3. `dory2_cpu.hpp` + `Impl` mode host : produire les logits du prompt test et comparer à
   `scripts/ref_dory2.py` (Paris top-1, logprobs écart < 0.1).
4. Boucles token par token (decode) : KV/state persistants, `forward(ids)`.
5. Intégration `AutoModel` + `model_list.json` + Lemonade (recette locale).
6. Chemins NPU + kernels.
