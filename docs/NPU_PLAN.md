# Plan NPU pour Dory 2.0 (P3b / P3c)

> État : engine host validé (harness WSL + `flm run/serve dory2:4b` + Lemonade cloud provider).
> Objectif : déplacer les calculs sur le NPU XDNA2 (Krackan) via Windows `flm`, sans casser le chemin host.

## Contraintes découvertes

- XRT/NPU non accessible depuis WSL (le serveur `flm` Linux tourne donc en host pur ; `needs_npu_device=false`).
- Le NPU ne s'utilise que depuis `flm` Windows (XRT/XDNA sur l'hôte) → il faut un build Windows de `flm`
  (+ sous-modules déjà présents ; prévoir VS 2022 pour C++20/Rust tokenizers).
- Tout mismatch engine/xclbin/q4nx = sortie fausse silencieuse ou hang → valider par xref cosinus.

## Briques existantes candidates (dev kit)

| Besoin Dory 2.0 | Candidat existant | Remarques |
|---|---|---|
| Matmuls Q8_0 (projections, FFN, lm_head) | `dequant_mm` (`mm.xclbin` / `dequant_mm_bfp.xclbin`, famille `xclbins-dequant_mm_512x512x512`, `dequant_mm_*`) | Q8_0 layout `parallel_size=32` déjà aligné avec `generic_decoding_layer/kernels/model_spec.h` (PARALLEL_ROWS=32) |
| Attention pleine (NoPE, GQA 24/8 = 1:3, DH=128) | `attn.xclbin` de `generic_prefill_attention` famille **`attention_DH_128_GQA_1_3`** | causal, head_dim 128, ratio GQA 3 identique |
| Decode 1 token | `generic_decoding_layer` `layer.xclbin` par `MODEL_TYPE` | nécessite un `model_spec.h` Dory2 + layout de poids fusionnés attendu par le kernel ; commencer par prefill NPU + decode host |
| GDP (m=3 Householder, état 96×32×64, conv k=4) | **aucun kernel existant** | reste sur host (P3b), kernels custom P3c |
| Boucle / seam / conditionnement / gates | **aucun kernel existant** | host (vectoriel AVX512) ; coût faible vs matmuls |
| lm_head (131072×3072 Q8_0) | `lm_head`/`dequant_mm` | en premier : garder host, puis NPU |

## Découpage proposé

1. **Windows build de `flm`** (même arbre vendor, branche `dory2`) : VS Build Tools 2022, cmake, Rust/cargo,
  sous-modules ; `libdory2_npu.dll` compilée par `FLM_DLL/build.ps1` ou CMake ; copier dans `src/lib/xrt`.
2. **P3b — matmuls NPU dans l'engine** : sur le chemin `prefill` (batch), ajouter un mode
  `DORY2_NPU_MM=1` qui envoie chaque `linear_q80` sur `dequant_mm` (poids en BO, layout Q8_0),
  host fallback sinon. Attention via `attn.xclbin` DH128 GQA 1:3 (kv cache par couche virtuelle).
  GDP/conv/boucles/seam restent host. Comparer logits/harness vs réf PyTorch (cos ≥ 0.999, top-1 Paris).
3. **Decode** : mesurer le coût par token host (~1,5 s/token mesuré via flm serve) ; ajouter
  `generic_decoding_layer` pour la couche décodée si le layout le permet, sinon garder prefill NPU + decode host.
4. **P3c — kernels custom** : GDP (scan récurrent m=3, état rectangulaire), éventuellement boucle/gates ;
  build via toolchain WSL (`/root/flm-toolchain`, `xclbinutil` 2.25) ; validation host/NPU par étages.

## Rappels toolchain WSL (prête)

- `MLIR_AIE_DIR=/root/flm-toolchain/mlir-aie`, `PEANO_INSTALL_DIR=/root/flm-toolchain/peano/llvm-aie`
  (Peano 22.0.0+a36c62b9), `source flm-dev-kit/FLM_Xclbin/setup.sh` (sans `set -u`), CRLF normalisé par
  `scripts/wsl_fix_crlf.sh`.
- Test validé : `xclbins/Dequant_Q4_0_w128x512/build/xclbins/dequant.xclbin` (build complet IRON→MLIR→Peano→bootgen→xclbinutil).
- XRT 2.25 headers/libs dans `/root/xrtroot` (+ `xrt.pc`), exports pour : `libdrdrm-dev`, `uuid-dev`, `libedit-dev`, etc.

## Pré-requis Lemonade natif (plus tard)

- Aujourd'hui Lemonade passe par son provider cloud `wslflm` → `flm serve dory2:4b` WSL (host CPU).
- Pour le NPU dans Lemonade : build Windows de `flm` + entrée `dory2:4b` dans `server_models.json` Lemonade
  (ou recette locale) pointant sur le paquet `Dory2.0-4B-NPU2` + xclbins.
