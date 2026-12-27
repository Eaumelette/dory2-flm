# Cartographie du projet `dory2-flm`

```
<REPO_ROOT>\
├─ README.md                  point d'entrée
├─ .gitignore                 exclut .venv, modèles lourds, out/, work/
├─ .venv\                     Python 3.12 (uv) avec versions épinglées du convertisseur
├─ docs\
│   ├─ PLAN.md                plan complet vivant (phases, décisions, risques)
│   ├─ CARTOGRAPHIE.md        ce fichier
│   ├─ JOURNAL.md             journal daté des découvertes/avancées
│   └─ refs\llama.cpp-pr32766 extraits de la PR de référence (conversion/dory2.py, src/models/dory2.cpp, ...)
├─ src\
│   ├─ converter\             copie de travail de flm-dev-kit/FLM_Q4NX_Converter (on modifie ici)
│   │   ├─ configs\           un JSON par architecture (à créer : dory2.json)
│   │   ├─ q4nx\constants.py  enum ModelArch + noms + configs (à étendre)
│   │   ├─ q4nx\models\       sous-classes du convertisseur (à créer : dory2.py)
│   │   └─ convert.py         CLI
│   ├─ engine\                (à venir) référence CPU Dory 2.0 puis engine FLM_DLL
│   └─ ref\                   (à venir) outillage de comparaison logits/conversion
├─ scripts\                   scripts d'automatisation (téléchargement, vérifications)
├─ tests\                     tests du convertisseur / round-trip (à créer)
├─ models\                    entrées : GGUFs, safetensors, cache HF (non versionné)
│   └─ dory2-4b-hf-files\     config.json, tokenizer.json, index safetensors, chat_template (OK, ~17 Mo)
├─ out\                       paquets générés (model.q4nx, config.json, tokenizer...) (non versionné)
├─ work\                      brouillons, builds temporaires (non versionné)
└─ vendor\                    références upstream NON modifiées
    ├─ FastFlowLM\            clone shallow de ROCm/FastFlowLM (commit 7332b59, ~1,6 Go)
    │   ├─ flm-dev-kit\FLM_DLL\        engines C++20 par famille + ADDING_A_NEW_MODEL.md
    │   ├─ flm-dev-kit\FLM_Xclbin\     kernels NPU (IRON -> MLIR -> Peano -> aiecc), build Linux
    │   ├─ flm-dev-kit\FLM_Q4NX_Converter\  convertisseur de référence (copié dans src/converter)
    │   └─ src\                        application flm (AutoModel, model_list.json, xclbins attendus)
    └─ (llama.cpp non cloné : extraits PR uniquement, pour éviter le volume)
```

## Chemins de référence dans `vendor/FastFlowLM`

| Besoin | Chemin |
|---|---|
| Ajouter une famille au convertisseur | `flm-dev-kit/FLM_Q4NX_Converter/README.md` § « Adding a New Model Architecture » |
| Ajouter un modèle à FLM_DLL | `flm-dev-kit/FLM_DLL/ADDING_A_NEW_MODEL.md` |
| Exemple hybride attention + delta-net | `flm-dev-kit/FLM_DLL/detail/qwen3_5vl_npu/` |
| Exemple le plus récent (xref, 2e gén prefill) | `flm-dev-kit/FLM_DLL/detail/gemma4_12b_npu/` |
| Catalogue et xclbins | `vendor/FastFlowLM/src/model_list.json`, `vendor/FastFlowLM/src/xclbins/` |
| Buffer de dimensions / couches | `flm-dev-kit/FLM_DLL/include/` |

## Environnement local (25/12/2026)

- CPU : AMD Ryzen AI 7 350 (8 cœurs / 16 threads, AVX-512), 31,3 Go RAM.
- NPU : « NPU Compute Accelerator Device » OK (XDNA2, probablement Krackan Point).
- OUTILS : git 2.53, Python 3.12/3.13, uv 0.13.5, VS 2019 BuildTools (MSVC x64). **cmake absent du PATH**.
- WSL2 : **désactivé** (virtualisation non activée) — or les kernels `.xclbin` se compilent uniquement sous Linux.
- Disque C : 26,8 Go libres → limiter clones et téléchargements (GGUF Q4_K_M ~2,6 Go, BF16 ~7,9 Go).

## Commandes utiles

```powershell
$py = "<REPO_ROOT>\.venv\Scripts\python.exe"
& $py src\converter\convert.py --help
& $py -c "from q4nx.constants import ModelArch, ModelArchNames; print(ModelArch.DORY2 in ModelArchNames)"
& $py -m pytest tests -q
```
