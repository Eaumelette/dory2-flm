# Spécification du paquet Q4NX Dory 2.0 (convention projet)

> Version 0.2 (2026-12-25). Doit être lue avec `src/converter/configs/dory2.json` et
> `src/converter/q4nx/models/dory2.py`. Convention propre au projet, remplaçant le
> nommage interne de FLM tant qu'aucun engine upstream n'existe.

## 1. Blocs de quantification (décision qualité du 25/12)

Source officielle : **GGUF BF16** NVIDIA (OpenMDW 1.1). Le modèle est bouclé (24 couches
récurrentes × 4 boucles) avec `relu2` et des activations jusqu'à ~6000 : il est chaotique,
toute quantification supplémentaire s'amplifie.

| Type | Contenu | Bloc | Usage Dory 2.0 |
|---|---|---|---|
| **Q8_0** | bf16 scales + int8 | 8704 B / 32×256 | **toutes les matrices du corps** (attn q/k/v/o/z, ssm_out, ffn up/down) + `lm_head` |
| **BF16** | dense | — | embeddings, norms, scalaires SSM, `a_proj`/`b_proj`, **loop conditioning / seam / adapters** |

`q4nx_config` : `row_block_size=32`, `col_block_size=256`, `parallel_size=32`,
`keep_block_in_2D=true`.

Mesures sur « The capital of France is » (top-1 Paris, logprob) :
- vérité GGUF BF16 (llama.cpp) : **−0,3018** ; réf PyTorch = −0,3016 ;
- paquet Q8_0 (ce choix, **4,93 Go**) : **−0,3069**, top-8 à ≤ 0,07 de la vérité ;
- variante Q4_1 (3,41 Go) : −0,5348 (rangs 2-5 bruités) ; conditionnement en BF16 sans effet ;
- paquet converti depuis le GGUF communautaire Q4_K_M (double quantification) : inutilisable (« a » au lieu de Paris).

Le convertisseur sait toujours produire du Q4_1 (`default_tensor_type`/entrées Q4_1 dans
`configs/dory2.json`) mais ce n'est pas le paquet de référence.

## 2. Nommage Q4NX

Globaux :

| Tenseur Q4NX | Source HF | Source GGUF | Type |
|---|---|---|---|
| `model.embed_tokens.weight` | `model.embed_tokens.weight` | `token_embd.weight` | BF16 |
| `model.norm.weight` | `model.norm_f.weight` | `output_norm.weight` | BF16 |
| `lm_head.weight` | `lm_head.weight` | `output.weight` | Q8_0 |
| `model.loop_conditioner.mlp.0.weight/bias` | idem | `loop_cond_up` | BF16 |
| `model.loop_conditioner.mlp.2.weight/bias` | idem | `loop_cond_down` | BF16 |
| `model.loop_seam.entry_norm.weight` | idem | `loop_entry_norm.weight` | BF16 |
| `model.loop_seam.{entry_gamma,entry_beta,exit_gate,input_mix}.weight/bias` | idem | `loop_{entry_gamma,entry_beta,exit_gate,input_mix}` | BF16 |
| `model.state_update.proj.weight/bias` | idem | `state_update` | BF16 |
| `model.state_update.base_alpha_raw` | idem | `state_alpha.weight` | BF16 |

Par couche `i` (0..51) :

| Rôle | Tenseur Q4NX | GGUF | Type |
|---|---|---|---|
| norm pré-mixer | `model.layers.{i}.input_layernorm.weight` | `blk.{i}.attn_norm.weight` | BF16 |
| loop conditioning | `model.layers.{i}.loop_conditioning.{gamma_head,beta_head,gate_head}.weight/bias` | `blk.{i}.loop_{gamma,beta,gate}` | BF16 |
| adaptateur bas rang | `model.layers.{i}.loop_conditioning.{adapter_gate.weight,bias, up_proj.weight, down_proj.weight}` | `blk.{i}.loop_adapter_{gate,up,down}` | BF16 |
| attention pleine (`*`, NoPE, GQA 24/8) | `model.layers.{i}.attn.{q,k,v,o}_proj.weight` | `blk.{i}.attn_{q,k,v,output}.weight` | Q8_0 |
| MLP (`-`, relu2) | `model.layers.{i}.ffn.{up,down}_proj.weight` | `blk.{i}.ffn_{up,down}.weight` | Q8_0 |
| GDP (`M`) | `model.layers.{i}.attn.q_proj.weight`, `attn.k_proj.weight`, `attn.v_proj.weight`, `attn.z_proj.weight` | `blk.{i}.attn_{q,k,v,gate}.weight` | Q8_0 |
| GDP sortie | `model.layers.{i}.mixer.out_proj.weight` | `blk.{i}.ssm_out.weight` | Q8_0 |
| GDP alpha/beta | `model.layers.{i}.mixer.{a_proj,b_proj}.weight` | `blk.{i}.ssm_{alpha,beta}.weight` | BF16 |
| GDP scalaires | `...mixer.{ssm_a,dt_bias,norm.weight}` | `blk.{i}.ssm_a`, `blk.{i}.ssm_dt.bias`, `blk.{i}.ssm_norm.weight` | BF16 |
| GDP conv | `...mixer.conv1d.weight` | `blk.{i}.ssm_conv1d.weight` | BF16 |

Formes canoniques après squeeze des dims singleton de GGUFReader :
- matrices : `[rows=out, cols=in]` (GGUF stocke `[cols, rows]`) ;
- vecteurs (norms, biais, `dt_bias`, `ssm_a`, `base_alpha_raw`) : `[n]` ;
- `mixer.conv1d.weight` : **`[conv_dim=11264, k=4]`** ;
- `mixer.a_proj.weight` : `[96, 3072]`, `mixer.b_proj.weight` : `[288, 3072]`.

Notes :
- `blk.{i}.ssm_a` contient déjà `-exp(A_log)` (conversion HF→GGUF llama.cpp) ; ne pas réappliquer.
- `blk.{i}.attn_gate` (GGUF) = `z_proj` HF, gate de GDP.
- `blk.{i}.ssm_a.weight` accepté en alias.
- Couches `i < 14` : pas de `loop_conditioning` ; `i >= 14` : conditionnement (récurrentes 14..37 + sortie 38..51).
- Gates : `gate_head` et `exit_gate` = `1 + linéaire(c)` **sans sigmoïde** (piège majeur).

## 3. Architecture (vérifiée)

- 23 couches GDP (`M`), 23 MLP (`-`), 6 attention pleine (`*`) ; pattern 52 couches
  `M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-`.
- Bloc bouclé : 14 entrées → 24 récurrentes (14..37) × K (1..4, défaut 4) → 14 sorties (38..51).
- Condition `c` (256) : embed sinusoïdal base 100 (`progress=(k+1)/K`, `budget=1`), MLP 512→256 SiLU→256.
- Seam : `loop_input = state + h_in` ; pour k>0 norm entrée + gamma/beta + `input_mix` ;
  `beta = sigmoid(proj(loop_input)) * softplus(base_alpha_raw)` ;
  `new_state = state + beta*(cur-state)` ; `gate = exit_gate(c) + (k==0)` ; `state += gate*(new_state-state)`.
- GDP : m=3 étapes par token (conv1d k=4 sur `m*vd + (m+1)*kd = 11264`, SiLU), q/k L2-normés,
  têtes 96 (répétées depuis 8), décroissance scalaire `softplus(a)*ssm_a` appliquée à l'étape 0,
  beta sigmoïde par étape, état `S[hv, sv=32, sk=64]`, `out = S·q/sqrt(64)` de la dernière étape,
  `* silu(z)`, RMS-norm par groupes de 384 (12 têtes), poids `mixer.norm` (3072).
- Attention pleine : **NoPE** (pas de RoPE), 24 têtes Q / 8 KV, head_dim 128, causal.

## 4. Fichiers du paquet

```
out/dory2-bf16/           (paquet de référence, 4,93 Go)
  model.q4nx
  tokenizer.json
```
