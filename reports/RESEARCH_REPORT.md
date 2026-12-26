# Gravity Spy — Relatório Científico Automatizado

**Gerado em:** 2026-12-26 21:44 UTC  
**Fonte de dados:** `hdf5`  
**Backend de clustering:** `hdbscan`

> **MODO DE PESQUISA:** Execução em dados públicos do *Gravity Spy* (Zenodo 1486046).

## 1. Integridade do Dataset & Anti-Leakage

- Verificação de *data leakage*: **APROVADA**
- Janela temporal mínima exigida entre splits (mesmo IFO): `2.0` s
- Menor distância temporal observada entre splits: `2.017` s
- Contagem por split: `{'test': 1185, 'train': 5570, 'val': 1211}`

## 2. Classificação Supervisionada (Baseline)

- Run: `multiview_convnext_full_hdf5` | Melhor época: `6` | Temperatura calibrada: `0.637`

| Métrica (Teste) | Não Calibrado | Calibrado (Temp. Scaling) |
| :--- | :---: | :---: |
| PR-AUC Macro | 0.9692 | 0.9683 |
| F1 Macro | 0.9404 | 0.9404 |
| Acurácia | 0.9696 | 0.9696 |
| ECE (Erro de Calibração) | 0.1065 | 0.0072 |

## 3. Modelagem Latente (β-VAE)

- Run: `multiview_vae_full_hdf5` | Melhor época: `24`
- Melhor erro de reconstrução (val): `0.00416`
- Divergência KL (última época): `0.2069` (raw: `9.88`)
- Unidades latentes ativas (última época): `48`

## 4. Detecção de Anomalias & Clustering (UMAP + HDBSCAN)

- Amostras avaliadas (val + test): `2396`
- Modo de erro de reconstrução: `hybrid_semantic_physics`
- Clusters encontrados: `50` | Pontos de ruído (`-1`): `97`
- Silhouette score global: `0.7655`
- Limiar de reconstrução (`p99.5`): `5.190602`
- Gatilhos extremos (recon + entropia/densidade): `0`
- Separação média de score (anômalas − base): `1.583` (IC 95%: `[1.5469780846657877, 1.6181155981254938]`)
- Gatilho de descoberta disparado: **`True`**

### Ablação: MSE Bruto vs. Erro Normalizado por Morfologia

| Métrica (`top 10%` anomalias) | Taxa Base | MSE Bruto | Morfologia (nMSE + Grad) | Redução Relativa |
| :--- | :---: | :---: | :---: | :---: |
| Fração `Extremely_Loud` | 0.056 | 0.300 | 0.188 | 37.5% |

### Ensemble Multi-Visão (Teste O1/O2 Held-Out)

- Membros: `['convnext_tiny (multiview_gated)', 'resnet50 (multiview_gated)']`
- **Acurácia:** `0.9688` | **F1 Macro:** `0.9422` | **PR-AUC Macro:** `0.9693` | **ECE:** `0.0421`

## 5. Benchmark Cego Inter-Campanha: LIGO H1 O3b (`Zenodo 5649212`)

- Amostras O3b avaliadas: `360` | Views: `['url1', 'url2', 'url3', 'url4']` | Alinhamento HDF5↔PNG: `True`
- Clusters HDBSCAN em O3b: `7` | Silhouette: `0.6095`

### Benchmark OOD Completo (`Fast_Scattering` & `Blip_Low_Frequency` vs. Classes O1/O2)

| Método OOD (cego, ajustado apenas em O1/O2) | AUROC (IC 95%) | PR-AUC | FPR@95%TPR | AUROC `Fast_Scattering` | AUROC `Blip_Low_Freq` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hybrid_semantic_physics` | 0.7485 [0.691, 0.808] | 0.7798 | 0.6885 | 0.8528 | 0.6545 |
| `vim` | 0.7237 [0.669, 0.782] | 0.7996 | 0.8361 | 0.8863 | 0.5737 |
| `class_mahalanobis` | 0.7319 [0.678, 0.786] | 0.8148 | 0.8607 | 0.9080 | 0.5707 |
| `deep_knn` | 0.7179 [0.660, 0.775] | 0.8033 | 0.7705 | 0.9010 | 0.5439 |
| `react_energy` | 0.6838 [0.616, 0.751] | 0.7170 | 0.7459 | 0.6216 | 0.7481 |
| `ensemble_epistemic_jsd` | 0.7015 [0.636, 0.765] | 0.7374 | 0.6230 | 0.7653 | 0.6465 |
| `cross_timescale_jsd` | 0.6759 [0.616, 0.737] | 0.6984 | 0.7541 | 0.7039 | 0.6552 |
| `calibrated_entropy` | 0.7413 [0.683, 0.802] | 0.7748 | 0.6475 | 0.8219 | 0.6670 |
| `vae_mahalanobis` | 0.5848 [0.513, 0.659] | 0.6184 | 0.7295 | 0.7386 | 0.4230 |
| `vae_morphology_error` | 0.3783 [0.304, 0.458] | 0.5014 | 0.8443 | 0.3885 | 0.3689 |
| `vae_raw_mse` | 0.4677 [0.393, 0.536] | 0.5556 | 0.8115 | 0.6376 | 0.2923 |

### Perfis de Atenção Multi-Escala (Gated Attention: `0.5s | 1.0s | 2.0s | 4.0s`)

| Subgrupo O3b | `0.5 s` | `1.0 s` | `2.0 s` | `4.0 s` |
| :--- | :---: | :---: | :---: | :---: |
| `known_o1o2_class` | 0.278 | 0.262 | 0.240 | 0.221 |
| `low_conf_ambiguous` | 0.298 | 0.243 | 0.217 | 0.241 |
| `unseen_Blip_Low_Frequency` | 0.386 | 0.253 | 0.180 | 0.182 |
| `unseen_Fast_Scattering` | 0.186 | 0.242 | 0.272 | 0.300 |

### Resumo por Subgrupo O3b

| Subgrupo O3b | N | Score Primário | ViM (med) | Mahalanobis VAE | Entropia (med) | SNR (med) | `f_peak` (Hz) | `Q` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `known_o1o2_class` | 122 | -0.46 | -0.54 | 4.70 | 0.169 | 10.6 | 53.2 | 22.6 |
| `low_conf_ambiguous` | 58 | 0.09 | 0.02 | 5.72 | 0.299 | 9.8 | 39.8 | 5.7 |
| `unseen_Blip_Low_Frequency` | 90 | -0.05 | -0.30 | 4.39 | 0.264 | 9.1 | 49.2 | 5.7 |
| `unseen_Fast_Scattering` | 90 | 0.62 | 0.88 | 7.20 | 0.378 | 9.6 | 30.5 | 11.3 |

### Top Candidatos Anômalos em O3b (para inspeção no Gravity Spy Talk)

| `gravityspy_id` | Grupo O3b | `ml_label` (Catálogo O3b) | Conf. | Score | ViM | Cross-JSD | Entropia | `f_peak` (Hz) | Duração (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `tNFfKyQvkZ` | `low_conf_ambiguous` | `Violin_Mode` | 0.50 | 1.44 | 1.48 | 1.29 | 0.627 | 1822.5 | 0.180 |
| `osmtCCQhWx` | `unseen_Blip_Low_Frequency` | `Blip_Low_Frequency` | 1.00 | 1.43 | 1.43 | 1.31 | 0.702 | 49.2 | 0.422 |
| `I6ys2Ta6JJ` | `low_conf_ambiguous` | `Paired_Doves` | 0.48 | 1.40 | 1.42 | 0.71 | 0.576 | 39.8 | 0.375 |
| `xOCYmhmuaH` | `low_conf_ambiguous` | `Repeating_Blips` | 0.46 | 1.38 | 1.52 | 0.74 | 0.476 | 1822.5 | 0.280 |
| `apq3RToC8H` | `low_conf_ambiguous` | `Violin_Mode` | 0.36 | 1.36 | 1.31 | 1.36 | 0.486 | 1822.5 | 0.237 |
| `kCIxhq7eJc` | `known_o1o2_class` | `Violin_Mode` | 0.99 | 1.32 | 1.56 | 1.51 | 0.403 | 1822.5 | 0.057 |
| `JLDGofKitz` | `unseen_Fast_Scattering` | `Fast_Scattering` | 1.00 | 1.24 | 1.32 | 1.01 | 0.572 | 29.2 | 1.250 |
| `NTVYCX54bm` | `unseen_Blip_Low_Frequency` | `Blip_Low_Frequency` | 0.99 | 1.21 | 0.75 | 1.16 | 0.569 | 39.8 | 0.632 |
| `bfNVvzx1Hp` | `low_conf_ambiguous` | `Blip_Low_Frequency` | 0.38 | 1.20 | 1.21 | 0.81 | 0.570 | 39.8 | 0.315 |
| `XWDk0edtmF` | `unseen_Fast_Scattering` | `Fast_Scattering` | 0.99 | 1.18 | 1.46 | 0.33 | 0.515 | 30.7 | 1.750 |
| `UBSXqvLwfT` | `unseen_Fast_Scattering` | `Fast_Scattering` | 1.00 | 1.15 | 1.20 | 0.93 | 0.478 | 32.3 | 1.000 |
| `dJsOSwX8Ki` | `unseen_Fast_Scattering` | `Fast_Scattering` | 0.98 | 1.15 | 1.42 | -0.20 | 0.653 | 31.5 | 1.391 |

## 6. Análise de Erro do Classificador

- Erros no conjunto avaliado: `67` (taxa: `0.028`)
- Taxa de erro em alta entropia: `0.714`

| Par de Confusão (Real -> Predito) | Contagem |
| :--- | :---: |
| `Blip -> Koi_Fish` | 6 |
| `Low_Frequency_Lines -> Low_Frequency_Burst` | 6 |
| `Blip -> Tomte` | 4 |
| `Low_Frequency_Lines -> No_Glitch` | 4 |
| `No_Glitch -> Extremely_Loud` | 4 |
| `Paired_Doves -> Extremely_Loud` | 4 |
| `Blip -> Light_Modulation` | 3 |
| `Low_Frequency_Burst -> Paired_Doves` | 2 |
| `Low_Frequency_Burst -> No_Glitch` | 2 |
| `No_Glitch -> Low_Frequency_Lines` | 2 |

