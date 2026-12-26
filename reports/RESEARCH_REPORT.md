# Gravity Spy — Relatório Científico Automatizado

**Gerado em:** 2026-12-26 20:58 UTC  
**Fonte de dados:** `hdf5`  
**Backend de clustering:** `hdbscan`

> **MODO DE PESQUISA:** Execução em dados públicos do *Gravity Spy* (Zenodo 1486046).

## 1. Integridade do Dataset & Anti-Leakage

- Verificação de *data leakage*: **APROVADA**
- Janela temporal mínima exigida entre splits (mesmo IFO): `2.0` s
- Menor distância temporal observada entre splits: `2.017` s
- Contagem por split: `{'test': 1185, 'train': 5570, 'val': 1211}`

## 2. Classificação Supervisionada (Baseline)

- Run: `convnext_tiny_full_hdf5` | Melhor época: `14` | Temperatura calibrada: `1.053`

| Métrica (Teste) | Não Calibrado | Calibrado (Temp. Scaling) |
| :--- | :---: | :---: |
| PR-AUC Macro | 0.9667 | 0.9666 |
| F1 Macro | 0.9529 | 0.9529 |
| Acurácia | 0.9696 | 0.9696 |
| ECE (Erro de Calibração) | 0.0207 | 0.0197 |

## 3. Modelagem Latente (β-VAE)

- Run: `beta_vae_full_hdf5` | Melhor época: `23`
- Melhor erro de reconstrução (val): `0.00443`
- Divergência KL (última época): `0.3324` (raw: `10.63`)
- Unidades latentes ativas (última época): `32`

## 4. Detecção de Anomalias & Clustering (UMAP + HDBSCAN)

- Amostras avaliadas (val + test): `2396`
- Modo de erro de reconstrução: `morphology_normalized`
- Clusters encontrados: `47` | Pontos de ruído (`-1`): `285`
- Silhouette score global: `0.5613`
- Limiar de reconstrução (`p99.5`): `10.339899`
- Gatilhos extremos (recon + entropia/densidade): `0`
- Separação média de score (anômalas − base): `14.878` (IC 95%: `[13.037557768603206, 16.759695653575676]`)
- Gatilho de descoberta disparado: **`True`**

### Ablação: MSE Bruto vs. Erro Normalizado por Morfologia

| Métrica (`top 10%` anomalias) | Taxa Base | MSE Bruto | Morfologia (nMSE + Grad) | Redução Relativa |
| :--- | :---: | :---: | :---: | :---: |
| Fração `Extremely_Loud` | 0.056 | 0.287 | 0.196 | 31.9% |

## 5. Teste Cego Inter-Campanha: LIGO H1 O3b (`Zenodo 5649212`)

- Amostras O3b avaliadas: `360` | Alinhamento de luminância HDF5↔PNG: `True`
- Clusters HDBSCAN em O3b: `4` | Silhouette: `0.6343`

### Controle Positivo: Detecção de Classes Inéditas de O3 (`Fast_Scattering` & `Blip_Low_Frequency` vs. Classes O1/O2)

| Score OOD (não supervisionado / cego) | AUROC | PR-AUC |
| :--- | :---: | :---: |
| `composite_ood` | 0.4216 | 0.5753 |
| `morphology_error` | 0.3489 | 0.4929 |
| `raw_mse` | 0.4689 | 0.5633 |
| `mahalanobis` | 0.5844 | 0.6276 |
| `classifier_entropy` | 0.7026 | 0.7493 |

### Resumo por Subgrupo O3b

| Subgrupo O3b | N | Score Médio | Morfologia (med) | Mahalanobis (med) | Entropia (med) | SNR (med) | `f_peak` (Hz) | `Q` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `known_o1o2_class` | 122 | 0.41 | 0.933 | 3.89 | 0.061 | 10.6 | 53.2 | 22.6 |
| `low_conf_ambiguous` | 58 | 0.53 | 0.842 | 4.53 | 0.198 | 9.8 | 39.8 | 5.7 |
| `unseen_Blip_Low_Frequency` | 90 | -0.13 | 0.791 | 3.45 | 0.180 | 9.1 | 49.2 | 5.7 |
| `unseen_Fast_Scattering` | 90 | 0.51 | 0.818 | 7.18 | 0.250 | 9.6 | 30.5 | 11.3 |

### Top Candidatos Anômalos em O3b (para inspeção no Gravity Spy Talk)

| `gravityspy_id` | Grupo O3b | `ml_label` (Catálogo O3b) | Conf. | Score | Morfologia | Mahalanobis | Entropia | `f_peak` (Hz) | Duração (s) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `K8X2v0IWL2` | `known_o1o2_class` | `Scratchy` | 1.00 | 7.67 | 1.949 | 37.51 | 0.440 | 27.1 | 4.125 |
| `ij48Kmrirb` | `low_conf_ambiguous` | `Fast_Scattering` | 0.49 | 4.03 | 1.101 | 32.23 | 0.123 | 50.1 | 0.875 |
| `BBgYn4ak8R` | `known_o1o2_class` | `Extremely_Loud` | 1.00 | 3.39 | 0.947 | 34.23 | 0.093 | 269.3 | 4.000 |
| `nyl1t9xz2J` | `known_o1o2_class` | `Extremely_Loud` | 1.00 | 2.32 | 0.740 | 26.63 | 0.017 | 60.9 | 2.500 |
| `YyUvtXzHnn` | `known_o1o2_class` | `Helix` | 0.94 | 1.97 | 0.744 | 20.37 | 0.474 | 26.6 | 0.750 |
| `jSafjZMfQt` | `low_conf_ambiguous` | `Violin_Mode` | 0.18 | 1.91 | 0.804 | 21.90 | 0.031 | 23.5 | 2.750 |
| `Do8J55AdER` | `known_o1o2_class` | `Extremely_Loud` | 0.96 | 1.82 | 0.761 | 19.64 | 0.284 | 49.2 | 4.250 |
| `Mcbfpj4ZOe` | `low_conf_ambiguous` | `Scattered_Light` | 0.50 | 1.56 | 0.771 | 19.36 | 0.092 | 42.2 | 4.000 |
| `WLHBqomyQc` | `low_conf_ambiguous` | `Koi_Fish` | 0.39 | 1.43 | 0.799 | 15.09 | 0.395 | 32.2 | 2.000 |
| `jUot9RytaA` | `unseen_Blip_Low_Frequency` | `Blip_Low_Frequency` | 0.87 | 1.37 | 1.038 | 2.93 | 0.551 | 30.7 | 7.500 |
| `LZBcsTCyBe` | `low_conf_ambiguous` | `Scattered_Light` | 0.29 | 1.35 | 0.811 | 13.83 | 0.293 | 30.1 | 2.000 |
| `QACrWFaP4t` | `unseen_Fast_Scattering` | `Fast_Scattering` | 0.95 | 1.34 | 0.817 | 12.21 | 0.222 | 60.9 | 1.500 |

## 6. Análise de Erro do Classificador

- Erros no conjunto avaliado: `73` (taxa: `0.030`)
- Taxa de erro em alta entropia: `0.750`

| Par de Confusão (Real -> Predito) | Contagem |
| :--- | :---: |
| `Low_Frequency_Lines -> Low_Frequency_Burst` | 6 |
| `Extremely_Loud -> Koi_Fish` | 4 |
| `Low_Frequency_Lines -> No_Glitch` | 4 |
| `No_Glitch -> Extremely_Loud` | 4 |
| `Paired_Doves -> Extremely_Loud` | 4 |
| `Blip -> Tomte` | 2 |
| `Blip -> Repeating_Blips` | 2 |
| `Low_Frequency_Burst -> Low_Frequency_Lines` | 2 |
| `Low_Frequency_Burst -> Light_Modulation` | 2 |
| `No_Glitch -> Low_Frequency_Lines` | 2 |

