# Gravity Spy — Relatório Científico Automatizado

**Gerado em:** 2026-12-26 20:33 UTC  
**Fonte de dados:** `subset_urls`  
**Backend de clustering:** `hdbscan`

> **MODO DE PESQUISA:** Execução em dados públicos do *Gravity Spy* (Zenodo 1486046).

## 1. Integridade do Dataset & Anti-Leakage

- Verificação de *data leakage*: **APROVADA**
- Janela temporal mínima exigida entre splits (mesmo IFO): `2.0` s
- Menor distância temporal observada entre splits: `2.017` s
- Contagem por split: `{'test': 130, 'train': 607, 'val': 130}`

## 2. Classificação Supervisionada (Baseline)

- Run: `convnext_tiny_baseline` | Melhor época: `18` | Temperatura calibrada: `1.672`

| Métrica (Teste) | Não Calibrado | Calibrado (Temp. Scaling) |
| :--- | :---: | :---: |
| PR-AUC Macro | 0.9445 | 0.9426 |
| F1 Macro | 0.9038 | 0.9038 |
| Acurácia | 0.9077 | 0.9077 |
| ECE (Erro de Calibração) | 0.0601 | 0.0436 |

## 3. Modelagem Latente (β-VAE)

- Run: `beta_vae_anomaly` | Melhor época: `24`
- Melhor erro de reconstrução (val): `0.00666`
- Divergência KL (última época): `0.5177` (raw: `16.57`)
- Unidades latentes ativas (última época): `32`

## 4. Detecção de Anomalias & Clustering (UMAP + HDBSCAN)

- Amostras avaliadas (val + test): `260`
- Clusters encontrados: `6` | Pontos de ruído (`-1`): `3`
- Silhouette score global: `0.4893`
- Limiar de reconstrução (`p99.5`): `0.054181`
- Gatilhos extremos (recon + entropia/densidade): `0`
- Separação média de score (anômalas − base): `8.710` (IC 95%: `[5.8527238098202155, 13.026819991916026]`)
- Gatilho de descoberta disparado: **`True`**

## 5. Análise de Erro do Classificador

- Erros no conjunto avaliado: `30` (taxa: `0.115`)
- Taxa de erro em alta entropia: `0.692`

| Par de Confusão (Real -> Predito) | Contagem |
| :--- | :---: |
| `Paired_Doves -> Extremely_Loud` | 4 |
| `Extremely_Loud -> None_of_the_Above` | 2 |
| `No_Glitch -> Extremely_Loud` | 2 |
| `None_of_the_Above -> Extremely_Loud` | 2 |
| `None_of_the_Above -> Wandering_Line` | 2 |
| `Scratchy -> None_of_the_Above` | 2 |
| `Extremely_Loud -> Koi_Fish` | 1 |
| `Light_Modulation -> Koi_Fish` | 1 |
| `Low_Frequency_Burst -> Paired_Doves` | 1 |
| `Low_Frequency_Burst -> Low_Frequency_Lines` | 1 |

