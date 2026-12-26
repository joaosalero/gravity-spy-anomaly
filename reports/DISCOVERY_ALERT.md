# DISCOVERY ALERT [CANDIDATO A NOVA CLASSE / OOD]

**Gerado em:** 2026-12-26 21:44 UTC | **Fonte:** `hdf5`

## 1. Evidência Estatística

- Clusters candidatos: `6`
- Gatilhos extremos (`recon >= p99.5`): `0`
- Silhouette score global: `0.7655`
- Diferença média de score (IC 95% bootstrap): `1.583` (`[1.5469780846657877, 1.6181155981254938]`)

## 2. Hipótese Física (Bandas de Frequência, Duração e SNR)

| Parâmetro Físico | Mediana Anômalas | Mediana Base | Dif. Média | IC 95% | p-value (Mann-Whitney U) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `peak_frequency` | 89.68 | 121.66 | -7.11 | [-98.952, 85.465] | 1.128e-01 |
| `duration` | 0.38 | 0.75 | -0.30 | [-0.708, 0.23] | 2.378e-03 |
| `snr` | 11.91 | 14.39 | -108.19 | [-143.491, -76.574] | 2.984e-03 |

## 3. Amostras Anômalas Prioritárias

| `gravityspy_id` | IFO | `event_time` | Classe Original | Cluster | Score | Recon | Mahalanobis | `f_peak` (Hz) | Duração (s) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `1d01isGjqx` | H1 | 1129802369.83 | Violin_Mode | 29 | 1.70 | 0.76885 | 4.34 | 2025.3 | 0.744 |
| `ngYqinnSk5` | L1 | 1165760964.65 | Violin_Mode | 29 | 1.69 | 1.06482 | 3.65 | 2046.3 | 0.677 |
| `m0MwMniWVG` | H1 | 1129802199.58 | Violin_Mode | 29 | 1.67 | 1.11827 | 2.12 | 2025.3 | 0.020 |
| `vInCy9H0JH` | H1 | 1129802393.47 | Violin_Mode | 29 | 1.67 | 1.12641 | 2.30 | 2025.3 | 0.020 |
| `oBSe4VZQhK` | H1 | 1131203374.26 | Blip | 9 | 1.66 | 0.88192 | 2.35 | 47.1 | 0.159 |
| `kIEqdAexCO` | H1 | 1134777033.15 | No_Glitch | 12 | 1.66 | 1.34666 | 3.16 | 404.8 | 0.291 |
| `hmGbG7tVVO` | H1 | 1132258534.92 | Blip | 9 | 1.65 | 0.76467 | 3.86 | 89.7 | 0.094 |
| `Vu6Xg4HDWK` | H1 | 1136038119.03 | Scattered_Light | -1 | 1.65 | 1.71126 | 3.99 | 50.6 | 2.000 |
| `5lL68EymOk` | H1 | 1127496023.49 | Helix | 40 | 1.65 | 0.96851 | 3.68 | 111.1 | 0.078 |
| `fFKJduOnVy` | H1 | 1129802326.49 | Violin_Mode | 29 | 1.64 | 1.10841 | 2.05 | 2025.3 | 0.016 |
| `MWL7JQeqp9` | H1 | 1131357114.92 | Blip | 8 | 1.64 | 0.81321 | 2.97 | 72.4 | 0.312 |
| `JXKE5PknTW` | H1 | 1134781905.12 | None_of_the_Above | 40 | 1.64 | 1.09926 | 3.28 | 324.8 | 2.039 |
| `esrQP4txC3` | L1 | 1131381807.72 | No_Glitch | -1 | 1.64 | 1.09078 | 1.99 | 82.2 | 0.500 |
| `NbWxLwmMTs` | H1 | 1131314330.88 | Scattered_Light | -1 | 1.63 | 0.95134 | 4.16 | 32.9 | 2.625 |
| `2vBW9hxKTS` | H1 | 1135076929.11 | Repeating_Blips | 40 | 1.62 | 1.21999 | 3.08 | 211.5 | 0.102 |

## 4. Avaliação Cética: Causas Instrumentais vs. Falsos Positivos

- [ ] Verificar se o alto erro de reconstrução resulta de recorte/rescaling (`crop_box`) ou saturação de pixel no espectrograma.
- [ ] Checar se o cluster corresponde apenas a uma sub-morfologia rara já conhecida (ex.: *Blip* de alta energia ou *Scattered Light* múltiplo).
- [ ] Inspecionar correlação com canais auxiliares (sísmicos, acústicos, magnéticos, controle de suspensão).
- [ ] Conferir se as amostras estão concentradas em um único `event_time`/turno de operação (ex.: manutenção ou tempestade local).

## 5. Próximos Passos de Validação Científica

1. Pesquisar os `gravityspy_id`s no fórum **Gravity Spy Talk (Zooniverse)** para verificar discussões prévias de voluntários e especialistas do LIGO.
2. Inspecionar os 4 tempos de janela *Omega-scan* (`0.5s`, `1.0s`, `2.0s`, `4.0s`) para confirmar morfologia temporal completa.
3. Re-treinar o β-VAE com semente diferente e conjunto completo (`trainingsetv1d1.h5`) para testar estabilidade do cluster.
4. Executar teste de veto em canais auxiliares antes de propor nova subclasse.

