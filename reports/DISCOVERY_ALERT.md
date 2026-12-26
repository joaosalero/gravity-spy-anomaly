# DISCOVERY ALERT [CANDIDATO A NOVA CLASSE / OOD]

**Gerado em:** 2026-12-26 20:58 UTC | **Fonte:** `hdf5`

## 1. Evidência Estatística

- Clusters candidatos: `7`
- Gatilhos extremos (`recon >= p99.5`): `0`
- Silhouette score global: `0.5613`
- Diferença média de score (IC 95% bootstrap): `14.878` (`[13.037557768603206, 16.759695653575676]`)

## 2. Hipótese Física (Bandas de Frequência, Duração e SNR)

| Parâmetro Físico | Mediana Anômalas | Mediana Base | Dif. Média | IC 95% | p-value (Mann-Whitney U) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `peak_frequency` | 33.66 | 121.66 | -119.28 | [-190.215, -36.337] | 1.144e-11 |
| `duration` | 2.09 | 0.69 | 2.92 | [2.155, 3.771] | 1.482e-13 |
| `snr` | 33.57 | 14.12 | 140.26 | [15.845, 313.02] | 5.467e-07 |

## 3. Amostras Anômalas Prioritárias

| `gravityspy_id` | IFO | `event_time` | Classe Original | Cluster | Score | Recon | Mahalanobis | `f_peak` (Hz) | Duração (s) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `rvTpUssij2` | L1 | 1129312917.81 | Extremely_Loud | 0 | 26.51 | 10.35946 | 2.85 | 39.5 | 8.270 |
| `Vf3NSmoaJx` | L1 | 1128072511.94 | Extremely_Loud | 0 | 26.46 | 10.37074 | 2.85 | 39.5 | 7.125 |
| `nrDlpKi6Ea` | H1 | 1137071648.49 | No_Glitch | 0 | 26.41 | 10.35337 | 2.86 | 505.1 | 0.984 |
| `MEd9mpIlWK` | L1 | 1135665507.75 | Extremely_Loud | 0 | 26.41 | 10.35315 | 2.87 | 13.9 | 9.250 |
| `dPbcBZRzy9` | H1 | 1131613002.59 | No_Glitch | 0 | 26.39 | 10.32933 | 2.86 | 38.7 | 1.188 |
| `j9kF1gbnPh` | L1 | 1135698609.88 | Extremely_Loud | 0 | 26.38 | 10.33863 | 2.86 | 21.1 | 9.250 |
| `2BlP8i0u5o` | H1 | 1134929633.38 | No_Glitch | 0 | 26.37 | 10.33990 | 2.86 | 22.7 | 3.000 |
| `SdEhuzKVOJ` | H1 | 1135391746.88 | Extremely_Loud | 0 | 26.37 | 10.33990 | 2.86 | 19.4 | 19.375 |
| `lFRfrtTLjB` | L1 | 1131484811.88 | Extremely_Loud | 0 | 26.35 | 10.32691 | 2.85 | 20.1 | 11.875 |
| `bPPQbLjBTe` | L1 | 1136867193.88 | Extremely_Loud | 0 | 26.34 | 10.33801 | 2.86 | 24.7 | 13.596 |
| `GmsQ39ACch` | H1 | 1134738524.75 | Blip | 28 | 26.34 | 8.74778 | 2.96 | 211.5 | 0.375 |
| `7tZWTQLp7U` | L1 | 1135683890.88 | Extremely_Loud | 0 | 26.34 | 10.32050 | 2.86 | 18.1 | 11.510 |
| `lbk3VFRdoB` | H1 | 1133692856.73 | Low_Frequency_Burst | 0 | 26.33 | 10.33990 | 2.86 | 13.0 | 16.750 |
| `scUljVvsPv` | L1 | 1132342894.38 | Extremely_Loud | 0 | 26.32 | 10.33990 | 2.86 | 18.1 | 8.500 |
| `EVEzbxm6Wc` | H1 | 1129968108.24 | Paired_Doves | 0 | 26.32 | 10.33990 | 2.86 | 71.5 | 0.500 |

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

