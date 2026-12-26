# DISCOVERY ALERT [CANDIDATO A NOVA CLASSE / OOD]

**Gerado em:** 2026-12-26 20:33 UTC | **Fonte:** `subset_urls`

## 1. Evidência Estatística

- Clusters candidatos: `2`
- Gatilhos extremos (`recon >= p99.5`): `0`
- Silhouette score global: `0.4893`
- Diferença média de score (IC 95% bootstrap): `8.710` (`[5.8527238098202155, 13.026819991916026]`)

## 2. Hipótese Física (Bandas de Frequência, Duração e SNR)

| Parâmetro Físico | Mediana Anômalas | Mediana Base | Dif. Média | IC 95% | p-value (Mann-Whitney U) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `peak_frequency` | 149.41 | 121.66 | -189.27 | [-304.905, -41.348] | 9.321e-01 |
| `duration` | 4.04 | 0.56 | 2.04 | [0.479, 3.651] | 2.080e-03 |
| `snr` | 79.59 | 12.33 | 423.15 | [32.244, 871.699] | 1.177e-05 |

## 3. Amostras Anômalas Prioritárias

| `gravityspy_id` | IFO | `event_time` | Classe Original | Cluster | Score | Recon | Mahalanobis | `f_peak` (Hz) | Duração (s) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `ujZttgwQWE` | H1 | 1127972991.27 | Extremely_Loud | 1 | 29.06 | 0.06708 | 40.49 | 183.5 | 7.312 |
| `VXNQvmPe8a` | L1 | 1126703027.22 | Extremely_Loud | 1 | 17.32 | 0.05810 | 19.34 | 43.2 | 5.500 |
| `baA6zUOvVe` | H1 | 1134783859.41 | None_of_the_Above | 5 | 8.71 | 0.04480 | 6.00 | 274.6 | 4.035 |
| `5in7eQcINE` | L1 | 1135751281.05 | Low_Frequency_Burst | 1 | 8.65 | 0.02750 | 11.78 | 15.5 | 5.500 |
| `NBko0jc5uW` | H1 | 1135073715.50 | Light_Modulation | 5 | 7.96 | 0.03450 | 7.58 | 233.3 | 2.750 |
| `bEVrdpwTAf` | H1 | 1128538480.48 | Light_Modulation | 1 | 7.69 | 0.02501 | 10.83 | 80.7 | 0.562 |
| `pAngnmvl0C` | H1 | 1127445827.50 | Koi_Fish | 0 | 7.42 | 0.02308 | 9.86 | 183.5 | 1.375 |
| `VJkVXvcOt0` | H1 | 1126813938.91 | Light_Modulation | 1 | 7.15 | 0.02238 | 9.41 | 99.1 | 0.875 |
| `UTKplzEOCN` | L1 | 1134619233.74 | Low_Frequency_Burst | 1 | 6.80 | 0.02450 | 9.07 | 13.0 | 4.250 |
| `GxvYVcMTnJ` | H1 | 1129317903.63 | Extremely_Loud | 0 | 6.01 | 0.01522 | 9.60 | 41.9 | 7.250 |
| `afBMU7X11H` | L1 | 1133604695.80 | Extremely_Loud | 0 | 5.37 | 0.01718 | 7.73 | 324.8 | 8.625 |
| `cEQW2GMuXi` | H1 | 1127158580.27 | Light_Modulation | 1 | 4.70 | 0.01636 | 6.65 | 149.4 | 0.055 |
| `7QpSpTfAS4` | H1 | 1127316940.89 | None_of_the_Above | 5 | 4.56 | 0.02641 | 2.97 | 821.5 | 0.488 |
| `TkE6xwC6Bh` | H1 | 1135078801.48 | Wandering_Line | 5 | 4.51 | 0.02688 | 3.65 | 176.9 | 54.250 |
| `qqqmxq6X2J` | H1 | 1130781297.29 | Extremely_Loud | 0 | 4.42 | 0.01285 | 6.36 | 262.1 | 4.094 |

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

