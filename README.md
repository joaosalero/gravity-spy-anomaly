# gravity-spy-anomaly

Pipeline de pesquisa científica de nível sênior para **classificação multi-escala (4 janelas temporais)** e **descoberta cega de novas classes de *glitches* (OOD)** no **Gravity Spy (LIGO / Zooniverse)** — executado localmente em **WSL2/Ubuntu + RTX 4070 Super (12 GB)** sobre **31.864 espectrogramas *Omega-scan* (`7.966` eventos × `4` durações: `0.5s, 1.0s, 2.0s, 4.0s`)**, com benchmark cego inter-campanha em **LIGO Hanford O3b (`Zenodo 5649212`)** e renderização offline `2×2` em **`1080×1920 @ 60 fps` (`h264_nvenc`)**.

## Destaques & Contribuições Científicas Reais

1. **4-View Gated Attention (`ConvNeXt-Tiny` + `ResNet-50` + EMA + TTA físico):**
   - Teste (`n=1.185`, 22 classes, 67× desbalanceamento, barreira anti-leakage `±2.0 s`/IFO): **`Acurácia = 97.30%` (TTA)**, **`PR-AUC Macro = 0.9687`** (ensemble **`0.9693`**), **`ECE = 0.0072`** (**`0.72%` de erro de calibração** após *Temperature Scaling* `T = 0.637`, redução de `14.8×` vs `0.1065` bruto).
   - **Silhueta do espaço latente:** saltou de `0.5613` (1-view) para **`0.7655`** (4-view Gated Attention).
2. **Atenção interpretável descoberta automaticamente em classes inéditas de O3b:**
   - Sem **nunca** ver O3b no treino, o mecanismo de *Gated Attention* direcionou **`38.6%` da atenção à janela curta (`0.5 s`)** para **`Blip_Low_Frequency`** (transiente impulsivo) e **`30.0%` à janela longa (`4.0 s`)** para **`Fast_Scattering`** (arcos múltiplos em ~1–2 s).
3. **Métrica OOD original informada pela física — `Cross-Timescale JSD`:**
   - Divergência de Jensen-Shannon entre as predições das 4 escalas temporais do mesmo *glitch*: atingiu **`AUROC = 0.6759`**, superando `vae_mahalanobis` (`0.5848`) e `vae_raw_mse` (`0.4677`) na detecção cega de classes inéditas de O3b.
4. **Benchmark completo de 11 scores OOD (O1/O2 → O3b cego, zero *peeking*):**
   - **`class_mahalanobis`** detectou **`Fast_Scattering`** com **`AUROC = 0.9080`** (`deep_knn = 0.9010`, `vim = 0.8863`).
   - **`react_energy`** (ReAct p90 + Free Energy) liderou em **`Blip_Low_Frequency`** com **`AUROC = 0.7481`** (vs `0.2923` do MSE bruto!).
   - **`hybrid_semantic_physics`** (fusão rank-z não supervisionada) liderou no global com **`AUROC = 0.7485` (IC 95% `[0.691, 0.808]`)**, **`+0.281` AUROC acima do MSE bruto do VAE**.

## Arquitetura do Pipeline

```mermaid
flowchart LR
    A["Zenodo 1486046<br/>trainingsetv1d1.h5<br/>7.966 x 4 views"] --> B["src/data.py<br/>Anti-Leakage (±2s/IFO)"]
    B --> C["src/train.py (bfloat16 + EMA)<br/>4-View Gated ConvNeXt + ResNet50 + β-VAE 48D"]
    C --> D["Checkpoints (.pt)<br/>weights_only=True"]
    C --> E["Snapshots 4-View (.npz)<br/>allow_pickle=False"]
    O["Zenodo 5649212<br/>H1_O3b.csv (360 x 4 views)"] --> F["src/anomaly.py + src/ood_methods.py<br/>ViM · C-Mahal · DeepKNN · ReAct · JSD · Hybrid"]
    D --> F
    F --> G["src/research_report.py<br/>RESEARCH_REPORT + DISCOVERY_ALERT"]
    E --> H["src/render.py (Offline)<br/>2x2 Quad-View 1080x1920 @ 60fps NVENC"]
    F -.-> H
```

## Comparação com a Literatura Publicada (22 classes, Gravity Spy)

| Referência / Modelo | Escalas | Split / Protocolo | Acurácia | F1 Macro | ECE |
| :--- | :---: | :--- | :---: | :---: | :---: |
| *Wu et al., CQG 2025* (Gated Attention) | 4 views | Benchmark O4 | `94.1% ± 2.1%` | — | — |
| *Fernandes et al., CQG 2023* (`ConvNeXt`) | 1 view | O1/O2/O3 | `98.14%` | `96.84%` | — |
| *Fernandes et al., CQG 2023* (`ResNet-50` FT) | 1 view | O1/O2/O3 | `98.84%` | `97.65%` | — |
| **Nosso Baseline 1-View (`ConvNeXt-Tiny`)** | `1.0 s` | Anti-leakage `±2 s`/IFO | `96.96%` | `95.29%` | `0.0197` |
| **Nosso 4-View (`ConvNeXt-Tiny` + EMA + TTA)** | **4 views** | Anti-leakage `±2 s`/IFO | **`97.30%`** | **`94.52%`** | **`0.0072`** |
| **Nosso 4-View Ensemble (`ConvNeXt + ResNet50`)** | **4 views** | Anti-leakage `±2 s`/IFO | `96.88%` | `94.22%` | `0.0421` (`PR-AUC 0.9693`) |

> *Nota científica honesta:* comparações com artigos externos diferem em partições exatas, versões do dataset e tamanho de treino. Nossa barreira `±2.0 s`/IFO impede vazamento temporal entre splits; `ResNet-50` isolado (`90.43%` TTA) ficou abaixo do `ConvNeXt-Tiny`, mas adicionou diversidade epistêmica útil para OOD (`ensemble_epistemic_jsd AUROC = 0.7015`).

## Benchmark Cego OOD Inter-Campanha (O1/O2 → LIGO H1 O3b, n=360 × 4 views)

| Método OOD (ajustado só em O1/O2) | AUROC Global (IC 95%) | PR-AUC | FPR@95 | `Fast_Scattering` | `Blip_Low_Freq` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`hybrid_semantic_physics`** | **`0.7485` `[0.691, 0.808]`** | `0.7798` | `0.6885` | `0.8528` | `0.6545` |
| **`calibrated_entropy`** | `0.7413` `[0.683, 0.802]` | `0.7748` | `0.6475` | `0.8219` | `0.6670` |
| **`class_mahalanobis`** | `0.7319` `[0.678, 0.786]` | **`0.8148`** | `0.8607` | **`0.9080`** | `0.5707` |
| **`vim`** | `0.7237` `[0.669, 0.782]` | `0.7996` | `0.8361` | `0.8863` | `0.5737` |
| **`deep_knn`** | `0.7179` `[0.660, 0.775]` | `0.8033` | `0.7705` | `0.9010` | `0.5439` |
| `ensemble_epistemic_jsd` | `0.7015` `[0.636, 0.765]` | `0.7374` | **`0.6230`** | `0.7653` | `0.6465` |
| **`react_energy`** | `0.6838` `[0.616, 0.751]` | `0.7170` | `0.7459` | `0.6216` | **`0.7481`** |
| **`cross_timescale_jsd`** *(novel)* | `0.6759` `[0.616, 0.737]` | `0.6984` | `0.7541` | `0.7039` | `0.6552` |
| `vae_mahalanobis` (48D) | `0.5848` `[0.513, 0.659]` | `0.6184` | `0.7295` | `0.7386` | `0.4230` |
| `vae_raw_mse` | `0.4677` `[0.393, 0.536]` | `0.5556` | `0.8115` | `0.6376` | `0.2923` |
| `vae_morphology_error` | `0.3783` `[0.304, 0.458]` | `0.5014` | `0.8443` | `0.3885` | `0.3689` |

### Perfis de Atenção Multi-Escala Aprendidos (em eventos inéditos de O3b)

| Subgrupo O3b | `0.5 s` | `1.0 s` | `2.0 s` | `4.0 s` | Leitura Física |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `known_o1o2_class` | `0.278` | `0.262` | `0.240` | `0.221` | Distribuição balanceada |
| `low_conf_ambiguous` | `0.298` | `0.243` | `0.217` | `0.241` | Leve polarização nos extremos |
| **`unseen_Blip_Low_Frequency`** | **`0.386`** | `0.253` | `0.180` | `0.182` | Foco automático em transiente curto (`0.5 s`) |
| **`unseen_Fast_Scattering`** | `0.186` | `0.242` | `0.272` | **`0.300`** | Rampa monotônica para sequência longa (`4.0 s`) |

### Ablação de Saturação (`Extremely_Loud`, `top 10%` anomalias em O1/O2)
- MSE bruto: `30.0%` → Erro normalizado por morfologia (`nMSE + Grad`): **`18.8%`** (**`-37.5%` de redução relativa**).
- Com o score `hybrid_semantic_physics`, **`Extremely_Loud` desapareceu completamente do top 15 anômalo** — dando lugar a um episódio real de ressonância `Violin_Mode` em `2025.3 Hz` (`1d01isGjqx`, `m0MwMniWVG`, `vInCy9H0JH`, `fFKJduOnVy`) e `None_of_the_Above` (`JXKE5PknTW`).

## Reprodução Local (WSL2 / RTX 4070 Super)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# 1. Testes unitários, OOD e E2E sintético (19/19 passing)
.venv/bin/pytest -v tests/

# 2. Pipeline completo 4-View + Benchmark O3b (9+ métodos)
.venv/bin/python -m src.train --config configs/multiview_convnext_full_hdf5.yaml --epochs 20
.venv/bin/python -m src.train --config configs/multiview_resnet50_full_hdf5.yaml --epochs 20
.venv/bin/python -m src.train --config configs/multiview_vae_full_hdf5.yaml --epochs 25
.venv/bin/python -m src.anomaly \
  --vae-config configs/multiview_vae_full_hdf5.yaml \
  --baseline-configs configs/multiview_convnext_full_hdf5.yaml configs/multiview_resnet50_full_hdf5.yaml \
  --o3-probe --o3-samples 360
.venv/bin/python -m src.research_report \
  --results artifacts/anomaly/anomaly_results.json \
  --reports-dir reports \
  --baseline-history artifacts/snapshots/multiview_convnext_full_hdf5/history.json \
  --vae-history artifacts/snapshots/multiview_vae_full_hdf5/history.json

# 3. Renderização offline 2x2 quad-view (1080x1920 @ 60fps via NVENC)
.venv/bin/python -m src.render \
  --snapshots artifacts/snapshots/multiview_convnext_full_hdf5 \
  --output artifacts/videos/gravity_spy_telemetry_4view.mp4 \
  --fps 60 --seconds-per-epoch 0.6 \
  --anomaly-embeddings artifacts/anomaly/anomaly_embeddings.npz
```

## Google Colab (L4 / A100) & Google Drive

Abra [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) no Colab com runtime GPU. O notebook monta `MyDrive/gravity-spy-anomaly/` e invoca exatamente os mesmos módulos de `src/` sem duplicar lógica.

## Rigor Científico e Security by Design

- **Anti-leakage temporal:** *union-find* por `gravityspy_id` e janela `< 2.0 s` no mesmo interferômetro (`ifo`).
- **Augmentations fisicamente plausíveis:** deslocamento temporal curto (±5%), ganho, ruído gaussiano e mascaramento estreito tempo-frequência (sem rotações ou *flips*).
- **Desacoplamento estrito:** `src/train.py` verificado via AST com zero importações de `matplotlib`, `cv2`, `render` ou `ffmpeg`.
- **Segurança:** `yaml.safe_load`, `torch.load(..., weights_only=True)`, `np.load(..., allow_pickle=False)`, `resolve_safe_path()`, allowlist HTTPS (`zenodo.org`, `panoptes-uploads.zooniverse.org`), validação MD5 e `subprocess.Popen` sem `shell=True`.
