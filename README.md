# gravity-spy-anomaly

Pipeline completo de pesquisa científica e engenharia de ML para o projeto **Gravity Spy (LIGO / Zooniverse)**, executado localmente em **WSL2/Ubuntu + RTX 4070 Super (12 GB)** sobre o **dataset completo `trainingsetv1d1.h5` (7.966 espectrogramas, 22 classes, 67× de desbalanceamento)** com validação cega inter-campanha em **LIGO Hanford O3b (`Zenodo 5649212`)**, pronto para escala no **Google Colab (L4/A100)** + **Google Drive**.

1. **Classificação supervisionada robusta** de *glitches* em espectrogramas *Omega-scan* (`ConvNeXt-Tiny` / `EfficientNet-B0`, `Focal Loss`, `bfloat16` AMP, calibração por *Temperature Scaling*).
2. **Descoberta não supervisionada de anomalias / OOD** via **β-VAE + erro normalizado por morfologia (`nMSE + erro de gradiente`) + distância de Mahalanobis regularizada (Ledoit-Wolf) + UMAP + HDBSCAN** com ablação contra viés de brilho e teste cego em classes inéditas de O3 (`Fast_Scattering`, `Blip_Low_Frequency`).
3. **Renderização offline desacoplada** (`1080×1920 @ 60 fps`, layout vertical de 3 faixas de telemetria científica + alinhamento Procrustes) via FFmpeg `h264_nvenc` (com fallback automático para `libx264`).

## Arquitetura do Pipeline

```mermaid
flowchart LR
    A["Zenodo 1486046<br/>trainingsetv1d1.h5 (7.966)"] --> B["src/data.py<br/>Anti-Leakage Split (±2s/IFO)"]
    B --> C["src/train.py (AMP bfloat16)<br/>ConvNeXt-Tiny + Beta-VAE"]
    C --> D["Checkpoints (.pt)<br/>weights_only=True"]
    C --> E["Snapshots (.npz + history.json)<br/>allow_pickle=False"]
    O["Zenodo 5649212<br/>H1_O3b.csv (360 probe)"] --> F["src/anomaly.py<br/>nMSE+Grad + Mahalanobis + UMAP/HDBSCAN"]
    D --> F
    F --> G["src/research_report.py<br/>RESEARCH_REPORT + DISCOVERY_ALERT"]
    E --> H["src/render.py (Offline)<br/>1080x1920 @ 60fps h264_nvenc"]
    F -.-> H
```

## Resultados Experimentais em Escala Total (RTX 4070 Super, `bfloat16`)

**Dataset de Treino/Avaliação:** Gravity Spy v1.1 HDF5 completo (`Zenodo 1486046`, **`3.05 GB`**, MD5 verificado), **`7.966` espectrogramas** em **22 classes** (desbalanceamento real de `67×`: `Blip=1821` até `Paired_Doves=27`).
- **Layout real HDF5 verificado:** CHW `(1, 140, 170)`, luminância `[0.083, 0.869]`, alinhada aos PNGs Panoptes `[0.118, 0.784]` (correlação direta `0.67–0.84`, sem *flip*).
- **Cache em RAM (`uint8`):** `~3.040 img/s` (preload completo em `~2,6 s`).
- **Anti-leakage temporal verificado:** `min_cross_split_gap_sec = 2.017 s` (`train=5.570, val=1.211, test=1.185`).

### 1. Classificação Supervisionada (`ConvNeXt-Tiny`, 18 épocas)

| Escala | Teste `PR-AUC Macro` | Teste `F1 Macro` | Teste `Acurácia` | `ECE` (Calibrado) | Taxa de erro (alta entropia) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Subconjunto `subset_urls` (n=867) | `0.9445` | `0.9038` | `0.9077` | `0.0436` (`T=1.6725`) | `69.2%` |
| **HDF5 Completo (n=7.966)** | **`0.9667`** | **`0.9529`** | **`0.9696`** | **`0.0197`** (`T=1.0529`) | **`75.0%`** (vs `3.0%` global) |

Principais confusões residuais em `val+test` (`73 / 2.396` erros): `Low_Frequency_Lines -> Low_Frequency_Burst (6)`, `Extremely_Loud -> Koi_Fish (4)`, `Paired_Doves -> Extremely_Loud (4)`.

### 2. β-VAE & Ablação de Viés de Saturação (`Extremely_Loud`)

- **Melhor erro de reconstrução (val, época 23):** **`0.00443`** (`-33%` vs subconjunto), `KL = 0.3650`, **`32/32` unidades latentes ativas** em todas as 25 épocas.
- **Clustering (`val+test`, n=2.396):** `47` clusters HDBSCAN, `silhouette_score = 0.5613`, separação média `14.878` (IC 95% `[13.04, 16.76]`).
- **Ablação (`top 10%` anomalias):** o erro **normalizado por morfologia (`nMSE + erro de gradiente`)** reduziu a fração de `Extremely_Loud` de `28.7%` (MSE bruto) para **`19.6%`** (**`-31.9%` de redução relativa** em falsos positivos de brilho).

### 3. Teste Cego Inter-Campanha: LIGO H1 O3b (`Zenodo 5649212`, n=360)

O modelo treinado **apenas em O1/O2 (22 classes)** foi avaliado de forma cega em `360` eventos reais de **LIGO Hanford O3b**, combinando classes conhecidas (`122`), **duas classes inéditas de O3 (`Fast_Scattering`: 90; `Blip_Low_Frequency`: 90)** e eventos ambíguos de baixa confiança (`58`):

| Score OOD (cego) | AUROC (Inéditas O3 vs O1/O2) | PR-AUC |
| :--- | :---: | :---: |
| **`classifier_entropy`** (ConvNeXt calibrado) | **`0.7026`** | **`0.7493`** |
| **`mahalanobis`** (latente β-VAE) | **`0.5844`** | **`0.6276`** |
| `raw_mse` | `0.4689` | `0.5633` |
| `composite_ood` | `0.4216` | `0.5753` |
| `morphology_error` (isolado) | `0.3489` | `0.4929` |

**Leitura científica cética e conclusiva:**
1. **`Fast_Scattering`** (nova classe de O3 ausente em O1/O2) exibiu **distância de Mahalanobis quase dobrada** no espaço latente do β-VAE (**`7.18`** vs `3.89` nas classes conhecidas, `+84.6%`) e **entropia `4.1×` maior** (`0.250` vs `0.061`).
2. **Eventos `low_conf_ambiguous`** em O3b também tiveram **entropia `3.2×` maior** (`0.198` vs `0.061`) e Mahalanobis elevado (`4.53` vs `3.89`).
3. **Limitação honesta do `nMSE` isolado:** quadros quase vazios (`No_Glitch` / bordas de `Extremely_Loud`) acionam o piso de variância `1e-4` em `nMSE` (`recon ≈ 10.34`), explicando por que **entropia calibrada + Mahalanobis latente** superam fortemente o erro de reconstrução por pixel na busca real por novas classes entre campanhas de observação.

## Log de Experimentos e Ajustes de Pesquisa

| Experimento | Sintoma Observado | Ajuste Aplicado | Resultado |
| :--- | :--- | :--- | :--- |
| Baseline v1 (`subset_urls`, `lr=3e-4`, sem warmup) | Colapso em predição uniforme (`F1=0.0040`) | Padronização `(x - 0.25) / 0.25`, warmup 2 épocas, `lr=1e-4`, `focal_gamma=1.0` | Teste `F1=0.9038` / `PR-AUC=0.9445` |
| β-VAE v1 (`beta_kl=4.0`) | KL preso no piso (`0.0503`), `18/32` ativas | `beta_kl: 4.0 → 0.005`, `free_bits: 0.05 → 0.01`, warmup 8 épocas | `32/32` ativas, `val_recon=0.00666` |
| Crop Panoptes (`800×600`) | Cortava ~4% à direita | Medição direta das bordas (`x=[102..672], y=[62..538]`) | `[0.1275, 0.1033, 0.84, 0.8967]`, `white_frac=0.0000` |
| **Escala Full HDF5 (7.966)** | Erro CHW em `(1, 140, 170)` e viés `Extremely_Loud` | Leitor CHW + cache RAM + alinhamento de luminância HDF5↔PNG + `nMSE + Grad` | **Teste `96.96%` acc, `F1=0.9529`, `ECE=0.0197`**, `-31.9%` viés `Extremely_Loud` |

## Reprodução Local (WSL2 / RTX 4070 Super)

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# 1. Testes unitários e E2E sintético (14/14 passing)
.venv/bin/pytest -v tests/

# 2. Pipeline completo (7.966 HDF5 + teste cego O3b)
.venv/bin/python -m src.train --config configs/baseline_full_hdf5.yaml --epochs 18
.venv/bin/python -m src.train --config configs/anomaly_vae_full_hdf5.yaml --epochs 25
.venv/bin/python -m src.anomaly --vae-config configs/anomaly_vae_full_hdf5.yaml --baseline-config configs/baseline_full_hdf5.yaml --o3-probe --o3-samples 360
.venv/bin/python -m src.research_report \
  --results artifacts/anomaly/anomaly_results.json \
  --reports-dir reports \
  --baseline-history artifacts/snapshots/convnext_tiny_full_hdf5/history.json \
  --vae-history artifacts/snapshots/beta_vae_full_hdf5/history.json

# 3. Renderização offline (1080x1920 @ 60fps via NVENC)
.venv/bin/python -m src.render \
  --snapshots artifacts/snapshots/convnext_tiny_full_hdf5 \
  --output artifacts/videos/gravity_spy_telemetry_full.mp4 \
  --fps 60 --seconds-per-epoch 0.65 \
  --anomaly-embeddings artifacts/anomaly/anomaly_embeddings.npz
```

## Google Colab (L4 / A100) & Google Drive

Abra [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) no Colab com runtime GPU. O notebook monta `MyDrive/gravity-spy-anomaly/`, exporta `DATA_DIR`, `ARTIFACT_DIR` e `REPORTS_DIR` e executa os mesmos scripts de `src/` sem duplicar lógica.

## Rigor Científico e Security by Design

- **Anti-leakage temporal:** *union-find* por `gravityspy_id` e janela `< 2.0 s` no mesmo interferômetro (`ifo`).
- **Augmentations fisicamente plausíveis:** apenas deslocamento temporal curto (±5%), ganho, ruído gaussiano e mascaramento estreito tempo-frequência (sem rotações ou *flips*).
- **Desacoplamento estrito:** `src/train.py` é verificado via AST para garantir zero importações de `matplotlib`, `cv2`, `render` ou `ffmpeg`.
- **Segurança:** `yaml.safe_load`, `torch.load(..., weights_only=True)`, `np.load(..., allow_pickle=False)`, `resolve_safe_path()`, allowlist HTTPS (`zenodo.org`, `panoptes-uploads.zooniverse.org`), validação MD5 e `subprocess.Popen` sem `shell=True`.
