# gravity-spy-anomaly

Pipeline completo de pesquisa científica e engenharia de ML para o projeto **Gravity Spy (LIGO / Zooniverse)**, desenvolvido em **WSL2/Ubuntu + RTX 4070 Super (12 GB)** com suporte imediato a escala em **Google Colab (L4/A100)** + persistência no **Google Drive**.

1. **Classificação supervisionada robusta** de *glitches* em espectrogramas *Omega-scan* (22 classes) com `ConvNeXt-Tiny` / `EfficientNet-B0`, `Focal Loss`, `bfloat16` AMP e calibração por *Temperature Scaling*.
2. **Descoberta não supervisionada de anomalias / OOD** via **β-VAE + distância de Mahalanobis regularizada (Ledoit-Wolf) + UMAP + HDBSCAN** com gatilho estatístico cético (`reports/DISCOVERY_ALERT.md`).
3. **Renderização offline desacoplada** (1080×1920 @ 60 fps, layout vertical de 3 faixas de telemetria científica) via FFmpeg `h264_nvenc` (com fallback automático para `libx264`).

## Arquitetura do Pipeline

```mermaid
flowchart LR
    A["Zenodo 1486046<br/>Metadata CSV + PNG/HDF5"] --> B["src/data.py<br/>Anti-Leakage Split (±2s/IFO)"]
    B --> C["src/train.py (AMP bfloat16)<br/>ConvNeXt-Tiny + Beta-VAE"]
    C --> D["Checkpoints (.pt)<br/>weights_only=True"]
    C --> E["Snapshots (.npz + history.json)<br/>allow_pickle=False"]
    D --> F["src/anomaly.py<br/>Mahalanobis + UMAP + HDBSCAN"]
    F --> G["src/research_report.py<br/>RESEARCH_REPORT + DISCOVERY_ALERT"]
    E --> H["src/render.py (Offline)<br/>1080x1920 @ 60fps h264_nvenc"]
    F -.-> H
```

## Estrutura de Pastas

```text
gravity-spy-anomaly/
├── configs/
│   ├── baseline.yaml            # ConvNeXt-Tiny + Focal Loss
│   └── anomaly_vae.yaml         # Beta-VAE + UMAP/HDBSCAN + gatilho OOD
├── src/
│   ├── config.py                # Carregamento YAML seguro + overrides de ambiente
│   ├── data.py                  # Ingestão paralela Zenodo 1486046 / HDF5 / sintético
│   ├── models.py                # Classificador, Focal Loss, Temperature Scaling, BetaVAE
│   ├── train.py                 # Loop AMP (bfloat16), checkpoints e snapshots leves
│   ├── anomaly.py               # Embeddings, Mahalanobis, UMAP, HDBSCAN, score OOD
│   ├── research_report.py       # Gerador automático de relatório científico Markdown
│   └── render.py                # Renderizador offline 1080x1920 (FFmpeg NVENC + Procrustes)
├── notebooks/
│   └── colab_runner.ipynb       # Execução em 1 clique no Colab (L4/A100) + Google Drive
├── reports/
│   ├── RESEARCH_REPORT.md       # Relatório científico gerado na execução real
│   └── DISCOVERY_ALERT.md       # Alerta estatístico cético gerado na execução real
├── artifacts/                   # Local (ignorado no git): dados, checkpoints, snapshots, vídeos
├── tests/                       # Testes unitários, segurança, anti-leakage e E2E sintético
├── .env.example
├── pyproject.toml
└── requirements.txt
```

## Resultados Experimentais (Execução Local — Dados Reais)

**Dataset:** Gravity Spy v1.1 (`Zenodo 1486046`), subconjunto estratificado `subset_urls` (`867` espectrogramas `800×600` baixados em `100%`, **22 classes** — 21 classes com 40 amostras e `Paired_Doves` com 27).
- **Crop box medido nos PNGs reais:** `[0.1275, 0.1033, 0.84, 0.8967]` (interior exato `x=[102..672], y=[62..538]`, zero pixels brancos de borda/barra de cores).
- **Anti-leakage temporal verificado:** `846` grupos atômicos (`21` eventos agrupados automaticamente por proximidade `< 2.0 s` no mesmo IFO); menor distância entre splits = **`2.017 s`** (`train=607, val=130, test=130`).

### Classificação Supervisionada (`ConvNeXt-Tiny`, `bfloat16`)

| Métrica (Teste, n=130) | Não Calibrado | Calibrado (`T = 1.6725`) |
| :--- | :---: | :---: |
| **PR-AUC Macro** | `0.9445` | `0.9426` |
| **F1 Macro** | `0.9038` | `0.9038` |
| **Acurácia** | `0.9077` | `0.9077` |
| **ECE (Erro de Calibração)** | `0.0601` | **`0.0436`** (`-27.4%`) |

Análise de erro em `val+test`: principal par de confusão `Paired_Doves -> Extremely_Loud` (`4` casos, classe mais rara); taxa de erro em alta entropia = **`0.692`**.

### Modelagem Latente & Anomalias (`β-VAE` + `UMAP` + `HDBSCAN`)

- **Melhor erro de reconstrução (val):** `0.00666` (época 24/25)
- **Divergência KL final:** `0.5177` (raw: `16.57`)
- **Unidades latentes ativas:** **`32 / 32`** (sem colapso posterior)
- **Clustering (`hdbscan`):** `6` clusters, `3` pontos de ruído, `silhouette_score = 0.4893`
- **Avaliação cética de `DISCOVERY_ALERT.md`:** os 2 clusters candidatos (`mean_diff = 8.710`, IC 95% `[5.85, 13.03]`) são dominados por morfologias **já conhecidas de alto SNR e longa duração** (`Extremely_Loud`, `Light_Modulation`, `Low_Frequency_Burst`; `snr` mediana `79.59` vs `12.33`, `p = 1.18e-5`; `duration` mediana `4.04 s` vs `0.56 s`, `p = 2.08e-3`). Não constituem nova classe física confirmada — embora dois eventos `None_of_the_Above` (`baA6zUOvVe`, `7QpSpTfAS4`) sejam candidatos razoáveis para checagem manual no *Gravity Spy Talk*.

### Renderização Offline (`src/render.py`)

Validada via `ffprobe`: `artifacts/videos/gravity_spy_telemetry.mp4` → **`h264` (`h264_nvenc`), `1080×1920`, `60/1 fps`, `660` frames, `11.0 s`, `4.9 MB`**.

## Log de Experimentos e Ajustes de Pesquisa

| Experimento | Sintoma Observado | Ajuste Aplicado | Resultado |
| :--- | :--- | :--- | :--- |
| Baseline v1 (`lr=3e-4`, sem warmup, `[0,1]` bruto, `γ=2.0`) | Colapso em predição uniforme (`val_loss=2.7976`, `F1=0.0040`) | Padronização fixa sem *leakage* `(x - 0.25) / 0.25`, *linear warmup* (2 épocas), `lr=1e-4`, `focal_gamma=1.0` | **Val `F1=0.8654`**, **Teste `F1=0.9038` / `PR-AUC=0.9445`** |
| β-VAE v1 (`beta_kl=4.0`, `free_bits=0.05`) | KL preso no piso (`0.0503`), `18/32` unidades ativas (`val_recon=0.01190`) | Reescalamento de `beta_kl` para compatibilizar com MSE média (`4.0 → 0.005`, `free_bits=0.01`, warmup 8 épocas) | **`32/32` unidades ativas**, `KL=0.5177`, **`val_recon=0.00666` (`-44%`)** |
| Crop Panoptes v1 (`[0.125, 0.11, 0.80, 0.88]`) | Cortava ~4% à direita da janela temporal e incluía borda esquerda | Medição direta das bordas dos PNGs `800×600` (`x=[102..672], y=[62..538]`) | `[0.1275, 0.1033, 0.84, 0.8967]`, `white_frac=0.0000` |

## Reprodução Local (WSL2 / RTX 4070 Super)

Mantenha código e dados sempre no filesystem nativo do Linux (`/home/...`), nunca em `/mnt/c/`.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128

# 1. Testes unitários e E2E sintético
.venv/bin/pytest -v tests/

# 2. Pipeline completo em dados reais
.venv/bin/python -m src.data --config configs/baseline.yaml
.venv/bin/python -m src.train --config configs/baseline.yaml --epochs 20
.venv/bin/python -m src.train --config configs/anomaly_vae.yaml --epochs 25
.venv/bin/python -m src.anomaly --vae-config configs/anomaly_vae.yaml --baseline-config configs/baseline.yaml
.venv/bin/python -m src.research_report \
  --results artifacts/anomaly/anomaly_results.json \
  --reports-dir reports \
  --baseline-history artifacts/snapshots/convnext_tiny_baseline/history.json \
  --vae-history artifacts/snapshots/beta_vae_anomaly/history.json

# 3. Renderização offline (1080x1920 @ 60fps via NVENC)
.venv/bin/python -m src.render \
  --snapshots artifacts/snapshots/convnext_tiny_baseline \
  --output artifacts/videos/gravity_spy_telemetry.mp4 \
  --fps 60 --seconds-per-epoch 0.55 \
  --anomaly-embeddings artifacts/anomaly/anomaly_embeddings.npz
```

## Escala no Google Colab (L4 / A100) + Google Drive

Abra [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) no Colab com runtime GPU. O notebook monta o Google Drive, define `DATA_DIR`, `ARTIFACT_DIR` e `REPORTS_DIR` em `MyDrive/gravity-spy-anomaly/` e executa os mesmos módulos de `src/` com `source=hdf5` (`3.05 GB`, conjunto completo `trainingsetv1d1.h5`) sem duplicar código.

## Rigor Científico e Security by Design

- **Anti-leakage temporal:** *union-find* por `gravityspy_id` e janela mínima de `2.0 s` no mesmo interferômetro (`ifo`); `verify_no_leakage()` aborta o pipeline em qualquer violação.
- **Augmentations fisicamente plausíveis:** apenas deslocamento temporal curto (±5%), variação de ganho, ruído gaussiano e mascaramento estreito tempo-frequência. Rotações e *flips* são proibidos para preservar semântica tempo-frequência e causalidade.
- **Desacoplamento estrito:** `src/train.py` é verificado via AST para garantir zero importações de `matplotlib`, `cv2`, `render` ou `ffmpeg`.
- **Segurança:** `yaml.safe_load`, `torch.load(..., weights_only=True)`, `np.load(..., allow_pickle=False)`, `resolve_safe_path()` contra *path traversal*, allowlist HTTPS (`zenodo.org`, `panoptes-uploads.zooniverse.org`), verificação MD5 e `subprocess.Popen` sem `shell=True`.
- **Ceticismo científico:** execuções sintéticas recebem marcação explícita `[SYNTHETIC_VALIDATION_ONLY]` e nunca reivindicam descobertas reais no LIGO.
