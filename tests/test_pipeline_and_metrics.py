"""Extended unit tests: physics augmentations, leakage chains, metrics, E2E synthetic, Colab."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.anomaly import run_anomaly_pipeline
from src.config import load_config
from src.data import (
    PhysicsSafeAugment,
    build_leakage_free_splits,
    generate_synthetic_manifest,
    verify_no_leakage,
)
from src.models import (
    FocalLoss,
    compute_classification_metrics,
    compute_ece,
    compute_morphology_recon_error,
    vae_loss,
)
from src.research_report import generate_reports
from src.train import train_supervised, train_vae

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_physics_safe_augment_preserves_frequency_orientation() -> None:
    torch.manual_seed(0)
    img = torch.zeros(1, 160, 192)
    # Place high-energy band strictly in the upper half (high frequency).
    img[:, 115:145, 50:140] = 0.9

    aug = PhysicsSafeAugment(
        time_shift_max_frac=0.05,
        gain_jitter=0.10,
        noise_std=0.01,
        freq_mask_width=4,
        time_mask_width=6,
    )
    for _ in range(10):
        out = aug(img)
        assert out.shape == img.shape
        assert float(out.min()) >= 0.0 and float(out.max()) <= 1.0
        # Energy must remain concentrated in upper half (no vertical flip / 90 deg rotation).
        upper_energy = float(out[:, 80:, :].mean())
        lower_energy = float(out[:, :80, :].mean())
        assert upper_energy > lower_energy * 3.0


def test_transitive_temporal_chain_stays_in_single_split() -> None:
    rows = []
    # Chain of 4 triggers in H1 spaced 1.2s apart (< 2.0s) must stay grouped together.
    for i in range(4):
        rows.append(
            {
                "gravityspy_id": f"CHAIN{i:05d}",
                "label": "Blip",
                "ifo": "H1",
                "event_time": 1134000000.0 + i * 1.2,
            }
        )
    # Add well-separated triggers across classes and IFOs.
    for i in range(30):
        rows.append(
            {
                "gravityspy_id": f"NORM{i:06d}",
                "label": "Blip" if i % 2 == 0 else "Whistle",
                "ifo": "L1" if i % 3 == 0 else "H1",
                "event_time": 1134000500.0 + i * 15.0,
            }
        )
    df = pd.DataFrame(rows)
    split_df = build_leakage_free_splits(df, val_ratio=0.2, test_ratio=0.2, min_time_gap_sec=2.0, seed=11)
    report = verify_no_leakage(split_df, min_time_gap_sec=2.0)
    assert report["passed"] is True
    chain_splits = split_df[split_df["gravityspy_id"].str.startswith("CHAIN")]["split"].unique()
    assert len(chain_splits) == 1


def test_focal_loss_ece_and_free_bits_metrics() -> None:
    logits = torch.tensor([[3.0, -1.0, -1.0], [-1.0, 2.5, -1.0], [-1.0, -1.0, 2.0]])
    targets = torch.tensor([0, 1, 2], dtype=torch.long)

    l_mean = FocalLoss(gamma=2.0, reduction="mean")(logits, targets)
    l_sum = FocalLoss(gamma=2.0, reduction="sum")(logits, targets)
    l_none = FocalLoss(gamma=2.0, reduction="none")(logits, targets)
    assert l_none.shape == (3,)
    assert torch.isclose(l_mean, l_none.mean(), atol=1e-6)
    assert torch.isclose(l_sum, l_none.sum(), atol=1e-6)

    # Perfect low-entropy calibration vs overconfident wrong predictions.
    probs_good = np.array([[0.99, 0.005, 0.005], [0.005, 0.99, 0.005], [0.005, 0.005, 0.99]])
    probs_bad = np.array([[0.05, 0.90, 0.05], [0.90, 0.05, 0.05], [0.05, 0.90, 0.05]])
    assert compute_ece(probs_good, np.array([0, 1, 2])) < 0.05
    assert compute_ece(probs_bad, np.array([0, 1, 2])) > 0.7

    m = compute_classification_metrics(probs_good, np.array([0, 1, 2]), num_classes=3)
    assert m["pr_auc_macro"] == pytest.approx(1.0)
    assert m["f1_macro"] == pytest.approx(1.0)

    # Free-bits floor keeps KL term non-zero even for standard normal posterior.
    x = torch.zeros(2, 1, 16, 16)
    mu = torch.zeros(2, 8)
    logvar = torch.zeros(2, 8)
    losses_fb = vae_loss(x, x, mu, logvar, beta=1.0, free_bits=0.05)
    losses_nofb = vae_loss(x, x, mu, logvar, beta=1.0, free_bits=0.0)
    assert float(losses_nofb["kl"].item()) == pytest.approx(0.0, abs=1e-6)
    assert float(losses_fb["kl"].item()) == pytest.approx(0.05, abs=1e-6)


def test_end_to_end_synthetic_pipeline_and_security(tmp_path: Path) -> None:
    base_cfg = load_config(PROJECT_ROOT / "configs" / "baseline.yaml")
    vae_cfg = load_config(PROJECT_ROOT / "configs" / "anomaly_vae.yaml")

    for cfg in (base_cfg, vae_cfg):
        cfg["paths"]["data_dir"] = str(tmp_path / "data")
        cfg["paths"]["artifact_dir"] = str(tmp_path / "artifacts")
        cfg["paths"]["reports_dir"] = str(tmp_path / "reports")
        cfg["data"]["num_workers"] = 0
        cfg["data"]["batch_size"] = 16
        cfg["data"]["max_samples_per_class"] = 12
        cfg["model"]["base_channels"] = 16

    base_summary = train_supervised(
        base_cfg,
        epochs_override=1,
        source_override="synthetic",
        pretrained_override=False,
    )
    vae_summary = train_vae(
        vae_cfg,
        epochs_override=1,
        source_override="synthetic",
    )
    assert base_summary["best_epoch"] == 1
    assert vae_summary["best_epoch"] == 1

    # Verify checkpoints load safely with weights_only=True.
    base_ckpt = tmp_path / "artifacts" / "checkpoints" / base_cfg["experiment"]["name"] / "best.pt"
    vae_ckpt = tmp_path / "artifacts" / "checkpoints" / vae_cfg["experiment"]["name"] / "best.pt"
    assert torch.load(base_ckpt, map_location="cpu", weights_only=True)["meta"]["source"] == "synthetic"
    assert torch.load(vae_ckpt, map_location="cpu", weights_only=True)["meta"]["source"] == "synthetic"

    # Verify snapshots load safely with allow_pickle=False.
    snap_path = tmp_path / "artifacts" / "snapshots" / base_cfg["experiment"]["name"] / "epoch_001.npz"
    with np.load(snap_path, allow_pickle=False) as snap:
        assert "sample_image" in snap.files
        assert "top_anomaly_idx" in snap.files

    anom_res = run_anomaly_pipeline(vae_cfg, baseline_cfg=base_cfg, source_override="synthetic")
    assert anom_res["is_synthetic"] is True
    assert anom_res["num_evaluated"] > 0

    written = generate_reports(
        anomaly_results_path=tmp_path / "artifacts" / "anomaly" / "anomaly_results.json",
        reports_dir=tmp_path / "reports",
        baseline_history_path=tmp_path / "artifacts" / "snapshots" / base_cfg["experiment"]["name"] / "history.json",
        vae_history_path=tmp_path / "artifacts" / "snapshots" / vae_cfg["experiment"]["name"] / "history.json",
    )
    report_text = written["research_report"].read_text(encoding="utf-8")
    assert "SINTÉTICOS" in report_text
    if "discovery_alert" in written:
        alert_text = written["discovery_alert"].read_text(encoding="utf-8")
        assert "[SYNTHETIC_VALIDATION_ONLY]" in alert_text


def test_colab_notebook_structure_and_no_logic_duplication() -> None:
    nb_path = PROJECT_ROOT / "notebooks" / "colab_runner.ipynb"
    if not nb_path.is_file():
        pytest.skip("colab_runner.ipynb not yet generated.")
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4
    cells = nb.get("cells", [])
    assert len(cells) >= 6
    joined = "\n".join("".join(c.get("source", [])) for c in cells)
    assert "MyDrive/gravity-spy-anomaly" in joined
    assert "DATA_DIR" in joined and "ARTIFACT_DIR" in joined
    for mod in ("src.data", "src.train", "src.anomaly", "src.research_report", "src.render"):
        assert mod in joined
    assert "class BetaVAE" not in joined
    assert "class GlitchClassifier" not in joined


def test_morphology_recon_error_rejects_brightness_bias() -> None:
    # Sample A: high-amplitude bright glitch (high variance) reconstructed with small 10% gain error.
    t_grid = torch.linspace(-1.0, 1.0, 64).view(1, 1, 1, 64)
    f_grid = torch.linspace(-1.0, 1.0, 64).view(1, 1, 64, 1)
    bright_target = (0.1 + 0.85 * torch.exp(-(t_grid**2) / 0.05 - (f_grid**2) / 0.15)).clamp(0.0, 1.0)
    bright_recon = (bright_target * 0.88).clamp(0.0, 1.0)

    # Sample B: moderate-amplitude glitch where reconstruction completely misses the morphology (shifted track).
    mod_target = (0.1 + 0.30 * torch.exp(-((t_grid + 0.45) ** 2) / 0.02 - (f_grid**2) / 0.08)).clamp(0.0, 1.0)
    mod_recon = (0.1 + 0.30 * torch.exp(-((t_grid - 0.45) ** 2) / 0.02 - (f_grid**2) / 0.08)).clamp(0.0, 1.0)

    errs_bright = compute_morphology_recon_error(bright_recon, bright_target)
    errs_wrong = compute_morphology_recon_error(mod_recon, mod_target)

    # Confirm raw MSE could be fooled by amplitude, while morphology_error ranks wrong morphology HIGHER.
    assert float(errs_wrong["morphology_error"].item()) > float(errs_bright["morphology_error"].item()) * 3.0


def test_full_hdf5_configs_load_cleanly() -> None:
    base_full = load_config(PROJECT_ROOT / "configs" / "baseline_full_hdf5.yaml")
    vae_full = load_config(PROJECT_ROOT / "configs" / "anomaly_vae_full_hdf5.yaml")
    assert base_full["data"]["source"] == "hdf5"
    assert vae_full["data"]["source"] == "hdf5"
    assert base_full["data"]["max_samples_per_class"] is None
    assert base_full["data"]["image_size"] == vae_full["data"]["image_size"]
