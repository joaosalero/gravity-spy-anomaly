"""Foundation tests: config security, anti-leakage, model contracts, decoupling."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from src.config import load_config, resolve_safe_path
from src.data import (
    build_leakage_free_splits,
    generate_synthetic_manifest,
    validate_download_url,
    verify_no_leakage,
)
from src.models import (
    BetaVAE,
    FocalLoss,
    GlitchClassifier,
    TemperatureScaler,
    compute_classification_metrics,
    compute_ece,
    vae_loss,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_load_configs_and_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    base_cfg = load_config(PROJECT_ROOT / "configs" / "baseline.yaml")
    vae_cfg = load_config(PROJECT_ROOT / "configs" / "anomaly_vae.yaml")
    assert base_cfg["experiment"]["task"] == "supervised"
    assert vae_cfg["experiment"]["task"] == "vae"
    assert base_cfg["data"]["image_size"] == vae_cfg["data"]["image_size"]

    custom_data = tmp_path / "drive_data"
    custom_art = tmp_path / "drive_artifacts"
    monkeypatch.setenv("DATA_DIR", str(custom_data))
    monkeypatch.setenv("ARTIFACT_DIR", str(custom_art))
    overridden = load_config(PROJECT_ROOT / "configs" / "baseline.yaml")
    assert overridden["paths"]["data_dir"] == str(custom_data.resolve())
    assert overridden["paths"]["artifact_dir"] == str(custom_art.resolve())


def test_security_guards_path_traversal_and_urls(tmp_path: Path) -> None:
    safe_root = tmp_path / "sandbox"
    safe_root.mkdir()
    ok = resolve_safe_path(safe_root / "nested" / "file.png", base_dir=safe_root)
    assert str(ok).startswith(str(safe_root.resolve()))

    with pytest.raises(ValueError, match="escapes allowed base directory"):
        resolve_safe_path(safe_root / ".." / "escape.png", base_dir=safe_root)

    assert validate_download_url("https://zenodo.org/api/records/1486046/files/test")
    assert validate_download_url("https://panoptes-uploads.zooniverse.org/production/a.png")

    with pytest.raises(ValueError, match="Only HTTPS"):
        validate_download_url("http://zenodo.org/api/records/1486046/files/test")

    with pytest.raises(ValueError, match="not in allowlist"):
        validate_download_url("https://example.com/malicious.bin")


def test_leakage_free_split_and_detectors() -> None:
    df = generate_synthetic_manifest(samples_per_class=12, num_anomalies=0, seed=7)
    # Inject two temporally close triggers (< 2.0s) in same IFO.
    df.loc[1, "ifo"] = df.loc[0, "ifo"]
    df.loc[1, "event_time"] = float(df.loc[0, "event_time"]) + 0.5

    split_df = build_leakage_free_splits(
        df, val_ratio=0.2, test_ratio=0.2, min_time_gap_sec=2.0, seed=7
    )
    report = verify_no_leakage(split_df, min_time_gap_sec=2.0)
    assert report["passed"] is True
    assert split_df.loc[0, "split"] == split_df.loc[1, "split"]

    # Corrupt duplicate gravityspy_id across splits -> must raise ValueError.
    bad_id_df = split_df.copy()
    val_idx = bad_id_df.index[bad_id_df["split"] == "val"][0]
    train_idx = bad_id_df.index[bad_id_df["split"] == "train"][0]
    bad_id_df.loc[val_idx, "gravityspy_id"] = bad_id_df.loc[train_idx, "gravityspy_id"]
    with pytest.raises(ValueError, match="gravityspy_id overlap"):
        verify_no_leakage(bad_id_df, min_time_gap_sec=2.0)

    # Corrupt temporal gap (< 2.0s) across splits in same IFO -> must raise ValueError.
    bad_time_df = split_df.copy()
    bad_time_df.loc[val_idx, "ifo"] = bad_time_df.loc[train_idx, "ifo"]
    bad_time_df.loc[val_idx, "event_time"] = float(bad_time_df.loc[train_idx, "event_time"]) + 0.25
    with pytest.raises(ValueError, match="Temporal leakage detected"):
        verify_no_leakage(bad_time_df, min_time_gap_sec=2.0)


@pytest.mark.parametrize("backbone", ["convnext_tiny", "efficientnet_b0"])
def test_classifier_focal_loss_and_calibration(backbone: str) -> None:
    num_classes = 6
    x = torch.rand(4, 1, 160, 192)
    y = torch.tensor([0, 2, 4, 5], dtype=torch.long)

    model = GlitchClassifier(backbone=backbone, num_classes=num_classes, in_channels=1, pretrained=False)
    logits = model(x)
    assert logits.shape == (4, num_classes)

    criterion = FocalLoss(gamma=2.0, alpha=torch.ones(num_classes))
    loss = criterion(logits, y)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.head.weight.grad is not None
    assert torch.isfinite(model.head.weight.grad).all()

    scaler = TemperatureScaler()
    temp = scaler.fit(logits.detach(), y, max_iter=10)
    assert temp > 0.0
    probs = scaler.predict_proba(logits.detach()).numpy()
    ece = compute_ece(probs, y.numpy())
    assert 0.0 <= ece <= 1.0

    metrics = compute_classification_metrics(probs, y.numpy(), num_classes=num_classes)
    assert np.asarray(metrics["confusion_matrix_normalized"]).shape == (num_classes, num_classes)


def test_beta_vae_shapes_and_finite_gradients() -> None:
    x = torch.rand(4, 1, 160, 192)
    vae = BetaVAE(in_channels=1, latent_dim=32, base_channels=16, input_size=(160, 192))
    out = vae(x)

    assert out.recon.shape == x.shape
    assert out.mu.shape == (4, 32)
    assert out.logvar.shape == (4, 32)
    assert out.z.shape == (4, 32)
    assert float(out.recon.detach().min()) >= 0.0 and float(out.recon.detach().max()) <= 1.0

    losses = vae_loss(out.recon, x, out.mu, out.logvar, beta=2.0, free_bits=0.05)
    assert torch.isfinite(losses["total"])
    assert losses["per_sample_recon"].shape == (4,)

    losses["total"].backward()
    assert vae.fc_mu.weight.grad is not None
    assert torch.isfinite(vae.fc_mu.weight.grad).all()


def test_train_module_strictly_decoupled_from_rendering() -> None:
    train_src = (PROJECT_ROOT / "src" / "train.py").read_text(encoding="utf-8")
    tree = ast.parse(train_src)
    forbidden = {"matplotlib", "cv2", "render", "ffmpeg"}
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.update(node.module.split("."))
    assert imported.isdisjoint(forbidden), f"Forbidden rendering imports in train.py: {imported & forbidden}"
