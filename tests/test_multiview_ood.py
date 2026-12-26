"""Unit tests for 4-view Gated Attention fusion and SOTA OOD detectors."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import load_config
from src.models import FocalLoss, MultiViewGatedGlitchNet
from src.ood_methods import (
    ClassConditionalMahalanobis,
    DeepKNNScorer,
    ViMScorer,
    compute_cross_timescale_jsd,
    compute_ensemble_jsd,
    compute_ood_metrics_with_ci,
    compute_react_energy,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("backbone", ["convnext_tiny", "resnet50"])
def test_multiview_gated_net_shapes_attention_and_react(backbone: str) -> None:
    x = torch.rand(2, 4, 160, 192)
    y = torch.tensor([1, 4], dtype=torch.long)
    model = MultiViewGatedGlitchNet(
        backbone=backbone,
        num_classes=6,
        num_views=4,
        pretrained=False,
        attn_dim=64,
    )
    out = model(x)
    assert out.logits.shape == (2, 6)
    assert out.view_logits.shape == (2, 4, 6)
    assert out.attn_weights.shape == (2, 4)
    assert out.fused_features.shape == (2, model.feature_dim)
    assert torch.allclose(out.attn_weights.sum(dim=-1), torch.ones(2), atol=1e-5)

    react_logits = model.forward_with_react(x, clip_val=1.5)
    assert react_logits.shape == (2, 6)
    assert torch.isfinite(react_logits).all()

    criterion = FocalLoss(gamma=1.0, label_smoothing=0.05)
    loss = criterion(out.logits, y) + 0.25 * criterion(out.view_logits[:, 0], y)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.head.weight.grad is not None
    assert torch.isfinite(model.head.weight.grad).all()


def test_jsd_disagreement_metrics() -> None:
    # Identical view logits -> zero JSD.
    same = np.tile(np.array([[[4.0, -2.0, -2.0, -2.0]]]), (3, 4, 1))
    assert np.allclose(compute_cross_timescale_jsd(same), 0.0, atol=1e-6)

    # Strongly disagreeing views -> large JSD.
    dis = np.array(
        [
            [
                [5.0, -5.0, -5.0, -5.0],
                [-5.0, 5.0, -5.0, -5.0],
                [-5.0, -5.0, 5.0, -5.0],
                [-5.0, -5.0, -5.0, 5.0],
            ]
        ]
    )
    assert float(compute_cross_timescale_jsd(dis)[0]) > 0.8

    p1 = np.array([[0.9, 0.1, 0.0]])
    p2 = np.array([[0.0, 0.1, 0.9]])
    assert float(compute_ensemble_jsd([p1, p1])[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(compute_ensemble_jsd([p1, p2])[0]) > 0.4


def test_vim_cmahal_knn_react_separate_synthetic_ood() -> None:
    rng = np.random.default_rng(0)
    d, k = 32, 3
    # Realistic trained head aligned with the 3 in-distribution class directions.
    w = np.zeros((k, d), dtype=np.float64)
    for c in range(k):
        w[c, c] = 2.0
    b = np.zeros(k)

    # Three compact in-distribution Gaussian clusters.
    tr_f, tr_y = [], []
    for c in range(k):
        center = np.zeros(d)
        center[c] = 4.0
        tr_f.append(center + rng.normal(0.0, 0.35, size=(60, d)))
        tr_y.append(np.full(60, c, dtype=np.int64))
    train_feats = np.concatenate(tr_f, axis=0)
    train_labels = np.concatenate(tr_y, axis=0)
    train_logits = train_feats @ w.T + b

    # Test ID + orthogonal OOD.
    id_feats = train_feats[:30] + rng.normal(0.0, 0.1, size=(30, d))
    ood_feats = rng.normal(0.0, 0.4, size=(30, d))
    ood_feats[:, 10] += 5.0
    test_feats = np.concatenate([id_feats, ood_feats], axis=0)
    test_logits = test_feats @ w.T + b
    y_ood = np.concatenate([np.zeros(30, dtype=np.int64), np.ones(30, dtype=np.int64)])

    vim = ViMScorer(subspace_dim=4).fit(train_feats, train_logits)
    cm = ClassConditionalMahalanobis().fit(train_feats, train_labels, num_classes=k)
    knn = DeepKNNScorer(n_neighbors=5).fit(train_feats)

    s_vim = vim.score(test_feats, test_logits)
    s_cm = cm.score(test_feats)
    s_knn = knn.score(test_feats)
    s_react = compute_react_energy(test_feats, w, b, clip_val=float(np.percentile(train_feats, 90)))

    for scores in (s_vim, s_cm, s_knn):
        m = compute_ood_metrics_with_ci(y_ood, scores, n_boot=100, seed=0)
        assert m["auroc"] > 0.95
        assert m["fpr_at_95_tpr"] < 0.2
    assert np.isfinite(s_react).all()


def test_multiview_configs_load_cleanly() -> None:
    for name in (
        "multiview_convnext_full_hdf5.yaml",
        "multiview_resnet50_full_hdf5.yaml",
        "multiview_vae_full_hdf5.yaml",
    ):
        cfg = load_config(PROJECT_ROOT / "configs" / name)
        assert cfg["data"]["views"] == ["url1", "url2", "url3", "url4"]
        assert cfg["data"]["in_channels"] == 4
        assert cfg["data"]["source"] == "hdf5"
