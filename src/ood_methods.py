"""SOTA post-hoc and physics-informed Out-of-Distribution (OOD) scorers.

All estimators fit strictly on in-distribution O1/O2 training embeddings with
zero peeking at test or O3b probe samples:
  - Cross-Timescale JSD (novel 4-view Omega-scan disagreement metric)
  - Ensemble Epistemic JSD (ConvNeXt-Tiny vs ResNet-50 disagreement)
  - ViM: Virtual-logit Matching (Wang et al., CVPR 2022)
  - Class-Conditional Mahalanobis (Lee et al., NeurIPS 2018 + Ledoit-Wolf)
  - Deep kNN Cosine Distance (Sun et al., ICML 2022)
  - ReAct + Free Energy (Sun et al., NeurIPS 2021; Liu et al., NeurIPS 2020)
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.special import logsumexp
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.neighbors import NearestNeighbors


def _stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.maximum(1e-12, np.sum(exp, axis=axis, keepdims=True))


def _jensen_shannon_divergence(probs_stack: np.ndarray) -> np.ndarray:
    """Compute JSD across axis 1 of ``(N, M, K)`` probability tensor -> ``(N,)``."""
    p = np.clip(np.asarray(probs_stack, dtype=np.float64), 1e-12, 1.0)
    p = p / p.sum(axis=-1, keepdims=True)
    mean_p = p.mean(axis=1)
    h_mean = -(mean_p * np.log(np.clip(mean_p, 1e-12, 1.0))).sum(axis=-1)
    h_each = -(p * np.log(p)).sum(axis=-1).mean(axis=1)
    return np.maximum(0.0, h_mean - h_each)


def compute_cross_timescale_jsd(view_logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Jensen-Shannon divergence across the 4 Omega-scan duration views ``(N, V, K)``."""
    arr = np.asarray(view_logits, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D view_logits (N, V, K), got shape {arr.shape}.")
    temp = max(0.05, float(temperature))
    probs = _stable_softmax(arr / temp, axis=-1)
    return _jensen_shannon_divergence(probs)


def compute_ensemble_jsd(probs_list: list[np.ndarray]) -> np.ndarray:
    """Epistemic JSD across ensemble member probability matrices ``[(N, K), ...]``."""
    if len(probs_list) < 2:
        raise ValueError("Need at least 2 probability matrices for ensemble JSD.")
    stacked = np.stack([np.asarray(p, dtype=np.float64) for p in probs_list], axis=1)
    return _jensen_shannon_divergence(stacked)


def compute_react_energy(
    fused_features: np.ndarray,
    head_weight: np.ndarray,
    head_bias: np.ndarray,
    clip_val: float,
    temperature: float = 1.0,
) -> np.ndarray:
    """ReAct-clipped Free Energy OOD score (higher = more likely OOD)."""
    feats = np.asarray(fused_features, dtype=np.float64)
    w = np.asarray(head_weight, dtype=np.float64)
    b = np.asarray(head_bias, dtype=np.float64)
    clipped = np.minimum(feats, float(clip_val))
    logits = clipped @ w.T + b[None, :]
    temp = max(0.05, float(temperature))
    energy = -temp * logsumexp(logits / temp, axis=-1)
    return energy


class ViMScorer:
    """Virtual-logit Matching (Wang et al., CVPR 2022)."""

    def __init__(self, subspace_dim: int = 64) -> None:
        self.subspace_dim = int(subspace_dim)
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.alpha_: float = 1.0

    def fit(self, train_features: np.ndarray, train_logits: np.ndarray) -> "ViMScorer":
        feats = np.asarray(train_features, dtype=np.float64)
        logits = np.asarray(train_logits, dtype=np.float64)
        self.mean_ = feats.mean(axis=0)
        centered = feats - self.mean_[None, :]
        k = max(1, min(self.subspace_dim, feats.shape[1] - 1, feats.shape[0] - 1))
        pca = PCA(n_components=k, random_state=42).fit(centered)
        self.components_ = pca.components_  # (k, D)

        residual = self._residual_norm(feats)
        mean_max_logit = float(np.max(logits, axis=-1).mean())
        self.alpha_ = mean_max_logit / max(1e-6, float(residual.mean()))
        return self

    def _residual_norm(self, features: np.ndarray) -> np.ndarray:
        assert self.mean_ is not None and self.components_ is not None
        centered = np.asarray(features, dtype=np.float64) - self.mean_[None, :]
        proj = (centered @ self.components_.T) @ self.components_
        resid = centered - proj
        return np.linalg.norm(resid, axis=-1)

    def score(self, features: np.ndarray, logits: np.ndarray) -> np.ndarray:
        """Higher score = more likely OOD."""
        resid = self._residual_norm(features)
        lse = logsumexp(np.asarray(logits, dtype=np.float64), axis=-1)
        return self.alpha_ * resid - lse


class ClassConditionalMahalanobis:
    """Class-conditional Mahalanobis distance with shared Ledoit-Wolf precision."""

    def __init__(self) -> None:
        self.class_means_: list[np.ndarray] = []
        self.precision_: np.ndarray | None = None

    def fit(
        self,
        train_features: np.ndarray,
        train_labels: np.ndarray,
        num_classes: int,
    ) -> "ClassConditionalMahalanobis":
        feats = np.asarray(train_features, dtype=np.float64)
        labels = np.asarray(train_labels, dtype=np.int64)
        self.class_means_ = []
        centered_parts: list[np.ndarray] = []
        for c in range(num_classes):
            mask = labels == c
            if not np.any(mask):
                continue
            mu = feats[mask].mean(axis=0)
            self.class_means_.append(mu)
            centered_parts.append(feats[mask] - mu[None, :])
        if not centered_parts:
            raise ValueError("Cannot fit ClassConditionalMahalanobis on empty labels.")
        centered_all = np.concatenate(centered_parts, axis=0)
        lw = LedoitWolf().fit(centered_all)
        self.precision_ = lw.precision_
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """Return min class-conditional Mahalanobis distance (higher = more OOD)."""
        assert self.precision_ is not None
        feats = np.asarray(features, dtype=np.float64)
        dists = np.empty((len(feats), len(self.class_means_)), dtype=np.float64)
        for idx, mu in enumerate(self.class_means_):
            diff = feats - mu[None, :]
            quad = np.einsum("ij,jk,ik->i", diff, self.precision_, diff)
            dists[:, idx] = np.sqrt(np.maximum(0.0, quad))
        return dists.min(axis=1)


class DeepKNNScorer:
    """Nonparametric cosine kNN distance on L2-normalized features (Sun et al., ICML 2022)."""

    def __init__(self, n_neighbors: int = 10) -> None:
        self.n_neighbors = max(1, int(n_neighbors))
        self.nn_: NearestNeighbors | None = None

    @staticmethod
    def _l2_normalize(arr: np.ndarray) -> np.ndarray:
        x = np.asarray(arr, dtype=np.float64)
        norms = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.maximum(1e-12, norms)

    def fit(self, train_features: np.ndarray) -> "DeepKNNScorer":
        normed = self._l2_normalize(train_features)
        k = min(self.n_neighbors, len(normed))
        self.nn_ = NearestNeighbors(n_neighbors=k, metric="cosine").fit(normed)
        return self

    def score(self, features: np.ndarray) -> np.ndarray:
        """Mean cosine distance to k nearest ID training neighbors (higher = more OOD)."""
        assert self.nn_ is not None
        normed = self._l2_normalize(features)
        dists, _ = self.nn_.kneighbors(normed)
        return dists.mean(axis=1)


def compute_ood_metrics_with_ci(
    y_ood: np.ndarray,
    scores: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute AUROC (+ bootstrap 95% CI), PR-AUC, and FPR@95%TPR."""
    y = np.asarray(y_ood, dtype=np.int64)
    s = np.asarray(scores, dtype=np.float64)
    auroc = float(roc_auc_score(y, s))
    pr_auc = float(average_precision_score(y, s))

    fpr, tpr, _ = roc_curve(y, s)
    idx_95 = int(np.searchsorted(tpr, 0.95, side="left"))
    idx_95 = min(idx_95, len(fpr) - 1)
    fpr95 = float(fpr[idx_95])

    rng = np.random.default_rng(seed)
    boot_aurocs: list[float] = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        boot_aurocs.append(float(roc_auc_score(yb, s[idx])))
    if boot_aurocs:
        lo, hi = np.percentile(boot_aurocs, [2.5, 97.5])
        ci = [float(lo), float(hi)]
    else:
        ci = [auroc, auroc]

    return {
        "auroc": auroc,
        "auroc_ci95": ci,
        "pr_auc": pr_auc,
        "fpr_at_95_tpr": fpr95,
    }
