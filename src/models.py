"""Supervised glitch classifiers, calibration metrics, and Beta-VAE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score


class FocalLoss(nn.Module):
    """Numerically stable multi-class Focal Loss with optional class weights."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: torch.Tensor | None = None,
        reduction: str = "mean",
        label_smoothing: float = 0.0,
    ) -> None:
        super().__init__()
        if gamma < 0.0:
            raise ValueError(f"gamma must be >= 0, got {gamma}.")
        if reduction not in {"mean", "sum", "none"}:
            raise ValueError(f"Unsupported reduction '{reduction}'.")
        if not (0.0 <= label_smoothing < 1.0):
            raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}.")
        self.gamma = float(gamma)
        self.reduction = reduction
        self.label_smoothing = float(label_smoothing)
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha: torch.Tensor | None = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()

        targets_long = targets.long().view(-1, 1)
        log_pt = log_probs.gather(1, targets_long).squeeze(1)
        pt = probs.gather(1, targets_long).squeeze(1)

        loss = -((1.0 - pt).clamp(min=0.0) ** self.gamma) * log_pt
        if self.label_smoothing > 0.0:
            smooth_loss = -log_probs.mean(dim=-1)
            loss = (1.0 - self.label_smoothing) * loss + self.label_smoothing * smooth_loss
        if self.alpha is not None:
            at = self.alpha.to(logits.device).gather(0, targets.long())
            loss = loss * at

        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss


class GlitchClassifier(nn.Module):
    """Supervised spectrogram classifier backed by ConvNeXt-Tiny or EfficientNet-B0."""

    SUPPORTED_BACKBONES: frozenset[str] = frozenset({"convnext_tiny", "efficientnet_b0"})

    def __init__(
        self,
        backbone: str,
        num_classes: int,
        in_channels: int = 1,
        pretrained: bool = True,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if backbone not in self.SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. Choose from {sorted(self.SUPPORTED_BACKBONES)}."
            )
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")

        self.backbone_name = backbone
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=0,
        )
        feat_dim = int(self.encoder.num_features)
        self.dropout = nn.Dropout(p=float(dropout))
        self.head = nn.Linear(feat_dim, num_classes)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        # Fixed zero-leakage centering for pretrained vision backbones on [0, 1] spectrograms.
        x_norm = (x - 0.25) / 0.25
        return self.encoder(x_norm)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        return self.head(self.dropout(feats))


@dataclass
class MultiViewOutput:
    """Structured forward output of :class:`MultiViewGatedGlitchNet`."""

    logits: torch.Tensor
    fused_features: torch.Tensor
    attn_weights: torch.Tensor
    view_logits: torch.Tensor


class MultiViewGatedGlitchNet(nn.Module):
    """4-view multi-timescale glitch classifier with Gated Attention Fusion.

    Shared 1-channel backbone encodes each Omega-scan duration window
    (``0.5s, 1.0s, 2.0s, 4.0s``) independently, then learns dynamic per-event
    gated attention weights (Ilse et al. 2018 / Wu et al. CQG 2025) to fuse the
    representations. An auxiliary per-view classification head enables both
    stronger multi-scale gradients and novel cross-timescale JSD OOD detection.
    """

    SUPPORTED_BACKBONES: frozenset[str] = frozenset(
        {"convnext_tiny", "resnet50", "efficientnet_b0"}
    )

    def __init__(
        self,
        backbone: str,
        num_classes: int,
        num_views: int = 4,
        pretrained: bool = True,
        dropout: float = 0.2,
        attn_dim: int = 128,
    ) -> None:
        super().__init__()
        if backbone not in self.SUPPORTED_BACKBONES:
            raise ValueError(
                f"Unsupported backbone '{backbone}'. "
                f"Choose from {sorted(self.SUPPORTED_BACKBONES)}."
            )
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}.")
        if num_views < 1:
            raise ValueError(f"num_views must be >= 1, got {num_views}.")

        self.backbone_name = backbone
        self.num_views = int(num_views)
        self.num_classes = int(num_classes)
        self.encoder = timm.create_model(
            backbone,
            pretrained=pretrained,
            in_chans=1,
            num_classes=0,
        )
        feat_dim = int(self.encoder.num_features)
        self.feature_dim = feat_dim

        # Gated attention branch: tanh(V h) * sigmoid(U h) -> scalar gate per view.
        self.attn_v = nn.Sequential(nn.Linear(feat_dim, attn_dim), nn.Tanh())
        self.attn_u = nn.Sequential(nn.Linear(feat_dim, attn_dim), nn.Sigmoid())
        self.attn_w = nn.Linear(attn_dim, 1)

        self.dropout = nn.Dropout(p=float(dropout))
        self.head = nn.Linear(feat_dim, num_classes)
        self.view_head = nn.Linear(feat_dim, num_classes)

    def _encode_views(self, x: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, V, H, W)`` into ``(B, V, D)`` using shared backbone."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B, V, H, W), got shape {tuple(x.shape)}.")
        bsz, n_views, height, width = x.shape
        x_norm = (x - 0.25) / 0.25
        flat = x_norm.reshape(bsz * n_views, 1, height, width)
        feats = self.encoder(flat)
        return feats.reshape(bsz, n_views, -1)

    def forward(self, x: torch.Tensor) -> MultiViewOutput:
        h_views = self._encode_views(x)
        gates = self.attn_w(self.attn_v(h_views) * self.attn_u(h_views)).squeeze(-1)
        attn_weights = F.softmax(gates, dim=-1)
        fused = torch.sum(attn_weights.unsqueeze(-1) * h_views, dim=1)

        logits = self.head(self.dropout(fused))
        view_logits = self.view_head(self.dropout(h_views))
        return MultiViewOutput(
            logits=logits,
            fused_features=fused,
            attn_weights=attn_weights,
            view_logits=view_logits,
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x).fused_features

    def forward_with_react(self, x: torch.Tensor, clip_val: float) -> torch.Tensor:
        """Return fused logits after ReAct activation clipping (Sun et al. 2021)."""
        fused = self.forward_features(x)
        clipped = torch.clamp(fused, max=float(clip_val))
        return self.head(clipped)


class TemperatureScaler(nn.Module):
    """Post-hoc temperature scaling calibrator fit on validation logits."""

    def __init__(self, init_temp: float = 1.0) -> None:
        super().__init__()
        if init_temp <= 0.0:
            raise ValueError("init_temp must be > 0.")
        self.log_temperature = nn.Parameter(torch.log(torch.tensor(float(init_temp))))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(min=0.05, max=20.0)

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.temperature

    def fit(self, logits: torch.Tensor, targets: torch.Tensor, max_iter: int = 50) -> float:
        """Minimize NLL on validation logits using L-BFGS."""
        device = next(self.parameters()).device
        logits_d = logits.detach().float().to(device)
        targets_d = targets.detach().long().to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.log_temperature], lr=0.1, max_iter=max_iter)

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(logits_d), targets_d)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.detach().cpu().item())

    @torch.no_grad()
    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        device = next(self.parameters()).device
        return F.softmax(self.forward(logits.to(device).float()), dim=-1)


def compute_ece(probs: np.ndarray, targets: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error (ECE) with equal-width confidence bins."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    if probs_arr.ndim != 2 or targets_arr.ndim != 1:
        raise ValueError("probs must be 2D and targets must be 1D.")
    if len(probs_arr) == 0:
        return 0.0

    confidences = probs_arr.max(axis=1)
    predictions = probs_arr.argmax(axis=1)
    accuracies = (predictions == targets_arr).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(targets_arr))
    for i in range(n_bins):
        low, high = edges[i], edges[i + 1]
        if i == 0:
            mask = (confidences >= low) & (confidences <= high)
        else:
            mask = (confidences > low) & (confidences <= high)
        count = int(mask.sum())
        if count > 0:
            ece += (count / n) * abs(float(accuracies[mask].mean()) - float(confidences[mask].mean()))
    return float(ece)


def compute_classification_metrics(
    probs: np.ndarray,
    targets: np.ndarray,
    num_classes: int,
) -> dict[str, Any]:
    """Compute PR-AUC macro, F1 macro, normalized confusion matrix, and ECE."""
    probs_arr = np.asarray(probs, dtype=np.float64)
    targets_arr = np.asarray(targets, dtype=np.int64)
    preds = probs_arr.argmax(axis=1)

    labels_all = list(range(num_classes))
    f1_macro = float(f1_score(targets_arr, preds, labels=labels_all, average="macro", zero_division=0))

    ap_values: list[float] = []
    for cls_idx in labels_all:
        y_true_bin = (targets_arr == cls_idx).astype(np.int64)
        if y_true_bin.sum() == 0:
            continue
        ap_values.append(float(average_precision_score(y_true_bin, probs_arr[:, cls_idx])))
    pr_auc_macro = float(np.mean(ap_values)) if ap_values else 0.0

    cm_raw = confusion_matrix(targets_arr, preds, labels=labels_all).astype(np.float64)
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm_raw, row_sums, out=np.zeros_like(cm_raw), where=row_sums > 0)

    return {
        "pr_auc_macro": pr_auc_macro,
        "f1_macro": f1_macro,
        "accuracy": float((preds == targets_arr).mean()) if len(targets_arr) else 0.0,
        "ece": compute_ece(probs_arr, targets_arr),
        "confusion_matrix_normalized": cm_norm.tolist(),
    }


@dataclass
class VAEOutput:
    """Structured forward output of :class:`BetaVAE`."""

    recon: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor
    z: torch.Tensor


class BetaVAE(nn.Module):
    """Convolutional Beta-VAE for Omega-scan spectrograms (H, W multiples of 16)."""

    def __init__(
        self,
        in_channels: int = 1,
        latent_dim: int = 32,
        base_channels: int = 32,
        input_size: tuple[int, int] = (160, 192),
    ) -> None:
        super().__init__()
        h, w = int(input_size[0]), int(input_size[1])
        if h % 16 != 0 or w % 16 != 0:
            raise ValueError(f"input_size must be divisible by 16, got {input_size}.")
        self.in_channels = int(in_channels)
        self.latent_dim = int(latent_dim)
        self.base_channels = int(base_channels)
        self.input_size = (h, w)

        c = self.base_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(self.in_channels, c, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.Conv2d(c, c * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(c * 2, c * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c * 4),
            nn.SiLU(inplace=True),
            nn.Conv2d(c * 4, c * 8, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(c * 8),
            nn.SiLU(inplace=True),
        )

        self._feat_h = h // 16
        self._feat_w = w // 16
        self._feat_c = c * 8
        flat_dim = self._feat_c * self._feat_h * self._feat_w

        self.fc_mu = nn.Linear(flat_dim, self.latent_dim)
        self.fc_logvar = nn.Linear(flat_dim, self.latent_dim)
        self.fc_decode = nn.Linear(self.latent_dim, flat_dim)

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(c * 8, c * 4, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c * 4),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c * 4, c * 2, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c * 2),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c * 2, c, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(c),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(c, self.in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.encoder(x).flatten(1)
        mu = self.fc_mu(feat)
        logvar = self.fc_logvar(feat).clamp(min=-10.0, max=10.0)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        feat = self.fc_decode(z).view(-1, self._feat_c, self._feat_h, self._feat_w)
        return self.decoder(feat)

    def forward(self, x: torch.Tensor) -> VAEOutput:
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return VAEOutput(recon=recon, mu=mu, logvar=logvar, z=z)


def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1.0,
    free_bits: float = 0.05,
) -> dict[str, torch.Tensor]:
    """Compute Beta-VAE loss with free-bits floor to prevent posterior collapse."""
    recon_f = recon.float()
    target_f = target.float()
    mu_f = mu.float()
    logvar_f = logvar.float()

    per_sample_recon = F.mse_loss(recon_f, target_f, reduction="none").mean(dim=(1, 2, 3))
    recon_mean = per_sample_recon.mean()

    kl_per_dim = -0.5 * (1.0 + logvar_f - mu_f.pow(2) - logvar_f.exp())
    kl_raw_per_dim = kl_per_dim.mean(dim=0)
    kl_raw = kl_raw_per_dim.sum()
    if free_bits > 0.0:
        kl_penalized = torch.clamp(kl_raw_per_dim, min=float(free_bits)).sum()
    else:
        kl_penalized = kl_raw

    # Normalized by latent dim so beta stays comparable across architectures.
    latent_dim = float(max(1, mu_f.shape[1]))
    kl_term = kl_penalized / latent_dim
    total = recon_mean + float(beta) * kl_term

    active_units = (mu_f.var(dim=0, unbiased=False) > 0.01).sum().to(torch.float32)

    return {
        "total": total,
        "recon": recon_mean,
        "kl": kl_term,
        "kl_raw": kl_raw,
        "per_sample_recon": per_sample_recon,
        "active_units": active_units,
    }


def compute_morphology_recon_error(
    recon: torch.Tensor,
    target: torch.Tensor,
    nmse_weight: float = 0.6,
    grad_weight: float = 0.4,
) -> dict[str, torch.Tensor]:
    """Compute energy-normalized and gradient-based morphology reconstruction error.

    Standard pixel MSE is dominated by overall glitch brightness / SNR (e.g.
    ``Extremely_Loud``). Normalizing MSE by per-sample variance and adding a
    relative spatial-gradient error isolates genuine morphological novelty.
    """
    recon_f = recon.float()
    target_f = target.float()

    raw_mse = F.mse_loss(recon_f, target_f, reduction="none").mean(dim=(1, 2, 3))
    target_var = target_f.var(dim=(1, 2, 3), unbiased=False).clamp(min=1e-4)
    nmse = raw_mse / target_var

    dx_r = recon_f[:, :, :, 1:] - recon_f[:, :, :, :-1]
    dx_t = target_f[:, :, :, 1:] - target_f[:, :, :, :-1]
    dy_r = recon_f[:, :, 1:, :] - recon_f[:, :, :-1, :]
    dy_t = target_f[:, :, 1:, :] - target_f[:, :, :-1, :]

    grad_diff = (dx_r - dx_t).abs().mean(dim=(1, 2, 3)) + (dy_r - dy_t).abs().mean(dim=(1, 2, 3))
    grad_norm = (dx_t.abs().mean(dim=(1, 2, 3)) + dy_t.abs().mean(dim=(1, 2, 3))).clamp(min=1e-3)
    grad_err = grad_diff / grad_norm

    w_sum = max(1e-8, float(nmse_weight) + float(grad_weight))
    morphology_error = (float(nmse_weight) * nmse + float(grad_weight) * grad_err) / w_sum

    return {
        "raw_mse": raw_mse,
        "nmse": nmse,
        "grad_err": grad_err,
        "morphology_error": morphology_error,
    }
