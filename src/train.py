"""Decoupled training loop (AMP bfloat16, checkpoints, lightweight snapshots).

IMPORTANT: This module must NEVER import matplotlib, OpenCV, FFmpeg, or
``src.render``. Visualization is strictly offline via exported snapshots.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from src.config import load_config, resolve_safe_path, seed_everything
from src.data import DataBundle, prepare_dataloaders
from src.models import (
    BetaVAE,
    FocalLoss,
    GlitchClassifier,
    TemperatureScaler,
    compute_classification_metrics,
    vae_loss,
)


def _select_device_and_amp(amp_pref: str) -> tuple[torch.device, torch.dtype | None, bool]:
    """Select compute device and optimal mixed-precision dtype."""
    if not torch.cuda.is_available():
        return torch.device("cpu"), None, False

    device = torch.device("cuda")
    pref = amp_pref.lower().strip()
    if pref == "bfloat16" and torch.cuda.is_bf16_supported():
        return device, torch.bfloat16, False
    if pref in {"float16", "fp16", "bfloat16"}:
        return device, torch.float16, True
    return device, None, False


def _save_snapshot(
    snapshot_dir: Path,
    epoch: int,
    payload: dict[str, np.ndarray],
) -> Path:
    """Save a lightweight compressed snapshot with strictly numeric arrays."""
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    out_path = resolve_safe_path(
        snapshot_dir / f"epoch_{epoch:03d}.npz",
        base_dir=snapshot_dir,
    )
    np.savez_compressed(out_path, **payload)
    return out_path


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def _eval_supervised(
    model: GlitchClassifier,
    loader: torch.utils.data.DataLoader[tuple[torch.Tensor, int, int]],
    criterion: nn.Module,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    num_classes: int,
    max_snapshot: int = 256,
) -> dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_count = 0
    logits_all: list[np.ndarray] = []
    feats_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    row_ids_all: list[np.ndarray] = []
    best_ent_val = -1.0
    best_anom_image: np.ndarray | None = None
    best_anom_global_idx = 0
    seen_offset = 0

    with torch.no_grad():
        for x, y, row_ids in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                feats = model.forward_features(x)
                logits = model.head(feats)
                loss = criterion(logits, y)

            bsz = int(y.size(0))
            total_loss += float(loss.detach().float().item()) * bsz
            total_count += bsz
            logits_b = logits.detach().float().cpu().numpy()
            logits_all.append(logits_b)
            feats_all.append(feats.detach().float().cpu().numpy())
            targets_all.append(y.detach().cpu().numpy())
            row_ids_all.append(row_ids.numpy())

            probs_b = torch.softmax(torch.from_numpy(logits_b), dim=-1).numpy()
            ent_b = -(probs_b * np.log(np.clip(probs_b, 1e-8, 1.0))).sum(axis=1)
            norm_ent_b = ent_b / max(1e-6, math.log(max(2, num_classes)))
            local_top = int(np.argmax(norm_ent_b))
            if float(norm_ent_b[local_top]) > best_ent_val:
                best_ent_val = float(norm_ent_b[local_top])
                best_anom_image = x[local_top].detach().float().cpu().numpy()
                best_anom_global_idx = seen_offset + local_top
            seen_offset += bsz

    logits_np = np.concatenate(logits_all, axis=0)
    feats_np = np.concatenate(feats_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)
    row_ids_np = np.concatenate(row_ids_all, axis=0)

    probs_np = torch.softmax(torch.from_numpy(logits_np), dim=-1).numpy()
    metrics = compute_classification_metrics(probs_np, targets_np, num_classes=num_classes)
    metrics["loss"] = total_loss / max(1, total_count)

    # Pick most uncertain sample for telemetry preview.
    entropy = -(probs_np * np.log(np.clip(probs_np, 1e-8, 1.0))).sum(axis=1)
    norm_entropy = entropy / max(1e-6, math.log(max(2, num_classes)))
    outlier_count = int((norm_entropy > 0.65).sum())
    metrics["outlier_count"] = outlier_count

    snap_n = min(len(logits_np), max_snapshot)
    top_idx_clamped = best_anom_global_idx if best_anom_global_idx < snap_n else int(np.argmax(norm_entropy[:snap_n]))
    metrics["snapshot"] = {
        "embeddings": feats_np[:snap_n].astype(np.float16),
        "probs": probs_np[:snap_n].astype(np.float32),
        "targets": targets_np[:snap_n].astype(np.int32),
        "row_ids": row_ids_np[:snap_n].astype(np.int32),
        "anomaly_scores": norm_entropy[:snap_n].astype(np.float32),
        "top_anomaly_idx": np.asarray([top_idx_clamped], dtype=np.int32),
        "sample_image": (
            best_anom_image.astype(np.float32)
            if best_anom_image is not None
            else np.zeros((1, 160, 192), dtype=np.float32)
        ),
    }
    metrics["logits"] = logits_np
    metrics["targets"] = targets_np
    metrics["probs"] = probs_np
    return metrics


def train_supervised(
    cfg: dict[str, Any],
    bundle: DataBundle | None = None,
    epochs_override: int | None = None,
    source_override: str | None = None,
    pretrained_override: bool | None = None,
) -> dict[str, Any]:
    """Train the supervised GlitchClassifier with Focal Loss and calibration."""
    seed = int(cfg["experiment"].get("seed", 42))
    seed_everything(seed)
    run_name = str(cfg["experiment"]["name"])
    artifact_dir = resolve_safe_path(cfg["paths"]["artifact_dir"])
    ckpt_dir = artifact_dir / "checkpoints" / run_name
    snap_dir = artifact_dir / "snapshots" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    data_bundle = bundle or prepare_dataloaders(cfg, source_override=source_override)
    num_classes = len(data_bundle.class_names)
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    in_channels = len(cfg["data"].get("views", ["url2"]))

    device, amp_dtype, use_scaler = _select_device_and_amp(
        str(train_cfg.get("amp_dtype", "bfloat16"))
    )
    pretrained = (
        bool(model_cfg.get("pretrained", True))
        if pretrained_override is None
        else bool(pretrained_override)
    )

    model = GlitchClassifier(
        backbone=str(model_cfg.get("backbone", "convnext_tiny")),
        num_classes=num_classes,
        in_channels=in_channels,
        pretrained=pretrained,
        dropout=float(model_cfg.get("dropout", 0.2)),
    ).to(device)

    alpha = data_bundle.class_weights.to(device) if bool(model_cfg.get("use_class_weights", True)) else None
    criterion = FocalLoss(gamma=float(model_cfg.get("focal_gamma", 2.0)), alpha=alpha)

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 25))
    lr = float(train_cfg.get("lr", 3e-4))
    weight_decay = float(train_cfg.get("weight_decay", 1e-2))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 7))
    snap_interval = max(1, int(train_cfg.get("snapshot_interval", 1)))
    snap_max = int(train_cfg.get("snapshot_max_samples", 256))

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_epochs = min(2, max(0, epochs - 1))
    if warmup_epochs > 0:
        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
        scheduler: torch.optim.lr_scheduler.LRScheduler = SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_score = -1.0
    best_epoch = 0
    bad_epochs = 0
    history_records: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        seen = 0
        for x, y, _ in data_bundle.train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                logits = model(x)
                loss = criterion(logits, y)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bsz = int(y.size(0))
            running_loss += float(loss.detach().float().item()) * bsz
            seen += bsz

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        train_loss = running_loss / max(1, seen)

        val_metrics = _eval_supervised(
            model, data_bundle.val_loader, criterion, device, amp_dtype, num_classes, snap_max
        )
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "pr_auc": val_metrics["pr_auc_macro"],
            "f1_macro": val_metrics["f1_macro"],
            "accuracy": val_metrics["accuracy"],
            "ece": val_metrics["ece"],
            "kl_loss": 0.0,
            "lr": current_lr,
            "outlier_count": val_metrics["outlier_count"],
        }
        history_records.append(record)

        if epoch % snap_interval == 0 or epoch == epochs:
            _save_snapshot(snap_dir, epoch, val_metrics["snapshot"])

        print(
            f"[SUP] epoch {epoch:02d}/{epochs:02d} | train_loss={train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | pr_auc={val_metrics['pr_auc_macro']:.4f} | "
            f"f1={val_metrics['f1_macro']:.4f} | ece={val_metrics['ece']:.4f} | lr={current_lr:.2e}"
        )

        # Save last checkpoint (tensors + primitives only for weights_only=True).
        ckpt_meta = {
            "epoch": epoch,
            "backbone": model.backbone_name,
            "in_channels": in_channels,
            "num_classes": num_classes,
            "dropout": float(model_cfg.get("dropout", 0.2)),
            "class_names": list(data_bundle.class_names),
            "source": data_bundle.source,
            "val_pr_auc": float(val_metrics["pr_auc_macro"]),
        }
        torch.save({"model_state": model.state_dict(), "meta": ckpt_meta}, ckpt_dir / "last.pt")

        if val_metrics["pr_auc_macro"] > best_score:
            best_score = float(val_metrics["pr_auc_macro"])
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(), "meta": ckpt_meta}, ckpt_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[SUP] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

    # Load best checkpoint and calibrate via temperature scaling on validation set.
    best_payload = torch.load(ckpt_dir / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(best_payload["model_state"])

    val_final = _eval_supervised(
        model, data_bundle.val_loader, criterion, device, amp_dtype, num_classes, snap_max
    )
    temp_scaler = TemperatureScaler().to(device)
    learned_temp = temp_scaler.fit(
        torch.from_numpy(val_final["logits"]),
        torch.from_numpy(val_final["targets"]),
    )

    test_raw = _eval_supervised(
        model, data_bundle.test_loader, criterion, device, amp_dtype, num_classes, snap_max
    )
    test_probs_cal = temp_scaler.predict_proba(torch.from_numpy(test_raw["logits"])).cpu().numpy()
    test_cal_metrics = compute_classification_metrics(
        test_probs_cal, test_raw["targets"], num_classes=num_classes
    )

    best_payload["meta"]["temperature"] = learned_temp
    torch.save(best_payload, ckpt_dir / "best.pt")

    summary = {
        "run_name": run_name,
        "task": "supervised",
        "source": data_bundle.source,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "best_epoch": best_epoch,
        "class_names": data_bundle.class_names,
        "leakage_report": data_bundle.leakage_report,
        "temperature": learned_temp,
        "test_metrics_uncalibrated": {
            k: v for k, v in test_raw.items() if k not in {"snapshot", "logits", "targets", "probs"}
        },
        "test_metrics_calibrated": test_cal_metrics,
        "history": history_records,
    }
    _save_json(snap_dir / "history.json", summary)
    return summary


def _eval_vae(
    model: BetaVAE,
    loader: torch.utils.data.DataLoader[tuple[torch.Tensor, int, int]],
    device: torch.device,
    amp_dtype: torch.dtype | None,
    beta: float,
    free_bits: float,
    max_snapshot: int = 256,
) -> dict[str, Any]:
    model.eval()
    sum_total = 0.0
    sum_recon = 0.0
    sum_kl = 0.0
    sum_kl_raw = 0.0
    total_count = 0

    mu_all: list[np.ndarray] = []
    recon_errs_all: list[np.ndarray] = []
    targets_all: list[np.ndarray] = []
    row_ids_all: list[np.ndarray] = []
    best_recon_val = -1.0
    best_preview_img: np.ndarray | None = None
    best_preview_recon: np.ndarray | None = None
    best_recon_global_idx = 0
    seen_offset = 0

    with torch.no_grad():
        for x, y, row_ids in loader:
            x = x.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                out = model(x)
            losses = vae_loss(out.recon, x, out.mu, out.logvar, beta=beta, free_bits=free_bits)

            bsz = int(x.size(0))
            sum_total += float(losses["total"].item()) * bsz
            sum_recon += float(losses["recon"].item()) * bsz
            sum_kl += float(losses["kl"].item()) * bsz
            sum_kl_raw += float(losses["kl_raw"].item()) * bsz
            total_count += bsz

            per_sample_b = losses["per_sample_recon"].detach().cpu().numpy()
            mu_all.append(out.mu.detach().float().cpu().numpy())
            recon_errs_all.append(per_sample_b)
            targets_all.append(y.numpy())
            row_ids_all.append(row_ids.numpy())

            local_top = int(np.argmax(per_sample_b))
            if float(per_sample_b[local_top]) > best_recon_val:
                best_recon_val = float(per_sample_b[local_top])
                best_preview_img = x[local_top].detach().float().cpu().numpy()
                best_preview_recon = out.recon[local_top].detach().float().cpu().numpy()
                best_recon_global_idx = seen_offset + local_top
            seen_offset += bsz

    mu_np = np.concatenate(mu_all, axis=0)
    recon_np = np.concatenate(recon_errs_all, axis=0)
    targets_np = np.concatenate(targets_all, axis=0)
    row_ids_np = np.concatenate(row_ids_all, axis=0)

    active_units = int((mu_np.var(axis=0) > 0.01).sum())
    med = float(np.median(recon_np))
    mad = float(np.median(np.abs(recon_np - med))) + 1e-6
    robust_z = (recon_np - med) / (1.4826 * mad)
    outlier_count = int((robust_z > 3.0).sum())

    snap_n = min(len(mu_np), max_snapshot)
    top_idx_clamped = (
        best_recon_global_idx if best_recon_global_idx < snap_n else int(np.argmax(recon_np[:snap_n]))
    )
    return {
        "loss": sum_total / max(1, total_count),
        "recon_loss": sum_recon / max(1, total_count),
        "kl_loss": sum_kl / max(1, total_count),
        "kl_raw": sum_kl_raw / max(1, total_count),
        "active_units": active_units,
        "outlier_count": outlier_count,
        "snapshot": {
            "embeddings": mu_np[:snap_n].astype(np.float16),
            "targets": targets_np[:snap_n].astype(np.int32),
            "row_ids": row_ids_np[:snap_n].astype(np.int32),
            "anomaly_scores": robust_z[:snap_n].astype(np.float32),
            "recon_errors": recon_np[:snap_n].astype(np.float32),
            "top_anomaly_idx": np.asarray([top_idx_clamped], dtype=np.int32),
            "sample_image": (
                best_preview_img.astype(np.float32)
                if best_preview_img is not None
                else np.zeros((1, 160, 192), dtype=np.float32)
            ),
            "sample_recon": (
                best_preview_recon.astype(np.float32)
                if best_preview_recon is not None
                else np.zeros((1, 160, 192), dtype=np.float32)
            ),
        },
    }


def train_vae(
    cfg: dict[str, Any],
    bundle: DataBundle | None = None,
    epochs_override: int | None = None,
    source_override: str | None = None,
) -> dict[str, Any]:
    """Train the convolutional Beta-VAE with KL warmup and free-bits floor."""
    seed = int(cfg["experiment"].get("seed", 42))
    seed_everything(seed)
    run_name = str(cfg["experiment"]["name"])
    artifact_dir = resolve_safe_path(cfg["paths"]["artifact_dir"])
    ckpt_dir = artifact_dir / "checkpoints" / run_name
    snap_dir = artifact_dir / "snapshots" / run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    data_bundle = bundle or prepare_dataloaders(cfg, source_override=source_override)
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    in_channels = len(cfg["data"].get("views", ["url2"]))
    image_size_list = cfg["data"].get("image_size", [160, 192])
    input_size = (int(image_size_list[0]), int(image_size_list[1]))

    device, amp_dtype, use_scaler = _select_device_and_amp(
        str(train_cfg.get("amp_dtype", "bfloat16"))
    )

    model = BetaVAE(
        in_channels=in_channels,
        latent_dim=int(model_cfg.get("latent_dim", 32)),
        base_channels=int(model_cfg.get("base_channels", 32)),
        input_size=input_size,
    ).to(device)

    epochs = int(epochs_override if epochs_override is not None else train_cfg.get("epochs", 40))
    lr = float(train_cfg.get("lr", 1e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1e-4))
    grad_clip = float(train_cfg.get("grad_clip_norm", 1.0))
    patience = int(train_cfg.get("early_stopping_patience", 8))
    beta_target = float(model_cfg.get("beta_kl", 4.0))
    beta_warmup = max(1, int(model_cfg.get("beta_warmup_epochs", 10)))
    free_bits = float(model_cfg.get("free_bits", 0.05))
    snap_interval = max(1, int(train_cfg.get("snapshot_interval", 1)))
    snap_max = int(train_cfg.get("snapshot_max_samples", 256))

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    warmup_epochs = min(2, max(0, epochs - 1))
    if warmup_epochs > 0:
        warmup = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
        cosine = CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs))
        scheduler: torch.optim.lr_scheduler.LRScheduler = SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
        )
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_recon = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history_records: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        beta = beta_target * min(1.0, float(epoch) / float(beta_warmup))
        model.train()
        running_loss = 0.0
        running_recon = 0.0
        running_kl = 0.0
        seen = 0

        for x, _, _ in data_bundle.train_loader:
            x = x.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                out = model(x)
            losses = vae_loss(out.recon, x, out.mu, out.logvar, beta=beta, free_bits=free_bits)
            loss = losses["total"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            bsz = int(x.size(0))
            running_loss += float(loss.detach().item()) * bsz
            running_recon += float(losses["recon"].detach().item()) * bsz
            running_kl += float(losses["kl"].detach().item()) * bsz
            seen += bsz

        current_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        train_loss = running_loss / max(1, seen)
        val_metrics = _eval_vae(
            model, data_bundle.val_loader, device, amp_dtype, beta, free_bits, snap_max
        )

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "recon_loss": val_metrics["recon_loss"],
            "kl_loss": val_metrics["kl_loss"],
            "kl_raw": val_metrics["kl_raw"],
            "active_units": val_metrics["active_units"],
            "beta": beta,
            "pr_auc": 0.0,
            "lr": current_lr,
            "outlier_count": val_metrics["outlier_count"],
        }
        history_records.append(record)

        if epoch % snap_interval == 0 or epoch == epochs:
            _save_snapshot(snap_dir, epoch, val_metrics["snapshot"])

        print(
            f"[VAE] epoch {epoch:02d}/{epochs:02d} | beta={beta:.2f} | "
            f"val_recon={val_metrics['recon_loss']:.5f} | kl={val_metrics['kl_loss']:.4f} | "
            f"active={val_metrics['active_units']}/{model.latent_dim} | "
            f"outliers={val_metrics['outlier_count']} | lr={current_lr:.2e}"
        )

        ckpt_meta = {
            "epoch": epoch,
            "in_channels": in_channels,
            "latent_dim": model.latent_dim,
            "base_channels": model.base_channels,
            "input_size": list(input_size),
            "source": data_bundle.source,
            "class_names": list(data_bundle.class_names),
            "val_recon": float(val_metrics["recon_loss"]),
        }
        torch.save({"model_state": model.state_dict(), "meta": ckpt_meta}, ckpt_dir / "last.pt")

        if val_metrics["recon_loss"] < best_recon:
            best_recon = float(val_metrics["recon_loss"])
            best_epoch = epoch
            bad_epochs = 0
            torch.save({"model_state": model.state_dict(), "meta": ckpt_meta}, ckpt_dir / "best.pt")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"[VAE] Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

    summary = {
        "run_name": run_name,
        "task": "vae",
        "source": data_bundle.source,
        "device": str(device),
        "amp_dtype": str(amp_dtype) if amp_dtype is not None else "float32",
        "best_epoch": best_epoch,
        "best_val_recon": best_recon,
        "class_names": data_bundle.class_names,
        "leakage_report": data_bundle.leakage_report,
        "history": history_records,
    }
    _save_json(snap_dir / "history.json", summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Gravity Spy supervised or VAE model.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs count.")
    parser.add_argument(
        "--source",
        choices=["subset_urls", "hdf5", "synthetic"],
        default=None,
        help="Override data.source.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable pretrained backbone weights (useful for offline smoke tests).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    task = str(cfg["experiment"].get("task", "supervised")).lower()
    if task == "supervised":
        train_supervised(
            cfg,
            epochs_override=args.epochs,
            source_override=args.source,
            pretrained_override=False if args.no_pretrained else None,
        )
    elif task == "vae":
        train_vae(
            cfg,
            epochs_override=args.epochs,
            source_override=args.source,
        )
    else:
        raise ValueError(f"Unsupported experiment.task '{task}'.")


if __name__ == "__main__":
    main()
