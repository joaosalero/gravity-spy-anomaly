"""Unsupervised OOD anomaly detection via VAE latents, UMAP, and HDBSCAN."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import mannwhitneyu
from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
from sklearn.covariance import LedoitWolf
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from umap import UMAP

from src.config import load_config, resolve_safe_path, seed_everything
from src.data import prepare_dataloaders
from src.models import BetaVAE, GlitchClassifier, TemperatureScaler

try:
    import hdbscan as _ext_hdbscan

    HAS_EXT_HDBSCAN = True
except ImportError:
    _ext_hdbscan = None
    HAS_EXT_HDBSCAN = False


def _robust_zscore(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scale = 1.4826 * mad if mad > 1e-12 else (float(np.std(arr)) + 1e-8)
    return (arr - med) / scale


def _bootstrap_mean_diff_ci(
    group_a: np.ndarray,
    group_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_diff, ci95_low, ci95_high) using nonparametric bootstrap."""
    if len(group_a) < 2 or len(group_b) < 2:
        diff = float(np.mean(group_a) - np.mean(group_b)) if len(group_a) and len(group_b) else 0.0
        return diff, diff, diff
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sa = rng.choice(group_a, size=len(group_a), replace=True)
        sb = rng.choice(group_b, size=len(group_b), replace=True)
        diffs[i] = float(sa.mean() - sb.mean())
    mean_diff = float(group_a.mean() - group_b.mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return mean_diff, float(lo), float(hi)


def _cluster_embeddings(
    embeddings_2d: np.ndarray,
    min_cluster_size: int,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Cluster 2D manifold embeddings via HDBSCAN with sklearn fallback."""
    n = len(embeddings_2d)
    eff_min_cluster = max(2, min(min_cluster_size, max(2, n // 4)))
    eff_min_samples = max(1, min(min_samples, eff_min_cluster))

    if HAS_EXT_HDBSCAN and _ext_hdbscan is not None:
        clusterer = _ext_hdbscan.HDBSCAN(
            min_cluster_size=eff_min_cluster,
            min_samples=eff_min_samples,
            metric="euclidean",
        )
        labels = clusterer.fit_predict(embeddings_2d)
        raw_outliers = getattr(clusterer, "outlier_scores_", None)
        if raw_outliers is not None:
            outlier_scores = np.nan_to_num(raw_outliers, nan=0.0, posinf=1.0, neginf=0.0)
            return labels.astype(np.int32), outlier_scores.astype(np.float64), "hdbscan"

    clusterer = SklearnHDBSCAN(
        min_cluster_size=eff_min_cluster,
        min_samples=eff_min_samples,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(embeddings_2d)

    # Fallback outlier score: mean kNN distance.
    k = max(2, min(eff_min_samples + 1, n))
    nn = NearestNeighbors(n_neighbors=k).fit(embeddings_2d)
    dists, _ = nn.kneighbors(embeddings_2d)
    knn_score = dists[:, 1:].mean(axis=1)
    return labels.astype(np.int32), knn_score.astype(np.float64), "sklearn_hdbscan"


def run_anomaly_pipeline(
    vae_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any] | None = None,
    source_override: str | None = None,
) -> dict[str, Any]:
    """Extract latents, compute OOD anomaly scores, and evaluate discovery trigger."""
    seed = int(vae_cfg["experiment"].get("seed", 42))
    seed_everything(seed)

    artifact_dir = resolve_safe_path(vae_cfg["paths"]["artifact_dir"])
    vae_run = str(vae_cfg["experiment"]["name"])
    vae_ckpt_path = artifact_dir / "checkpoints" / vae_run / "best.pt"
    if not vae_ckpt_path.is_file():
        raise FileNotFoundError(f"VAE checkpoint not found: {vae_ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_ckpt = torch.load(vae_ckpt_path, map_location=device, weights_only=True)
    vae_meta = vae_ckpt["meta"]

    vae = BetaVAE(
        in_channels=int(vae_meta["in_channels"]),
        latent_dim=int(vae_meta["latent_dim"]),
        base_channels=int(vae_meta["base_channels"]),
        input_size=tuple(int(v) for v in vae_meta["input_size"]),
    ).to(device)
    vae.load_state_dict(vae_ckpt["model_state"])
    vae.eval()

    effective_source = source_override or str(vae_meta.get("source", vae_cfg["data"]["source"]))
    bundle = prepare_dataloaders(vae_cfg, source_override=effective_source)
    manifest_df = bundle.manifest_df.set_index("manifest_idx")

    # Optional supervised classifier for entropy / error analysis.
    clf: GlitchClassifier | None = None
    temp_scaler: TemperatureScaler | None = None
    if baseline_cfg is not None:
        base_run = str(baseline_cfg["experiment"]["name"])
        base_ckpt_path = artifact_dir / "checkpoints" / base_run / "best.pt"
        if base_ckpt_path.is_file():
            base_ckpt = torch.load(base_ckpt_path, map_location=device, weights_only=True)
            base_meta = base_ckpt["meta"]
            clf = GlitchClassifier(
                backbone=str(base_meta["backbone"]),
                num_classes=int(base_meta["num_classes"]),
                in_channels=int(base_meta["in_channels"]),
                pretrained=False,
                dropout=float(base_meta.get("dropout", 0.2)),
            ).to(device)
            clf.load_state_dict(base_ckpt["model_state"])
            clf.eval()
            temp_scaler = TemperatureScaler(init_temp=float(base_meta.get("temperature", 1.0))).to(
                device
            )

    # Fit Ledoit-Wolf covariance on training latents for regularized Mahalanobis.
    train_latents: list[np.ndarray] = []
    with torch.no_grad():
        for x, _, _ in bundle.train_loader:
            mu, _ = vae.encode(x.to(device))
            train_latents.append(mu.float().cpu().numpy())
    train_mu = np.concatenate(train_latents, axis=0)
    lw = LedoitWolf().fit(train_mu)
    mean_vec = lw.location_
    prec_mat = lw.precision_

    # Evaluate on val + test combined for richer anomaly cluster statistics.
    latents_list: list[np.ndarray] = []
    recon_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    row_ids_list: list[np.ndarray] = []
    probs_list: list[np.ndarray] = []
    entropy_list: list[np.ndarray] = []

    num_classes = len(bundle.class_names)
    with torch.no_grad():
        for loader in (bundle.val_loader, bundle.test_loader):
            for x, y, row_ids in loader:
                x = x.to(device)
                out = vae(x)
                recon_err = F.mse_loss(out.recon.float(), x.float(), reduction="none").mean(
                    dim=(1, 2, 3)
                )
                latents_list.append(out.mu.float().cpu().numpy())
                recon_list.append(recon_err.cpu().numpy())
                targets_list.append(y.numpy())
                row_ids_list.append(row_ids.numpy())

                if clf is not None and temp_scaler is not None:
                    logits = clf(x)
                    probs = temp_scaler.predict_proba(logits).cpu().numpy()
                else:
                    probs = np.full((len(x), num_classes), 1.0 / max(1, num_classes), dtype=np.float32)

                ent = -(probs * np.log(np.clip(probs, 1e-8, 1.0))).sum(axis=1)
                norm_ent = ent / max(1e-6, math.log(max(2, num_classes)))
                probs_list.append(probs)
                entropy_list.append(norm_ent)

    latents = np.concatenate(latents_list, axis=0)
    recon_errors = np.concatenate(recon_list, axis=0)
    targets = np.concatenate(targets_list, axis=0)
    row_ids = np.concatenate(row_ids_list, axis=0)
    probs_all = np.concatenate(probs_list, axis=0)
    entropy_all = np.concatenate(entropy_list, axis=0)

    # Regularized Mahalanobis distance from training latent centroid.
    diff = latents - mean_vec[None, :]
    mahal = np.sqrt(np.maximum(0.0, np.einsum("ij,jk,ik->i", diff, prec_mat, diff)))

    anom_cfg = vae_cfg.get("anomaly", {})
    umap_cfg = anom_cfg.get("umap", {})
    hdb_cfg = anom_cfg.get("hdbscan", {})
    weights = anom_cfg.get("weights", {"recon": 0.45, "latent_density": 0.35, "entropy": 0.20})

    n_neighbors = max(2, min(int(umap_cfg.get("n_neighbors", 15)), len(latents) - 1))
    umap_model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=float(umap_cfg.get("min_dist", 0.1)),
        metric=str(umap_cfg.get("metric", "euclidean")),
        random_state=seed,
    )
    umap_2d = umap_model.fit_transform(latents)

    cluster_labels, hdb_outlier, cluster_backend = _cluster_embeddings(
        umap_2d,
        min_cluster_size=int(hdb_cfg.get("min_cluster_size", 8)),
        min_samples=int(hdb_cfg.get("min_samples", 4)),
    )

    z_recon = _robust_zscore(recon_errors)
    z_density = 0.6 * _robust_zscore(mahal) + 0.4 * _robust_zscore(hdb_outlier)
    z_entropy = _robust_zscore(entropy_all) if clf is not None else np.zeros_like(z_recon)

    w_recon = float(weights.get("recon", 0.45))
    w_dens = float(weights.get("latent_density", 0.35))
    w_ent = float(weights.get("entropy", 0.20)) if clf is not None else 0.0
    w_sum = max(1e-8, w_recon + w_dens + w_ent)

    composite_score = (w_recon * z_recon + w_dens * z_density + w_ent * z_entropy) / w_sum

    recon_pct = float(anom_cfg.get("recon_percentile_trigger", 99.5))
    ent_thresh = float(anom_cfg.get("entropy_threshold", 0.65))
    recon_cutoff = float(np.percentile(recon_errors, recon_pct))
    score_cutoff = float(np.percentile(composite_score, 95.0))

    extreme_mask = (recon_errors >= recon_cutoff) & (
        (entropy_all >= ent_thresh) if clf is not None else (z_density >= 1.5)
    )
    top_anomaly_mask = extreme_mask | (composite_score >= score_cutoff)

    # Cluster coherence check for potential novel glitch classes.
    min_cluster_sz = int(anom_cfg.get("min_discovery_cluster_size", 5))
    min_sil = float(anom_cfg.get("min_discovery_silhouette", 0.35))

    non_noise_labels = sorted({int(c) for c in cluster_labels if c >= 0})
    overall_silhouette: float | None = None
    if len(non_noise_labels) >= 2:
        nn_mask = cluster_labels >= 0
        overall_silhouette = float(silhouette_score(umap_2d[nn_mask], cluster_labels[nn_mask]))

    candidate_clusters: list[dict[str, Any]] = []
    for cid in non_noise_labels:
        cmask = cluster_labels == cid
        csize = int(cmask.sum())
        if csize < min_cluster_sz:
            continue
        mean_score = float(composite_score[cmask].mean())
        anom_frac = float(top_anomaly_mask[cmask].mean())
        if anom_frac < 0.35 and mean_score < float(np.percentile(composite_score, 85.0)):
            continue
        candidate_clusters.append(
            {
                "cluster_id": cid,
                "size": csize,
                "mean_anomaly_score": mean_score,
                "anomaly_fraction": anom_frac,
                "mean_recon_error": float(recon_errors[cmask].mean()),
                "mean_mahalanobis": float(mahal[cmask].mean()),
                "mean_entropy": float(entropy_all[cmask].mean()),
            }
        )

    discovery_triggered = bool(
        (len(candidate_clusters) > 0 and (overall_silhouette or 0.0) >= min_sil)
        or int(extreme_mask.sum()) >= max(1, min_cluster_sz // 2)
    )

    # Physical metadata statistics (anomalous vs baseline).
    meta_rows = manifest_df.loc[row_ids].reset_index(drop=True)
    phys_stats: dict[str, dict[str, Any]] = {}
    baseline_mask = ~top_anomaly_mask
    for col in ("peak_frequency", "duration", "snr"):
        if col not in meta_rows.columns:
            continue
        vals = pd.to_numeric(meta_rows[col], errors="coerce").to_numpy(dtype=np.float64)
        valid_a = vals[top_anomaly_mask & np.isfinite(vals)]
        valid_b = vals[baseline_mask & np.isfinite(vals)]
        if len(valid_a) >= 2 and len(valid_b) >= 2:
            stat, pval = mannwhitneyu(valid_a, valid_b, alternative="two-sided")
            diff, ci_lo, ci_hi = _bootstrap_mean_diff_ci(valid_a, valid_b, seed=seed)
            phys_stats[col] = {
                "anomaly_median": float(np.median(valid_a)),
                "baseline_median": float(np.median(valid_b)),
                "mean_diff": diff,
                "ci95": [ci_lo, ci_hi],
                "mannwhitney_u": float(stat),
                "p_value": float(pval),
            }

    # Supervised error analysis (top confusion pairs).
    error_analysis: dict[str, Any] = {"classifier_loaded": clf is not None}
    if clf is not None:
        preds = probs_all.argmax(axis=1)
        mis_mask = preds != targets
        pair_counts: dict[str, int] = {}
        for t_idx, p_idx in zip(targets[mis_mask], preds[mis_mask]):
            key = f"{bundle.class_names[int(t_idx)]} -> {bundle.class_names[int(p_idx)]}"
            pair_counts[key] = pair_counts.get(key, 0) + 1
        top_pairs = sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
        error_analysis.update(
            {
                "num_errors": int(mis_mask.sum()),
                "error_rate": float(mis_mask.mean()) if len(targets) else 0.0,
                "top_confusions": [{"pair": k, "count": v} for k, v in top_pairs],
                "high_entropy_error_rate": float(mis_mask[entropy_all >= ent_thresh].mean())
                if (entropy_all >= ent_thresh).any()
                else 0.0,
            }
        )

    # Top anomalous sample records for researcher inspection.
    order_anom = np.argsort(-composite_score)[:20]
    top_samples: list[dict[str, Any]] = []
    for pos in order_anom:
        mrow = meta_rows.iloc[int(pos)]
        top_samples.append(
            {
                "gravityspy_id": str(mrow["gravityspy_id"]),
                "ifo": str(mrow["ifo"]),
                "event_time": float(mrow["event_time"]),
                "label": str(mrow["label"]),
                "cluster_id": int(cluster_labels[pos]),
                "anomaly_score": float(composite_score[pos]),
                "recon_error": float(recon_errors[pos]),
                "mahalanobis": float(mahal[pos]),
                "entropy": float(entropy_all[pos]),
                "extreme_trigger": bool(extreme_mask[pos]),
                "peak_frequency": float(mrow["peak_frequency"])
                if "peak_frequency" in mrow and pd.notna(mrow["peak_frequency"])
                else None,
                "duration": float(mrow["duration"])
                if "duration" in mrow and pd.notna(mrow["duration"])
                else None,
                "snr": float(mrow["snr"]) if "snr" in mrow and pd.notna(mrow["snr"]) else None,
            }
        )

    score_diff, score_lo, score_hi = _bootstrap_mean_diff_ci(
        composite_score[top_anomaly_mask], composite_score[baseline_mask], seed=seed
    )

    out_dir = artifact_dir / "anomaly"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "source": effective_source,
        "is_synthetic": effective_source == "synthetic",
        "vae_run": vae_run,
        "cluster_backend": cluster_backend,
        "num_evaluated": int(len(latents)),
        "num_clusters": len(non_noise_labels),
        "num_noise_points": int((cluster_labels == -1).sum()),
        "silhouette_score": overall_silhouette,
        "recon_percentile_trigger": recon_pct,
        "recon_cutoff": recon_cutoff,
        "score_cutoff_p95": score_cutoff,
        "num_extreme_triggers": int(extreme_mask.sum()),
        "num_top_anomalies": int(top_anomaly_mask.sum()),
        "anomaly_score_separation": {
            "mean_diff": score_diff,
            "ci95": [score_lo, score_hi],
        },
        "candidate_clusters": candidate_clusters,
        "discovery_triggered": discovery_triggered,
        "physical_stats": phys_stats,
        "error_analysis": error_analysis,
        "top_anomalous_samples": top_samples,
        "class_names": bundle.class_names,
        "leakage_report": bundle.leakage_report,
    }

    with (out_dir / "anomaly_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    np.savez_compressed(
        out_dir / "anomaly_embeddings.npz",
        umap_2d=umap_2d.astype(np.float32),
        cluster_labels=cluster_labels.astype(np.int32),
        targets=targets.astype(np.int32),
        row_ids=row_ids.astype(np.int32),
        anomaly_scores=composite_score.astype(np.float32),
        recon_errors=recon_errors.astype(np.float32),
        mahalanobis=mahal.astype(np.float32),
        entropy=entropy_all.astype(np.float32),
        extreme_mask=extreme_mask.astype(np.bool_),
    )

    if discovery_triggered:
        tag = "[SYNTHETIC_VALIDATION_ONLY]" if results["is_synthetic"] else "[REAL_DATA_CANDIDATE]"
        print(
            f"\n{'=' * 72}\n"
            f"DISCOVERY ALERT {tag}: {len(candidate_clusters)} candidate cluster(s), "
            f"{results['num_extreme_triggers']} extreme trigger(s), "
            f"silhouette={overall_silhouette}\n"
            f"{'=' * 72}\n"
        )
    else:
        print(
            f"[ANOMALY] Done. Evaluated={len(latents)}, clusters={len(non_noise_labels)}, "
            f"discovery_triggered=False"
        )

    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OOD anomaly discovery on Gravity Spy.")
    parser.add_argument("--vae-config", required=True, help="Path to VAE YAML config.")
    parser.add_argument("--baseline-config", default=None, help="Optional supervised YAML config.")
    parser.add_argument(
        "--source",
        choices=["subset_urls", "hdf5", "synthetic"],
        default=None,
        help="Optional override for data source.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    vae_cfg = load_config(args.vae_config)
    base_cfg = load_config(args.baseline_config) if args.baseline_config else None
    run_anomaly_pipeline(vae_cfg, baseline_cfg=base_cfg, source_override=args.source)


if __name__ == "__main__":
    main()
