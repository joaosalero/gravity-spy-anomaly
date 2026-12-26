"""Unsupervised OOD anomaly discovery and 9-method cross-run O3b benchmark."""

from __future__ import annotations

import argparse
import inspect
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import mannwhitneyu, rankdata
from sklearn.cluster import HDBSCAN as SklearnHDBSCAN
from sklearn.covariance import LedoitWolf
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from umap import UMAP

from src.config import load_config, resolve_safe_path, seed_everything
from src.data import prepare_dataloaders, prepare_o3b_probe_loader
from src.models import (
    BetaVAE,
    GlitchClassifier,
    MultiViewGatedGlitchNet,
    TemperatureScaler,
    compute_classification_metrics,
    compute_morphology_recon_error,
)
from src.ood_methods import (
    ClassConditionalMahalanobis,
    DeepKNNScorer,
    ViMScorer,
    compute_cross_timescale_jsd,
    compute_ensemble_jsd,
    compute_ood_metrics_with_ci,
    compute_react_energy,
)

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


def _rank_zscore(values: np.ndarray) -> np.ndarray:
    """Monotonic rank-based normal-scale score robust to heavy tails."""
    arr = np.asarray(values, dtype=np.float64)
    ranks = rankdata(arr, method="average") / float(max(1, len(arr) + 1))
    return (ranks - 0.5) / 0.288675  # Unit std of Uniform(0, 1)


def _bootstrap_mean_diff_ci(
    group_a: np.ndarray,
    group_b: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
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


def _make_umap(n_neighbors: int, min_dist: float, metric: str, seed: int) -> UMAP:
    kwargs: dict[str, Any] = {
        "n_components": 2,
        "n_neighbors": n_neighbors,
        "min_dist": min_dist,
        "metric": metric,
        "random_state": seed,
        "n_jobs": 1,
    }
    if "compatibility_layout" in inspect.signature(UMAP.__init__).parameters:
        kwargs["compatibility_layout"] = True
    return UMAP(**kwargs)


def _cluster_embeddings(
    embeddings_2d: np.ndarray,
    min_cluster_size: int,
    min_samples: int,
) -> tuple[np.ndarray, np.ndarray, str]:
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

    k = max(2, min(eff_min_samples + 1, n))
    nn = NearestNeighbors(n_neighbors=k).fit(embeddings_2d)
    dists, _ = nn.kneighbors(embeddings_2d)
    knn_score = dists[:, 1:].mean(axis=1)
    return labels.astype(np.int32), knn_score.astype(np.float64), "sklearn_hdbscan"


def _load_classifier_entry(
    cfg: dict[str, Any],
    artifact_dir: Path,
    device: torch.device,
) -> dict[str, Any] | None:
    run_name = str(cfg["experiment"]["name"])
    ckpt_path = artifact_dir / "checkpoints" / run_name / "best.pt"
    if not ckpt_path.is_file():
        return None
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    meta = ckpt["meta"]
    arch = str(meta.get("architecture", "single_view"))
    if arch == "multiview_gated":
        model: nn.Module = MultiViewGatedGlitchNet(
            backbone=str(meta["backbone"]),
            num_classes=int(meta["num_classes"]),
            num_views=int(meta.get("num_views", meta["in_channels"])),
            pretrained=False,
            dropout=float(meta.get("dropout", 0.2)),
            attn_dim=int(meta.get("attn_dim", 128)),
        ).to(device)
    else:
        model = GlitchClassifier(
            backbone=str(meta["backbone"]),
            num_classes=int(meta["num_classes"]),
            in_channels=int(meta["in_channels"]),
            pretrained=False,
            dropout=float(meta.get("dropout", 0.2)),
        ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    temp = float(meta.get("temperature", 1.0))
    return {
        "name": run_name,
        "architecture": arch,
        "backbone": str(meta["backbone"]),
        "model": model,
        "temperature": temp,
        "scaler": TemperatureScaler(init_temp=temp).to(device),
        "head_weight": model.head.weight.detach().float().cpu().numpy(),
        "head_bias": model.head.bias.detach().float().cpu().numpy(),
    }


def _extract_all(
    loaders: tuple[Any, ...],
    vae: BetaVAE,
    clf_entries: list[dict[str, Any]],
    num_classes: int,
    device: torch.device,
) -> dict[str, Any]:
    vae_mu_list: list[np.ndarray] = []
    raw_mse_list: list[np.ndarray] = []
    morph_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []
    row_ids_list: list[np.ndarray] = []

    per_clf: list[dict[str, list[np.ndarray]]] = [
        {"feats": [], "logits": [], "probs": [], "attn": [], "view_logits": []}
        for _ in clf_entries
    ]

    with torch.no_grad():
        for loader in loaders:
            for x, y, row_ids in loader:
                x = x.to(device)
                out = vae(x)
                errs = compute_morphology_recon_error(out.recon, x)
                vae_mu_list.append(out.mu.float().cpu().numpy())
                raw_mse_list.append(errs["raw_mse"].cpu().numpy())
                morph_list.append(errs["morphology_error"].cpu().numpy())
                targets_list.append(y.numpy())
                row_ids_list.append(row_ids.numpy())

                for ci, entry in enumerate(clf_entries):
                    m = entry["model"]
                    if isinstance(m, MultiViewGatedGlitchNet):
                        mout = m(x)
                        feats_t = mout.fused_features
                        logits_t = mout.logits
                        per_clf[ci]["attn"].append(mout.attn_weights.float().cpu().numpy())
                        per_clf[ci]["view_logits"].append(mout.view_logits.float().cpu().numpy())
                    else:
                        feats_t = m.forward_features(x)
                        logits_t = m.head(feats_t)
                    probs_t = entry["scaler"].predict_proba(logits_t)
                    per_clf[ci]["feats"].append(feats_t.float().cpu().numpy())
                    per_clf[ci]["logits"].append(logits_t.float().cpu().numpy())
                    per_clf[ci]["probs"].append(probs_t.float().cpu().numpy())

    clf_out: list[dict[str, np.ndarray]] = []
    for bucket in per_clf:
        item: dict[str, np.ndarray] = {
            "feats": np.concatenate(bucket["feats"], axis=0),
            "logits": np.concatenate(bucket["logits"], axis=0),
            "probs": np.concatenate(bucket["probs"], axis=0),
        }
        if bucket["attn"]:
            item["attn"] = np.concatenate(bucket["attn"], axis=0)
            item["view_logits"] = np.concatenate(bucket["view_logits"], axis=0)
        clf_out.append(item)

    if clf_out:
        probs_all = np.mean([c["probs"] for c in clf_out], axis=0)
    else:
        n_tot = sum(len(a) for a in targets_list)
        probs_all = np.full((n_tot, num_classes), 1.0 / max(1, num_classes), dtype=np.float32)

    ent = -(probs_all * np.log(np.clip(probs_all, 1e-8, 1.0))).sum(axis=1)
    norm_ent = ent / max(1e-6, math.log(max(2, num_classes)))

    return {
        "vae_mu": np.concatenate(vae_mu_list, axis=0),
        "raw_mse": np.concatenate(raw_mse_list, axis=0),
        "morphology_error": np.concatenate(morph_list, axis=0),
        "targets": np.concatenate(targets_list, axis=0),
        "row_ids": np.concatenate(row_ids_list, axis=0),
        "probs": probs_all,
        "entropy": norm_ent,
        "clf_outputs": clf_out,
    }


def _fit_ood_suite(
    train_data: dict[str, Any],
    clf_entries: list[dict[str, Any]],
    num_classes: int,
) -> dict[str, Any]:
    """Fit all generative and discriminative OOD detectors strictly on O1/O2 train."""
    lw = LedoitWolf().fit(train_data["vae_mu"])
    suite: dict[str, Any] = {
        "vae_mean": lw.location_,
        "vae_precision": lw.precision_,
        "clf_scorers": [],
    }
    train_y = train_data["targets"]
    for ci, entry in enumerate(clf_entries):
        co = train_data["clf_outputs"][ci]
        feats = co["feats"]
        logits = co["logits"]
        vim = ViMScorer(subspace_dim=min(64, max(8, feats.shape[1] // 4))).fit(feats, logits)
        cmahal = ClassConditionalMahalanobis().fit(feats, train_y, num_classes=num_classes)
        knn = DeepKNNScorer(n_neighbors=10).fit(feats)
        react_clip = float(np.percentile(feats, 90.0))
        suite["clf_scorers"].append(
            {
                "vim": vim,
                "class_mahalanobis": cmahal,
                "deep_knn": knn,
                "react_clip": react_clip,
            }
        )
    return suite


def _score_ood_suite(
    data: dict[str, Any],
    suite: dict[str, Any],
    clf_entries: list[dict[str, Any]],
) -> dict[str, np.ndarray]:
    """Compute all 9 OOD score vectors on an evaluation dataset."""
    diff = data["vae_mu"] - suite["vae_mean"][None, :]
    vae_mahal = np.sqrt(
        np.maximum(0.0, np.einsum("ij,jk,ik->i", diff, suite["vae_precision"], diff))
    )

    scores: dict[str, np.ndarray] = {
        "vae_mahalanobis": vae_mahal,
        "vae_morphology_error": data["morphology_error"].astype(np.float64),
        "vae_raw_mse": data["raw_mse"].astype(np.float64),
        "calibrated_entropy": data["entropy"].astype(np.float64),
    }

    if clf_entries:
        vim_list, cmahal_list, knn_list, react_list, jsd_list = [], [], [], [], []
        for ci, entry in enumerate(clf_entries):
            co = data["clf_outputs"][ci]
            sc = suite["clf_scorers"][ci]
            vim_list.append(sc["vim"].score(co["feats"], co["logits"]))
            cmahal_list.append(sc["class_mahalanobis"].score(co["feats"]))
            knn_list.append(sc["deep_knn"].score(co["feats"]))
            react_list.append(
                compute_react_energy(
                    co["feats"],
                    entry["head_weight"],
                    entry["head_bias"],
                    clip_val=sc["react_clip"],
                    temperature=entry["temperature"],
                )
            )
            if "view_logits" in co:
                jsd_list.append(
                    compute_cross_timescale_jsd(co["view_logits"], temperature=entry["temperature"])
                )

        scores["vim"] = np.mean([_rank_zscore(v) for v in vim_list], axis=0)
        scores["class_mahalanobis"] = np.mean([_rank_zscore(v) for v in cmahal_list], axis=0)
        scores["deep_knn"] = np.mean([_rank_zscore(v) for v in knn_list], axis=0)
        scores["react_energy"] = np.mean([_rank_zscore(v) for v in react_list], axis=0)
        if jsd_list:
            scores["cross_timescale_jsd"] = np.mean([_rank_zscore(v) for v in jsd_list], axis=0)
        if len(clf_entries) >= 2:
            probs_list = [co["probs"] for co in data["clf_outputs"]]
            scores["ensemble_epistemic_jsd"] = compute_ensemble_jsd(probs_list)

        # Unsupervised hybrid fusion (zero O3b label peeking).
        fusion_keys = [
            k
            for k in (
                "vim",
                "class_mahalanobis",
                "deep_knn",
                "react_energy",
                "cross_timescale_jsd",
                "ensemble_epistemic_jsd",
                "calibrated_entropy",
            )
            if k in scores
        ]
        scores["hybrid_semantic_physics"] = np.mean(
            [_rank_zscore(scores[k]) for k in fusion_keys], axis=0
        )

    return scores


def _compute_ablation(
    labels: np.ndarray,
    raw_mse: np.ndarray,
    morph_err: np.ndarray,
    target_class: str = "Extremely_Loud",
    top_k_frac: float = 0.10,
) -> dict[str, Any]:
    n = len(labels)
    k = max(1, int(round(n * top_k_frac)))
    top_raw = np.argsort(-raw_mse)[:k]
    top_morph = np.argsort(-morph_err)[:k]
    raw_frac = float(np.mean(labels[top_raw] == target_class))
    morph_frac = float(np.mean(labels[top_morph] == target_class))
    return {
        "target_class": target_class,
        "top_k": k,
        "base_rate": float(np.mean(labels == target_class)),
        "raw_mse_fraction": raw_frac,
        "morphology_fraction": morph_frac,
        "relative_reduction_pct": (
            (raw_frac - morph_frac) / max(1e-8, raw_frac) * 100.0 if raw_frac > 0 else 0.0
        ),
    }


def _compute_attention_profiles(
    attn_matrix: np.ndarray,
    group_labels: np.ndarray,
) -> dict[str, list[float]]:
    profiles: dict[str, list[float]] = {}
    for g in sorted(set(group_labels.tolist())):
        mask = group_labels == g
        if mask.sum() >= 3:
            profiles[str(g)] = [round(float(v), 4) for v in attn_matrix[mask].mean(axis=0)]
    return profiles


def _run_o3b_benchmark(
    vae_cfg: dict[str, Any],
    vae: BetaVAE,
    clf_entries: list[dict[str, Any]],
    suite: dict[str, Any],
    class_names: list[str],
    device: torch.device,
    out_dir: Path,
    max_samples: int,
    seed: int,
) -> dict[str, Any]:
    align_h5 = str(vae_cfg["data"].get("source", "")) == "hdf5"
    o3_loader, o3_df = prepare_o3b_probe_loader(
        vae_cfg,
        known_class_names=class_names,
        max_samples=max_samples,
        seed=seed,
        align_to_hdf5=align_h5,
    )
    data = _extract_all((o3_loader,), vae, clf_entries, len(class_names), device)
    meta = o3_df.set_index("manifest_idx").loc[data["row_ids"]].reset_index(drop=True)
    scores = _score_ood_suite(data, suite, clf_entries)

    is_unseen = meta["is_unseen_o3_class"].to_numpy(dtype=bool)
    group_col = meta["o3_group"].astype(str).to_numpy()
    labels_arr = meta["ml_label"].astype(str).to_numpy()
    known_mask = group_col == "known_o1o2_class"

    # Benchmark all OOD methods: overall unseen O3 vs known, plus per unseen class.
    method_order = [
        k
        for k in (
            "hybrid_semantic_physics",
            "vim",
            "class_mahalanobis",
            "deep_knn",
            "react_energy",
            "ensemble_epistemic_jsd",
            "cross_timescale_jsd",
            "calibrated_entropy",
            "vae_mahalanobis",
            "vae_morphology_error",
            "vae_raw_mse",
        )
        if k in scores
    ]

    ctrl_all: dict[str, Any] = {}
    ctrl_fast: dict[str, Any] = {}
    ctrl_blf: dict[str, Any] = {}

    eval_all = known_mask | is_unseen
    eval_fast = known_mask | (group_col == "unseen_Fast_Scattering")
    eval_blf = known_mask | (group_col == "unseen_Blip_Low_Frequency")

    for mname in method_order:
        svec = scores[mname]
        if is_unseen[eval_all].any() and known_mask[eval_all].any():
            ctrl_all[mname] = compute_ood_metrics_with_ci(
                is_unseen[eval_all].astype(np.int64), svec[eval_all], n_boot=600, seed=seed
            )
        if (group_col == "unseen_Fast_Scattering")[eval_fast].any() and known_mask[eval_fast].any():
            ctrl_fast[mname] = compute_ood_metrics_with_ci(
                (group_col[eval_fast] == "unseen_Fast_Scattering").astype(np.int64),
                svec[eval_fast],
                n_boot=400,
                seed=seed,
            )
        if (group_col == "unseen_Blip_Low_Frequency")[eval_blf].any() and known_mask[eval_blf].any():
            ctrl_blf[mname] = compute_ood_metrics_with_ci(
                (group_col[eval_blf] == "unseen_Blip_Low_Frequency").astype(np.int64),
                svec[eval_blf],
                n_boot=400,
                seed=seed,
            )

    primary_score = scores.get("hybrid_semantic_physics", scores["vae_mahalanobis"])

    # Group summaries.
    group_summary: dict[str, dict[str, Any]] = {}
    for gname in sorted(set(group_col.tolist())):
        gm = group_col == gname
        group_summary[gname] = {
            "count": int(gm.sum()),
            "mean_primary_score": float(primary_score[gm].mean()),
            "median_vim": float(np.median(scores["vim"][gm])) if "vim" in scores else None,
            "median_class_mahal": float(np.median(scores["class_mahalanobis"][gm]))
            if "class_mahalanobis" in scores
            else None,
            "median_cross_jsd": float(np.median(scores["cross_timescale_jsd"][gm]))
            if "cross_timescale_jsd" in scores
            else None,
            "median_vae_mahal": float(np.median(scores["vae_mahalanobis"][gm])),
            "median_entropy": float(np.median(scores["calibrated_entropy"][gm])),
            "mean_snr": float(pd.to_numeric(meta.loc[gm, "snr"], errors="coerce").median()),
            "mean_peak_freq": float(
                pd.to_numeric(meta.loc[gm, "peak_frequency"], errors="coerce").median()
            ),
            "mean_q_value": float(pd.to_numeric(meta.loc[gm, "q_value"], errors="coerce").median()),
        }

    # Attention profiles on O3b subgroups if multiview classifier exists.
    o3_attn_profiles: dict[str, list[float]] = {}
    for ci, co in enumerate(data["clf_outputs"]):
        if "attn" in co:
            o3_attn_profiles = _compute_attention_profiles(co["attn"], group_col)
            break

    # UMAP + HDBSCAN on best semantic embeddings (or VAE latents).
    embed_for_umap = (
        data["clf_outputs"][0]["feats"] if data["clf_outputs"] else data["vae_mu"]
    )
    anom_cfg = vae_cfg.get("anomaly", {})
    umap_cfg = anom_cfg.get("umap", {})
    hdb_cfg = anom_cfg.get("hdbscan", {})
    n_neighbors = max(2, min(int(umap_cfg.get("n_neighbors", 15)), len(embed_for_umap) - 1))
    umap_2d = _make_umap(
        n_neighbors=n_neighbors,
        min_dist=float(umap_cfg.get("min_dist", 0.1)),
        metric="cosine" if data["clf_outputs"] else "euclidean",
        seed=seed,
    ).fit_transform(embed_for_umap)

    cluster_labels, _, cluster_backend = _cluster_embeddings(
        umap_2d,
        min_cluster_size=max(6, int(hdb_cfg.get("min_cluster_size", 10))),
        min_samples=max(3, int(hdb_cfg.get("min_samples", 5))),
    )
    non_noise = sorted({int(c) for c in cluster_labels if c >= 0})
    o3_sil = None
    if len(non_noise) >= 2:
        nn_m = cluster_labels >= 0
        o3_sil = float(silhouette_score(umap_2d[nn_m], cluster_labels[nn_m]))

    order = np.argsort(-primary_score)[:15]
    top_o3: list[dict[str, Any]] = []
    for pos in order:
        r = meta.iloc[int(pos)]
        top_o3.append(
            {
                "gravityspy_id": str(r["gravityspy_id"]),
                "event_time": float(r["event_time"]),
                "o3_group": str(r["o3_group"]),
                "ml_label": str(r["ml_label"]),
                "ml_confidence": float(r["ml_confidence"]),
                "cluster_id": int(cluster_labels[pos]),
                "composite_score": float(primary_score[pos]),
                "morphology_error": float(scores["vae_morphology_error"][pos]),
                "mahalanobis": float(scores["vae_mahalanobis"][pos]),
                "entropy": float(scores["calibrated_entropy"][pos]),
                "vim": float(scores["vim"][pos]) if "vim" in scores else None,
                "cross_jsd": float(scores["cross_timescale_jsd"][pos])
                if "cross_timescale_jsd" in scores
                else None,
                "peak_frequency": float(r["peak_frequency"]),
                "duration": float(r["duration"]),
                "snr": float(r["snr"]),
                "q_value": float(r["q_value"]),
            }
        )

    np.savez_compressed(
        out_dir / "o3b_embeddings.npz",
        umap_2d=umap_2d.astype(np.float32),
        cluster_labels=cluster_labels.astype(np.int32),
        is_unseen=is_unseen.astype(np.bool_),
        composite_score=primary_score.astype(np.float32),
        entropy=scores["calibrated_entropy"].astype(np.float32),
        vae_mahalanobis=scores["vae_mahalanobis"].astype(np.float32),
    )

    ablation_o3 = _compute_ablation(
        labels_arr, scores["vae_raw_mse"], scores["vae_morphology_error"]
    )
    return {
        "record_id": 5649212,
        "dataset": "H1_O3b.csv",
        "num_evaluated": int(len(meta)),
        "views": list(vae_cfg["data"].get("views", ["url2"])),
        "align_to_hdf5": align_h5,
        "cluster_backend": cluster_backend,
        "num_clusters": len(non_noise),
        "silhouette_score": o3_sil,
        "positive_control_novelty_metrics": ctrl_all,
        "per_class_novelty_fast_scattering": ctrl_fast,
        "per_class_novelty_blip_low_freq": ctrl_blf,
        "ablation_extremely_loud": ablation_o3,
        "group_summary": group_summary,
        "attention_profiles_o3b": o3_attn_profiles,
        "top_anomalous_o3b": top_o3,
    }


def run_anomaly_pipeline(
    vae_cfg: dict[str, Any],
    baseline_cfg: dict[str, Any] | None = None,
    baseline_cfgs: list[dict[str, Any]] | None = None,
    source_override: str | None = None,
    o3_probe: bool = False,
    o3_samples: int = 360,
) -> dict[str, Any]:
    """Run OOD discovery, optional multi-backbone ensemble eval, and 9-method O3b benchmark."""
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

    all_base_cfgs: list[dict[str, Any]] = []
    if baseline_cfgs:
        all_base_cfgs.extend(baseline_cfgs)
    elif baseline_cfg is not None:
        all_base_cfgs.append(baseline_cfg)

    clf_entries: list[dict[str, Any]] = []
    for bc in all_base_cfgs:
        ent = _load_classifier_entry(bc, artifact_dir, device)
        if ent is not None:
            clf_entries.append(ent)

    train_data = _extract_all((bundle.train_loader,), vae, clf_entries, len(bundle.class_names), device)
    suite = _fit_ood_suite(train_data, clf_entries, num_classes=len(bundle.class_names))

    test_data = _extract_all((bundle.test_loader,), vae, clf_entries, len(bundle.class_names), device)
    eval_data = _extract_all(
        (bundle.val_loader, bundle.test_loader), vae, clf_entries, len(bundle.class_names), device
    )
    scores = _score_ood_suite(eval_data, suite, clf_entries)

    ensemble_test_metrics: dict[str, Any] | None = None
    if clf_entries:
        ensemble_test_metrics = compute_classification_metrics(
            test_data["probs"], test_data["targets"], num_classes=len(bundle.class_names)
        )
        ensemble_test_metrics["members"] = [
            f"{e['backbone']} ({e['architecture']})" for e in clf_entries
        ]

    # Attention profiles on O1/O2 held-out classes.
    o1o2_attn_profiles: dict[str, list[float]] = {}
    for co in eval_data["clf_outputs"]:
        if "attn" in co:
            cls_lbls = np.asarray([bundle.class_names[int(t)] for t in eval_data["targets"]])
            o1o2_attn_profiles = _compute_attention_profiles(co["attn"], cls_lbls)
            break

    anom_cfg = vae_cfg.get("anomaly", {})
    umap_cfg = anom_cfg.get("umap", {})
    hdb_cfg = anom_cfg.get("hdbscan", {})

    embed_2d_src = eval_data["clf_outputs"][0]["feats"] if eval_data["clf_outputs"] else eval_data["vae_mu"]
    n_neighbors = max(2, min(int(umap_cfg.get("n_neighbors", 15)), len(embed_2d_src) - 1))
    umap_2d = _make_umap(
        n_neighbors=n_neighbors,
        min_dist=float(umap_cfg.get("min_dist", 0.1)),
        metric="cosine" if eval_data["clf_outputs"] else "euclidean",
        seed=seed,
    ).fit_transform(embed_2d_src)

    cluster_labels, hdb_outlier, cluster_backend = _cluster_embeddings(
        umap_2d,
        min_cluster_size=int(hdb_cfg.get("min_cluster_size", 10)),
        min_samples=int(hdb_cfg.get("min_samples", 5)),
    )

    morph_err = scores["vae_morphology_error"]
    raw_mse = scores["vae_raw_mse"]
    mahal = scores["vae_mahalanobis"]
    entropy_all = scores["calibrated_entropy"]
    composite_score = scores.get("hybrid_semantic_physics", _robust_zscore(mahal))

    recon_pct = float(anom_cfg.get("recon_percentile_trigger", 99.5))
    ent_thresh = float(anom_cfg.get("entropy_threshold", 0.65))
    recon_cutoff = float(np.percentile(morph_err, recon_pct))
    score_cutoff = float(np.percentile(composite_score, 95.0))

    extreme_mask = (morph_err >= recon_cutoff) & (
        (entropy_all >= ent_thresh) if clf_entries else (_robust_zscore(mahal) >= 1.5)
    )
    top_anomaly_mask = extreme_mask | (composite_score >= score_cutoff)

    min_cluster_sz = int(anom_cfg.get("min_discovery_cluster_size", 6))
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
                "mean_morphology_error": float(morph_err[cmask].mean()),
                "mean_raw_mse": float(raw_mse[cmask].mean()),
                "mean_mahalanobis": float(mahal[cmask].mean()),
                "mean_entropy": float(entropy_all[cmask].mean()),
            }
        )

    discovery_triggered = bool(
        (len(candidate_clusters) > 0 and (overall_silhouette or 0.0) >= min_sil)
        or int(extreme_mask.sum()) >= max(1, min_cluster_sz // 2)
    )

    meta_rows = manifest_df.loc[eval_data["row_ids"]].reset_index(drop=True)
    ablation = _compute_ablation(
        meta_rows["label"].astype(str).to_numpy(), raw_mse, morph_err, "Extremely_Loud", 0.10
    )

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
            diff_m, ci_lo, ci_hi = _bootstrap_mean_diff_ci(valid_a, valid_b, seed=seed)
            phys_stats[col] = {
                "anomaly_median": float(np.median(valid_a)),
                "baseline_median": float(np.median(valid_b)),
                "mean_diff": diff_m,
                "ci95": [ci_lo, ci_hi],
                "mannwhitney_u": float(stat),
                "p_value": float(pval),
            }

    error_analysis: dict[str, Any] = {"classifier_loaded": len(clf_entries) > 0}
    if clf_entries:
        preds = eval_data["probs"].argmax(axis=1)
        mis_mask = preds != eval_data["targets"]
        pair_counts: dict[str, int] = {}
        for t_idx, p_idx in zip(eval_data["targets"][mis_mask], preds[mis_mask]):
            key = f"{bundle.class_names[int(t_idx)]} -> {bundle.class_names[int(p_idx)]}"
            pair_counts[key] = pair_counts.get(key, 0) + 1
        top_pairs = sorted(pair_counts.items(), key=lambda kv: kv[1], reverse=True)[:10]
        error_analysis.update(
            {
                "num_errors": int(mis_mask.sum()),
                "error_rate": float(mis_mask.mean()) if len(eval_data["targets"]) else 0.0,
                "top_confusions": [{"pair": k, "count": v} for k, v in top_pairs],
                "high_entropy_error_rate": float(mis_mask[entropy_all >= ent_thresh].mean())
                if (entropy_all >= ent_thresh).any()
                else 0.0,
            }
        )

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
                "recon_error": float(morph_err[pos]),
                "raw_mse": float(raw_mse[pos]),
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

    o3b_results: dict[str, Any] | None = None
    if o3_probe and effective_source != "synthetic":
        o3b_results = _run_o3b_benchmark(
            vae_cfg=vae_cfg,
            vae=vae,
            clf_entries=clf_entries,
            suite=suite,
            class_names=bundle.class_names,
            device=device,
            out_dir=out_dir,
            max_samples=o3_samples,
            seed=seed,
        )

    results = {
        "source": effective_source,
        "views": list(vae_cfg["data"].get("views", ["url2"])),
        "is_synthetic": effective_source == "synthetic",
        "vae_run": vae_run,
        "score_mode": "hybrid_semantic_physics" if clf_entries else "morphology_normalized",
        "cluster_backend": cluster_backend,
        "num_evaluated": int(len(eval_data["targets"])),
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
        "ensemble_test_metrics": ensemble_test_metrics,
        "attention_profiles_o1o2": o1o2_attn_profiles,
        "ablation_extremely_loud": ablation,
        "candidate_clusters": candidate_clusters,
        "discovery_triggered": discovery_triggered,
        "physical_stats": phys_stats,
        "error_analysis": error_analysis,
        "top_anomalous_samples": top_samples,
        "o3b_analysis": o3b_results,
        "class_names": bundle.class_names,
        "leakage_report": bundle.leakage_report,
    }

    with (out_dir / "anomaly_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    np.savez_compressed(
        out_dir / "anomaly_embeddings.npz",
        umap_2d=umap_2d.astype(np.float32),
        cluster_labels=cluster_labels.astype(np.int32),
        targets=eval_data["targets"].astype(np.int32),
        row_ids=eval_data["row_ids"].astype(np.int32),
        anomaly_scores=composite_score.astype(np.float32),
        recon_errors=morph_err.astype(np.float32),
        raw_mse=raw_mse.astype(np.float32),
        mahalanobis=mahal.astype(np.float32),
        entropy=entropy_all.astype(np.float32),
        extreme_mask=extreme_mask.astype(np.bool_),
    )

    if discovery_triggered:
        tag = "[SYNTHETIC_VALIDATION_ONLY]" if results["is_synthetic"] else "[REAL_DATA_CANDIDATE]"
        print(
            f"\n{'=' * 72}\n"
            f"DISCOVERY ALERT {tag}: {len(candidate_clusters)} candidate cluster(s), "
            f"silhouette={overall_silhouette}\n"
            f"{'=' * 72}\n"
        )
    else:
        print(
            f"[ANOMALY] Done. Evaluated={len(eval_data['targets'])}, "
            f"clusters={len(non_noise_labels)}, discovery_triggered=False"
        )

    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run 4-view OOD discovery and O3b benchmark.")
    parser.add_argument("--vae-config", required=True, help="Path to VAE YAML config.")
    parser.add_argument("--baseline-config", default=None, help="Single supervised YAML config.")
    parser.add_argument(
        "--baseline-configs",
        nargs="+",
        default=None,
        help="One or more supervised YAML configs for ensemble evaluation.",
    )
    parser.add_argument(
        "--source",
        choices=["subset_urls", "hdf5", "synthetic"],
        default=None,
        help="Optional override for data source.",
    )
    parser.add_argument("--o3-probe", action="store_true", help="Run blinded H1 O3b benchmark.")
    parser.add_argument("--o3-samples", type=int, default=360, help="H1 O3b sample count.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    vae_cfg = load_config(args.vae_config)
    base_cfgs = (
        [load_config(p) for p in args.baseline_configs]
        if args.baseline_configs
        else ([load_config(args.baseline_config)] if args.baseline_config else None)
    )
    run_anomaly_pipeline(
        vae_cfg,
        baseline_cfgs=base_cfgs,
        source_override=args.source,
        o3_probe=args.o3_probe,
        o3_samples=args.o3_samples,
    )


if __name__ == "__main__":
    main()
