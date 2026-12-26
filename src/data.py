"""Gravity Spy data ingestion, leakage-free splitting, and physics-safe transforms."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import h5py
import numpy as np
import pandas as pd
import requests
import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.config import load_config, resolve_safe_path, seed_everything

ZENODO_RECORD_ID: int = 1486046
METADATA_URL: str = (
    f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/"
    "trainingset_v1d1_metadata.csv/content"
)
METADATA_MD5: str = "c16d135f5ad3f029a3ef32114e280e79"
HDF5_URL: str = (
    f"https://zenodo.org/api/records/{ZENODO_RECORD_ID}/files/"
    "trainingsetv1d1.h5/content"
)
HDF5_MD5: str = "a6665b4ebee7b4ea57164ee743c2bd11"

O3B_RECORD_ID: int = 5649212
O3B_H1_CSV_URL: str = (
    f"https://zenodo.org/api/records/{O3B_RECORD_ID}/files/H1_O3b.csv/content"
)

# Verified luminance range alignment between trainingsetv1d1.h5 and Panoptes PNGs.
H5_LUM_LO, H5_LUM_HI = 0.083, 0.869
PNG_LUM_LO, PNG_LUM_HI = 0.118, 0.784

ALLOWED_DOWNLOAD_HOSTS: frozenset[str] = frozenset(
    {
        "zenodo.org",
        "panoptes-uploads.zooniverse.org",
    }
)

SYNTHETIC_CLASSES: tuple[str, ...] = (
    "Blip",
    "Whistle",
    "Power_Line",
    "Scattered_Light",
    "Koi_Fish",
    "Chirp",
)


@dataclass(frozen=True)
class DataBundle:
    """Container returned by :func:`prepare_dataloaders`."""

    train_loader: DataLoader[tuple[torch.Tensor, int, int]]
    val_loader: DataLoader[tuple[torch.Tensor, int, int]]
    test_loader: DataLoader[tuple[torch.Tensor, int, int]]
    class_names: list[str]
    manifest_df: pd.DataFrame
    class_weights: torch.Tensor
    leakage_report: dict[str, Any]
    source: str


def validate_download_url(url: str) -> str:
    """Validate that a remote asset URL uses HTTPS and an allowlisted host."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")
    parsed = urlparse(url.strip())
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Only HTTPS URLs are permitted, got scheme '{parsed.scheme}'.")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_DOWNLOAD_HOSTS:
        raise ValueError(
            f"Host '{host}' is not in allowlist {sorted(ALLOWED_DOWNLOAD_HOSTS)}."
        )
    return url.strip()


def compute_md5(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute MD5 hex digest of a local file."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(
    url: str,
    dest: Path,
    expected_md5: str | None = None,
    timeout: int = 30,
) -> Path:
    """Atomically download an allowlisted HTTPS resource with optional MD5 check."""
    safe_url = validate_download_url(url)
    dest_resolved = resolve_safe_path(dest)
    dest_resolved.parent.mkdir(parents=True, exist_ok=True)

    if dest_resolved.is_file():
        if expected_md5 is None or compute_md5(dest_resolved) == expected_md5.lower():
            return dest_resolved

    tmp_path = dest_resolved.with_suffix(dest_resolved.suffix + ".part")
    try:
        with requests.get(safe_url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        handle.write(chunk)

        if expected_md5 is not None:
            actual_md5 = compute_md5(tmp_path)
            if actual_md5 != expected_md5.lower():
                raise ValueError(
                    f"MD5 mismatch for {dest_resolved.name}: "
                    f"expected {expected_md5.lower()}, got {actual_md5}."
                )

        tmp_path.replace(dest_resolved)
    except (requests.RequestException, OSError, ValueError):
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    return dest_resolved


def load_or_download_metadata(
    data_dir: Path,
    record_id: int = ZENODO_RECORD_ID,
) -> pd.DataFrame:
    """Load cached Gravity Spy v1.1 metadata CSV or download it from Zenodo."""
    safe_dir = resolve_safe_path(data_dir)
    safe_dir.mkdir(parents=True, exist_ok=True)
    csv_path = safe_dir / "trainingset_v1d1_metadata.csv"

    url = (
        f"https://zenodo.org/api/records/{int(record_id)}/files/"
        "trainingset_v1d1_metadata.csv/content"
    )
    expected_md5 = METADATA_MD5 if int(record_id) == ZENODO_RECORD_ID else None
    download_file(url, csv_path, expected_md5=expected_md5, timeout=60)

    df = pd.read_csv(csv_path)
    required_cols = {"gravityspy_id", "label", "ifo", "event_time"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Metadata CSV missing required columns: {sorted(missing)}")

    df["event_time"] = pd.to_numeric(df["event_time"], errors="coerce")
    df = df.dropna(subset=["gravityspy_id", "label", "ifo", "event_time"]).copy()
    df["gravityspy_id"] = df["gravityspy_id"].astype(str)
    df["label"] = df["label"].astype(str)
    df["ifo"] = df["ifo"].astype(str)
    return df.reset_index(drop=True)


def select_stratified_subset(
    df: pd.DataFrame,
    max_samples_per_class: int | None,
    min_samples_per_class: int,
    seed: int = 42,
) -> pd.DataFrame:
    """Select a reproducible class-stratified subset preserving rare classes."""
    if min_samples_per_class < 1:
        raise ValueError("min_samples_per_class must be >= 1.")
    if max_samples_per_class is not None and max_samples_per_class < min_samples_per_class:
        raise ValueError("max_samples_per_class must be >= min_samples_per_class.")

    rng = np.random.default_rng(seed)
    chunks: list[pd.DataFrame] = []
    for _, grp in df.groupby("label", sort=True):
        if len(grp) < min_samples_per_class:
            continue
        if max_samples_per_class is not None and len(grp) > max_samples_per_class:
            idx = rng.choice(grp.index.to_numpy(), size=max_samples_per_class, replace=False)
            chunks.append(grp.loc[np.sort(idx)])
        else:
            chunks.append(grp)

    if not chunks:
        raise ValueError(
            f"No classes met min_samples_per_class={min_samples_per_class}."
        )
    return pd.concat(chunks, axis=0).reset_index(drop=True)


class _UnionFind:
    """Compact disjoint-set structure for grouping temporal/ID neighbors."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def build_leakage_free_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    min_time_gap_sec: float = 2.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign ``train``/``val``/``test`` splits with zero ID or temporal leakage.

    Triggers from the same interferometer (``ifo``) occurring within
    ``min_time_gap_sec`` seconds, or sharing the same ``gravityspy_id``, are
    merged into atomic groups via union-find and assigned together.
    """
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5):
        raise ValueError("val_ratio and test_ratio must each lie in (0, 0.5).")
    if val_ratio + test_ratio >= 0.8:
        raise ValueError("Sum of val_ratio and test_ratio must be < 0.8.")
    if min_time_gap_sec < 0.0:
        raise ValueError("min_time_gap_sec must be >= 0.")

    work = df.reset_index(drop=True).copy()
    n = len(work)
    if n < 3:
        raise ValueError(f"Need at least 3 samples to split, got {n}.")

    uf = _UnionFind(n)

    # Group identical gravityspy_id entries.
    seen_ids: dict[str, int] = {}
    for i, gid in enumerate(work["gravityspy_id"].astype(str)):
        prev = seen_ids.get(gid)
        if prev is not None:
            uf.union(prev, i)
        else:
            seen_ids[gid] = i

    # Group temporally adjacent triggers within the same IFO.
    for _, grp in work.groupby("ifo", sort=True):
        order = grp.sort_values("event_time").index.to_numpy()
        times = work.loc[order, "event_time"].to_numpy(dtype=np.float64)
        for pos in range(1, len(order)):
            if times[pos] - times[pos - 1] < min_time_gap_sec:
                uf.union(int(order[pos - 1]), int(order[pos]))

    roots = [uf.find(i) for i in range(n)]
    unique_roots = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    work["group_id"] = [unique_roots[r] for r in roots]

    # Summarize each atomic group by its majority label (deterministic tie-break).
    group_rows: list[tuple[int, str, int]] = []
    for gid, grp in work.groupby("group_id", sort=True):
        counts = grp["label"].value_counts()
        maj_label = str(counts.index[0])
        group_rows.append((int(gid), maj_label, len(grp)))

    groups_df = pd.DataFrame(group_rows, columns=["group_id", "maj_label", "size"])
    rng = np.random.default_rng(seed)

    group_to_split: dict[int, str] = {}
    train_ratio = 1.0 - val_ratio - test_ratio
    targets = {"train": train_ratio, "val": val_ratio, "test": test_ratio}

    for _, cls_groups in groups_df.groupby("maj_label", sort=True):
        perm = rng.permutation(len(cls_groups))
        ordered = cls_groups.iloc[perm]
        total_cls = int(ordered["size"].sum())
        target_counts = {k: v * total_cls for k, v in targets.items()}
        assigned_counts = {"train": 0, "val": 0, "test": 0}

        if len(ordered) >= 3:
            # Seed each split with one group for rare-class coverage when possible.
            seeded = ordered.iloc[:3]
            for split_name, (_, row) in zip(("train", "val", "test"), seeded.iterrows()):
                group_to_split[int(row["group_id"])] = split_name
                assigned_counts[split_name] += int(row["size"])
            remaining = ordered.iloc[3:]
        else:
            remaining = ordered

        for _, row in remaining.iterrows():
            gid = int(row["group_id"])
            sz = int(row["size"])
            # Choose the split most below its target share.
            best_split = max(
                ("train", "val", "test"),
                key=lambda s: target_counts[s] - assigned_counts[s],
            )
            group_to_split[gid] = best_split
            assigned_counts[best_split] += sz

    work["split"] = work["group_id"].map(group_to_split)
    verify_no_leakage(work, min_time_gap_sec=min_time_gap_sec)
    return work


def verify_no_leakage(
    df: pd.DataFrame,
    min_time_gap_sec: float = 2.0,
) -> dict[str, Any]:
    """Verify strictly disjoint IDs and temporal separation across splits.

    Raises:
        ValueError: On any duplicate ``gravityspy_id`` or cross-split trigger
            pair in the same interferometer closer than ``min_time_gap_sec``.
    """
    required = {"gravityspy_id", "ifo", "event_time", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cannot verify leakage; missing columns: {sorted(missing)}")

    split_ids: dict[str, set[str]] = {}
    for split_name, grp in df.groupby("split"):
        split_ids[str(split_name)] = set(grp["gravityspy_id"].astype(str))

    names = sorted(split_ids.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = split_ids[names[i]] & split_ids[names[j]]
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(
                    f"Data leakage detected: gravityspy_id overlap between "
                    f"'{names[i]}' and '{names[j]}': {sample}"
                )

    min_cross_gap = float("inf")
    for ifo, grp in df.groupby("ifo"):
        ordered = grp.sort_values("event_time")
        times = ordered["event_time"].to_numpy(dtype=np.float64)
        splits = ordered["split"].astype(str).to_numpy()
        for k in range(1, len(ordered)):
            if splits[k] != splits[k - 1]:
                gap = float(times[k] - times[k - 1])
                if gap < min_cross_gap:
                    min_cross_gap = gap
                if gap < min_time_gap_sec:
                    raise ValueError(
                        f"Temporal leakage detected in IFO '{ifo}': "
                        f"cross-split gap {gap:.4f}s < {min_time_gap_sec:.4f}s "
                        f"between '{splits[k - 1]}' and '{splits[k]}'."
                    )

    split_counts = {str(k): int(v) for k, v in df["split"].value_counts().sort_index().items()}
    return {
        "passed": True,
        "min_time_gap_sec_required": float(min_time_gap_sec),
        "min_cross_split_gap_sec": None if math.isinf(min_cross_gap) else min_cross_gap,
        "split_counts": split_counts,
        "num_groups": int(df["group_id"].nunique()) if "group_id" in df.columns else None,
    }


class PhysicsSafeAugment:
    """Physically valid augmentations for LIGO Omega-scan spectrograms.

    Allowed transformations preserve time-frequency axis semantics:
      - Short horizontal time shift (<= +/-5% of window)
      - Multiplicative amplitude/gain jitter
      - Additive Gaussian noise floor
      - Narrow frequency and time masking (SpecAugment-style)

    Explicitly FORBIDDEN transformations:
      - Arbitrary rotations (e.g., 90 deg) swap time and frequency axes.
      - Vertical flips invert the logarithmic frequency axis (e.g., turning a
        chirp into an unphysical descending track).
      - Horizontal flips reverse causal time structure (e.g., ringdown vs
        inspiral asymmetry).
    """

    def __init__(
        self,
        time_shift_max_frac: float = 0.05,
        gain_jitter: float = 0.10,
        noise_std: float = 0.02,
        freq_mask_width: int = 6,
        time_mask_width: int = 8,
    ) -> None:
        self.time_shift_max_frac = max(0.0, min(0.15, float(time_shift_max_frac)))
        self.gain_jitter = max(0.0, float(gain_jitter))
        self.noise_std = max(0.0, float(noise_std))
        self.freq_mask_width = max(0, int(freq_mask_width))
        self.time_mask_width = max(0, int(time_mask_width))

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        out = tensor.clone()
        _, height, width = out.shape

        if self.time_shift_max_frac > 0.0:
            max_px = max(1, int(round(width * self.time_shift_max_frac)))
            shift = int(torch.randint(-max_px, max_px + 1, (1,)).item())
            if shift != 0:
                if shift > 0:
                    edge = out[:, :, :1].expand(-1, -1, shift)
                    out = torch.cat([edge, out[:, :, :-shift]], dim=2)
                else:
                    edge = out[:, :, -1:].expand(-1, -1, -shift)
                    out = torch.cat([out[:, :, -shift:], edge], dim=2)

        if self.gain_jitter > 0.0:
            gain = 1.0 + (torch.rand(1).item() * 2.0 - 1.0) * self.gain_jitter
            out = out * gain

        if self.noise_std > 0.0:
            out = out + torch.randn_like(out) * self.noise_std

        if self.freq_mask_width > 0 and height > self.freq_mask_width:
            mw = int(torch.randint(1, self.freq_mask_width + 1, (1,)).item())
            f0 = int(torch.randint(0, height - mw + 1, (1,)).item())
            fill = float(out.median().item())
            out[:, f0 : f0 + mw, :] = fill

        if self.time_mask_width > 0 and width > self.time_mask_width:
            mw = int(torch.randint(1, self.time_mask_width + 1, (1,)).item())
            t0 = int(torch.randint(0, width - mw + 1, (1,)).item())
            fill = float(out.median().item())
            out[:, :, t0 : t0 + mw] = fill

        return out.clamp(0.0, 1.0)


def _generate_synthetic_spectrogram(
    label: str,
    height: int,
    width: int,
    rng: np.random.Generator,
    anomaly_mode: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """Synthesize a deterministic physics-inspired Omega-scan spectrogram."""
    t = np.linspace(-1.0, 1.0, width, dtype=np.float32)
    f = np.linspace(0.0, 1.0, height, dtype=np.float32)  # log-freq proxy (0=low, 1=high)
    tt, ff = np.meshgrid(t, f)

    bg = rng.normal(0.08, 0.03, size=(height, width)).astype(np.float32)
    signal = np.zeros((height, width), dtype=np.float32)

    t0 = float(rng.uniform(-0.12, 0.12))
    amp = float(rng.uniform(0.65, 0.95))
    peak_freq = 128.0
    duration = 0.25
    snr = float(rng.uniform(10.0, 45.0))

    if anomaly_mode:
        # Distinct OOD double-comb high-frequency modulated burst.
        f1, f2 = 0.78, 0.88
        mod = 0.05 * np.sin(2.0 * np.pi * 6.0 * tt)
        signal += amp * np.exp(-((ff - (f1 + mod)) ** 2) / 0.0012)
        signal += 0.9 * amp * np.exp(-((ff - (f2 - mod)) ** 2) / 0.0012)
        signal *= np.exp(-((tt - t0) ** 2) / 0.22)
        peak_freq = float(rng.uniform(1150.0, 1550.0))
        duration = float(rng.uniform(1.4, 2.2))
        snr = float(rng.uniform(55.0, 120.0))
    elif label == "Blip":
        sigma_t = float(rng.uniform(0.04, 0.09))
        f_mid = float(rng.uniform(0.35, 0.6))
        signal = amp * np.exp(-((tt - t0) ** 2) / (2 * sigma_t**2))
        signal *= np.exp(-((ff - f_mid) ** 2) / 0.08)
        peak_freq = float(rng.uniform(90.0, 260.0))
        duration = float(rng.uniform(0.05, 0.18))
    elif label == "Whistle":
        f_min = float(rng.uniform(0.45, 0.65))
        curv = float(rng.uniform(0.7, 1.3))
        curve = f_min + curv * (tt - t0) ** 2
        signal = amp * np.exp(-((ff - curve) ** 2) / 0.004) * np.exp(-((tt - t0) ** 2) / 0.35)
        peak_freq = float(rng.uniform(500.0, 1200.0))
        duration = float(rng.uniform(0.4, 1.2))
    elif label == "Power_Line":
        f_line = float(rng.uniform(0.22, 0.32))
        signal = amp * np.exp(-((ff - f_line) ** 2) / 0.0015)
        peak_freq = 60.0
        duration = float(rng.uniform(1.8, 3.5))
    elif label == "Scattered_Light":
        f_peak = float(rng.uniform(0.18, 0.36))
        arch = f_peak * np.cos(np.clip((tt - t0) * 1.4, -np.pi / 2, np.pi / 2))
        signal = amp * np.exp(-((ff - arch) ** 2) / 0.005)
        peak_freq = float(rng.uniform(25.0, 75.0))
        duration = float(rng.uniform(1.2, 2.8))
    elif label == "Koi_Fish":
        sigma_t = float(rng.uniform(0.05, 0.09))
        core = np.exp(-((tt - t0) ** 2) / (2 * sigma_t**2)) * np.exp(-((ff - 0.45) ** 2) / 0.12)
        fins = 0.7 * np.exp(-((tt - t0) ** 2) / (2 * (sigma_t * 3.0) ** 2)) * np.exp(
            -((ff - 0.12) ** 2) / 0.012
        )
        signal = amp * np.maximum(core, fins)
        peak_freq = float(rng.uniform(45.0, 180.0))
        duration = float(rng.uniform(0.2, 0.6))
    else:  # Chirp
        u = np.clip((tt - (t0 - 0.5)) / 0.85, 0.01, 0.99)
        chirp_f = 0.08 + 0.78 * (u**2.4)
        mask = (tt > t0 - 0.5) & (tt < t0 + 0.35)
        signal = amp * np.exp(-((ff - chirp_f) ** 2) / 0.0035) * mask.astype(np.float32)
        peak_freq = float(rng.uniform(140.0, 320.0))
        duration = float(rng.uniform(0.3, 0.9))

    img = np.clip(bg + signal, 0.0, 1.0)
    return img, {"peak_frequency": peak_freq, "duration": duration, "snr": snr}


def generate_synthetic_manifest(
    samples_per_class: int = 24,
    num_anomalies: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a deterministic synthetic Gravity Spy-like metadata DataFrame."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    base_time = 1134200000.0
    counter = 0

    for label in SYNTHETIC_CLASSES:
        for _ in range(samples_per_class):
            ifo = "H1" if counter % 2 == 0 else "L1"
            event_time = base_time + counter * 12.5 + float(rng.uniform(0.0, 1.0))
            _, phys = _generate_synthetic_spectrogram(label, 64, 64, rng, anomaly_mode=False)
            rows.append(
                {
                    "gravityspy_id": f"SYN{counter:07d}",
                    "label": label,
                    "ifo": ifo,
                    "event_time": event_time,
                    "peak_frequency": phys["peak_frequency"],
                    "duration": phys["duration"],
                    "snr": phys["snr"],
                    "is_synthetic_anomaly": False,
                    "url1": "",
                    "url2": "",
                    "url3": "",
                    "url4": "",
                }
            )
            counter += 1

    # Add synthetic OOD anomaly samples (labeled as rare class placeholder only
    # for split compatibility; flagged explicitly via is_synthetic_anomaly).
    for i in range(num_anomalies):
        ifo = "H1" if i % 2 == 0 else "L1"
        event_time = base_time + counter * 12.5
        _, phys = _generate_synthetic_spectrogram("Chirp", 64, 64, rng, anomaly_mode=True)
        rows.append(
            {
                "gravityspy_id": f"OOD{i:07d}",
                "label": "Whistle",
                "ifo": ifo,
                "event_time": event_time,
                "peak_frequency": phys["peak_frequency"],
                "duration": phys["duration"],
                "snr": phys["snr"],
                "is_synthetic_anomaly": True,
                "url1": "",
                "url2": "",
                "url3": "",
                "url4": "",
            }
        )
        counter += 1

    return pd.DataFrame(rows)


def _load_and_preprocess_png(
    path: Path,
    image_size: tuple[int, int],
    crop_box: tuple[float, float, float, float],
    align_to_hdf5: bool = False,
) -> np.ndarray:
    """Crop plot axes from a Panoptes Omega-scan PNG and return float32 [0,1]."""
    with Image.open(path) as img:
        w, h = img.size
        left = int(round(w * crop_box[0]))
        top = int(round(h * crop_box[1]))
        right = int(round(w * crop_box[2]))
        bottom = int(round(h * crop_box[3]))
        cropped = img.crop((left, top, right, bottom)).convert("L")
        target_h, target_w = image_size
        resized = cropped.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
    if align_to_hdf5:
        arr = (arr - PNG_LUM_LO) / (PNG_LUM_HI - PNG_LUM_LO) * (H5_LUM_HI - H5_LUM_LO) + H5_LUM_LO
        arr = np.clip(arr, 0.0, 1.0)
    return arr


def _download_row_views(
    pos: int,
    gid: str,
    urls: list[tuple[str, str]],
    cache_dir: Path,
    timeout: int,
) -> tuple[int, bool]:
    """Download and verify all requested PNG views for a single Gravity Spy event."""
    for view, url in urls:
        if not url or url.lower() == "nan":
            return pos, False
        dest = resolve_safe_path(cache_dir / f"{gid}_{view}.png", base_dir=cache_dir)
        try:
            download_file(url, dest, expected_md5=None, timeout=timeout)
            with Image.open(dest) as img:
                img.verify()
        except (requests.RequestException, ValueError, OSError, UnidentifiedImageError):
            if dest.exists():
                dest.unlink()
            return pos, False
    return pos, True


def _cache_subset_images(
    df: pd.DataFrame,
    cache_dir: Path,
    views: list[str],
    timeout: int = 20,
    max_workers: int = 8,
) -> pd.DataFrame:
    """Download Panoptes PNG views concurrently while preserving row ordering."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    reset_df = df.reset_index(drop=True)
    valid_mask = [False] * len(reset_df)

    tasks: list[tuple[int, str, list[tuple[str, str]]]] = []
    for pos, row in reset_df.iterrows():
        gid = str(row["gravityspy_id"])
        urls = [(view, str(row.get(view, "")).strip()) for view in views]
        tasks.append((int(pos), gid, urls))

    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = [
            pool.submit(_download_row_views, pos, gid, urls, cache_dir, timeout)
            for pos, gid, urls in tasks
        ]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="Caching Gravity Spy PNGs"):
            pos, ok = fut.result()
            valid_mask[pos] = ok

    kept = reset_df.loc[valid_mask].reset_index(drop=True)
    if kept.empty:
        raise RuntimeError("No Gravity Spy PNG images could be downloaded.")
    return kept


class GravitySpyDataset(Dataset[tuple[torch.Tensor, int, int]]):
    """Unified dataset supporting ``subset_urls``, ``hdf5``, and ``synthetic``."""

    def __init__(
        self,
        df: pd.DataFrame,
        class_to_idx: dict[str, int],
        source: str,
        image_size: tuple[int, int] = (160, 192),
        views: list[str] | None = None,
        crop_box: tuple[float, float, float, float] = (0.1275, 0.1033, 0.84, 0.8967),
        cache_dir: Path | None = None,
        hdf5_path: Path | None = None,
        transform: PhysicsSafeAugment | None = None,
        align_png_to_hdf5: bool = False,
        preload_hdf5: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True).copy()
        self.class_to_idx = class_to_idx
        self.source = source
        self.image_size = image_size
        self.views = views or ["url2"]
        self.crop_box = crop_box
        self.cache_dir = resolve_safe_path(cache_dir) if cache_dir is not None else None
        self.hdf5_path = resolve_safe_path(hdf5_path) if hdf5_path is not None else None
        self.transform = transform
        self.align_png_to_hdf5 = bool(align_png_to_hdf5)

        self._h5_handle: h5py.File | None = None
        self._ram_cache: np.ndarray | None = None
        if self.source == "hdf5" and preload_hdf5 and len(self.df) > 0:
            self._ram_cache = self._build_hdf5_ram_cache()

    def _read_single_h5_view(self, h5: h5py.File, row: pd.Series, suffix: str) -> np.ndarray:
        gid = str(row["gravityspy_id"])
        label = str(row["label"])
        sample_type = str(row.get("sample_type", "train"))
        key = f"{label}/{sample_type}/{gid}/{suffix}"
        if key not in h5:
            alt_key = None
            for st in ("train", "validation", "test"):
                cand = f"{label}/{st}/{gid}/{suffix}"
                if cand in h5:
                    alt_key = cand
                    break
            if alt_key is None:
                raise KeyError(f"Key '{key}' not found in {self.hdf5_path}")
            key = alt_key

        raw = np.asarray(h5[key], dtype=np.float32)
        if raw.ndim == 3:
            if raw.shape[0] == 1:
                raw = raw[0]
            elif raw.shape[0] == 3:
                raw = raw.mean(axis=0)
            else:
                raw = raw.mean(axis=-1)
        if raw.max() > 1.0:
            raw = raw / 255.0
        h, w = self.image_size
        pil = Image.fromarray((np.clip(raw, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
        resized = pil.resize((w, h), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)

    def _build_hdf5_ram_cache(self) -> np.ndarray:
        if self.hdf5_path is None or not self.hdf5_path.is_file():
            raise FileNotFoundError(f"HDF5 file not found: {self.hdf5_path}")
        view_map = {"url1": "0.5.png", "url2": "1.0.png", "url3": "2.0.png", "url4": "4.0.png"}
        suffixes = [view_map.get(v, "1.0.png") for v in self.views]
        n = len(self.df)
        c = len(suffixes)
        h, w = self.image_size
        buf = np.empty((n, c, h, w), dtype=np.uint8)
        with h5py.File(self.hdf5_path, "r") as h5:
            for i in tqdm(range(n), desc=f"Preloading HDF5 ({n})", leave=False):
                row = self.df.iloc[i]
                for ci, suf in enumerate(suffixes):
                    buf[i, ci] = self._read_single_h5_view(h5, row, suf)
        return buf

    def __len__(self) -> int:
        return len(self.df)

    def _get_h5(self) -> h5py.File:
        if self._h5_handle is None:
            if self.hdf5_path is None or not self.hdf5_path.is_file():
                raise FileNotFoundError(f"HDF5 file not found: {self.hdf5_path}")
            self._h5_handle = h5py.File(self.hdf5_path, "r")
        return self._h5_handle

    def _load_image_tensor(self, row: pd.Series, idx: int) -> torch.Tensor:
        h, w = self.image_size
        if self.source == "synthetic":
            gid = str(row["gravityspy_id"])
            seed = int(hashlib.blake2b(gid.encode("utf-8"), digest_size=4).hexdigest(), 16)
            rng = np.random.default_rng(seed)
            is_anom = bool(row.get("is_synthetic_anomaly", False))
            channels = [
                _generate_synthetic_spectrogram(
                    str(row["label"]), h, w, rng, anomaly_mode=is_anom
                )[0]
                for _ in self.views
            ]
            arr = np.stack(channels, axis=0)
            return torch.from_numpy(arr)

        if self.source == "subset_urls":
            if self.cache_dir is None:
                raise ValueError("cache_dir is required for source='subset_urls'.")
            gid = str(row["gravityspy_id"])
            channels = []
            for view in self.views:
                path = resolve_safe_path(
                    self.cache_dir / f"{gid}_{view}.png", base_dir=self.cache_dir
                )
                channels.append(
                    _load_and_preprocess_png(
                        path,
                        self.image_size,
                        self.crop_box,
                        align_to_hdf5=self.align_png_to_hdf5,
                    )
                )
            return torch.from_numpy(np.stack(channels, axis=0))

        if self.source == "hdf5":
            if self._ram_cache is not None:
                arr = self._ram_cache[idx].astype(np.float32) / 255.0
                return torch.from_numpy(arr)
            h5 = self._get_h5()
            view_map = {"url1": "0.5.png", "url2": "1.0.png", "url3": "2.0.png", "url4": "4.0.png"}
            channels = [
                self._read_single_h5_view(h5, row, view_map.get(v, "1.0.png")).astype(np.float32)
                / 255.0
                for v in self.views
            ]
            return torch.from_numpy(np.stack(channels, axis=0))

        raise ValueError(f"Unsupported data source: '{self.source}'.")

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, int]:
        row = self.df.iloc[idx]
        tensor = self._load_image_tensor(row, idx)
        if self.transform is not None:
            tensor = self.transform(tensor)
        label_str = str(row["label"])
        label_idx = self.class_to_idx.get(label_str, -1)
        row_id = int(row.get("manifest_idx", idx))
        return tensor, label_idx, row_id

    def __del__(self) -> None:
        if self._h5_handle is not None:
            try:
                self._h5_handle.close()
            except OSError:
                pass


def compute_class_weights(labels: list[int], num_classes: int) -> torch.Tensor:
    """Compute inverse-frequency normalized class weights for Focal Loss."""
    counts = np.bincount(np.asarray(labels, dtype=np.int64), minlength=num_classes).astype(
        np.float32
    )
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (num_classes * counts)
    weights = weights / weights.mean()
    return torch.from_numpy(weights.astype(np.float32))


def prepare_dataloaders(
    cfg: dict[str, Any],
    source_override: str | None = None,
) -> DataBundle:
    """Build train/val/test DataLoaders and manifest with verified anti-leakage."""
    seed = int(cfg["experiment"].get("seed", 42))
    seed_everything(seed)

    data_cfg = cfg["data"]
    paths_cfg = cfg["paths"]
    source = (source_override or str(data_cfg.get("source", "subset_urls"))).strip()
    data_dir = resolve_safe_path(paths_cfg["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)

    image_size_list = data_cfg.get("image_size", [160, 192])
    image_size = (int(image_size_list[0]), int(image_size_list[1]))
    views = list(data_cfg.get("views", ["url2"]))
    crop_box_raw = data_cfg.get("crop_box", [0.1275, 0.1033, 0.84, 0.8967])
    crop_box = (
        float(crop_box_raw[0]),
        float(crop_box_raw[1]),
        float(crop_box_raw[2]),
        float(crop_box_raw[3]),
    )
    min_time_gap_sec = float(data_cfg.get("min_time_gap_sec", 2.0))
    val_ratio = float(data_cfg.get("val_ratio", 0.15))
    test_ratio = float(data_cfg.get("test_ratio", 0.15))

    cache_dir = data_dir / "png_cache"
    hdf5_path = data_dir / "trainingsetv1d1.h5"

    if source == "synthetic":
        per_cls = int(data_cfg.get("max_samples_per_class", 24) or 24)
        per_cls = min(per_cls, 40)
        raw_df = generate_synthetic_manifest(
            samples_per_class=per_cls,
            num_anomalies=8,
            seed=seed,
        )
    else:
        full_df = load_or_download_metadata(
            data_dir=data_dir,
            record_id=int(data_cfg.get("zenodo_record_id", ZENODO_RECORD_ID)),
        )
        raw_df = select_stratified_subset(
            full_df,
            max_samples_per_class=data_cfg.get("max_samples_per_class"),
            min_samples_per_class=int(data_cfg.get("min_samples_per_class", 10)),
            seed=seed,
        )
        if source == "subset_urls":
            raw_df = _cache_subset_images(raw_df, cache_dir=cache_dir, views=views)
        elif source == "hdf5":
            download_file(HDF5_URL, hdf5_path, expected_md5=HDF5_MD5, timeout=180)
        else:
            raise ValueError(f"Unknown data source '{source}'.")

    manifest_df = build_leakage_free_splits(
        raw_df,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        min_time_gap_sec=min_time_gap_sec,
        seed=seed,
    )
    manifest_df["manifest_idx"] = np.arange(len(manifest_df), dtype=np.int64)
    leakage_report = verify_no_leakage(manifest_df, min_time_gap_sec=min_time_gap_sec)

    class_names = sorted(manifest_df["label"].astype(str).unique().tolist())
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    aug_cfg = data_cfg.get("augment", {})
    train_transform: PhysicsSafeAugment | None = None
    if bool(aug_cfg.get("enabled", True)):
        train_transform = PhysicsSafeAugment(
            time_shift_max_frac=float(aug_cfg.get("time_shift_max_frac", 0.05)),
            gain_jitter=float(aug_cfg.get("gain_jitter", 0.10)),
            noise_std=float(aug_cfg.get("noise_std", 0.02)),
            freq_mask_width=int(aug_cfg.get("freq_mask_width", 6)),
            time_mask_width=int(aug_cfg.get("time_mask_width", 8)),
        )

    train_df = manifest_df[manifest_df["split"] == "train"].reset_index(drop=True)
    val_df = manifest_df[manifest_df["split"] == "val"].reset_index(drop=True)
    test_df = manifest_df[manifest_df["split"] == "test"].reset_index(drop=True)

    train_ds = GravitySpyDataset(
        train_df,
        class_to_idx,
        source=source,
        image_size=image_size,
        views=views,
        crop_box=crop_box,
        cache_dir=cache_dir,
        hdf5_path=hdf5_path,
        transform=train_transform,
    )
    val_ds = GravitySpyDataset(
        val_df,
        class_to_idx,
        source=source,
        image_size=image_size,
        views=views,
        crop_box=crop_box,
        cache_dir=cache_dir,
        hdf5_path=hdf5_path,
        transform=None,
    )
    test_ds = GravitySpyDataset(
        test_df,
        class_to_idx,
        source=source,
        image_size=image_size,
        views=views,
        crop_box=crop_box,
        cache_dir=cache_dir,
        hdf5_path=hdf5_path,
        transform=None,
    )

    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 4)) if source != "hdf5" else 0
    pin_memory = bool(data_cfg.get("pin_memory", True)) and torch.cuda.is_available()

    train_labels = [class_to_idx[str(lbl)] for lbl in train_df["label"]]
    weights = compute_class_weights(train_labels, num_classes=len(class_names))

    manifest_out = data_dir / f"manifest_{source}.csv"
    manifest_df.to_csv(manifest_out, index=False)

    return DataBundle(
        train_loader=DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        val_loader=DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        test_loader=DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        class_names=class_names,
        manifest_df=manifest_df,
        class_weights=weights,
        leakage_report=leakage_report,
        source=source,
    )


def prepare_o3b_probe_loader(
    cfg: dict[str, Any],
    known_class_names: list[str],
    max_samples: int = 360,
    seed: int = 42,
    align_to_hdf5: bool = True,
) -> tuple[DataLoader[tuple[torch.Tensor, int, int]], pd.DataFrame]:
    """Download/cache a real LIGO H1 O3b probe set containing unseen O3 classes."""
    data_cfg = cfg["data"]
    data_dir = resolve_safe_path(cfg["paths"]["data_dir"])
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "H1_O3b.csv"
    download_file(O3B_H1_CSV_URL, csv_path, expected_md5=None, timeout=300)

    views = list(data_cfg.get("views", ["url2"]))
    usecols = [
        "gravityspy_id",
        "ifo",
        "event_time",
        "duration",
        "peak_frequency",
        "snr",
        "q_value",
        "ml_label",
        "ml_confidence",
    ] + [v for v in views if v not in {"gravityspy_id"}]
    raw = pd.read_csv(csv_path, usecols=usecols)
    raw = raw.dropna(subset=["gravityspy_id", "ml_label", "ml_confidence"] + views).copy()
    raw["gravityspy_id"] = raw["gravityspy_id"].astype(str)
    raw["ml_label"] = raw["ml_label"].astype(str)
    raw["label"] = raw["ml_label"]
    raw = raw.drop_duplicates(subset=["gravityspy_id"]).reset_index(drop=True)

    known_set = set(known_class_names)
    rng = np.random.default_rng(seed)

    # Target composition: known O1/O2 classes + unseen O3 classes + low-confidence events.
    n_known = int(round(max_samples * 0.34))
    n_fast = int(round(max_samples * 0.25))
    n_blf = int(round(max_samples * 0.25))
    n_lowconf = max(0, max_samples - n_known - n_fast - n_blf)

    parts: list[pd.DataFrame] = []

    known_pool = raw[raw["ml_label"].isin(known_set) & (raw["ml_confidence"] >= 0.9)]
    if len(known_pool) > 0:
        per_cls = max(1, n_known // max(1, min(10, known_pool["ml_label"].nunique())))
        chosen_known: list[pd.DataFrame] = []
        for _, grp in known_pool.groupby("ml_label", sort=True):
            k = min(len(grp), per_cls)
            idx = rng.choice(grp.index.to_numpy(), size=k, replace=False)
            chosen_known.append(grp.loc[idx])
        kp = pd.concat(chosen_known, axis=0)
        if len(kp) > n_known:
            kp = kp.sample(n=n_known, random_state=seed)
        kp = kp.copy()
        kp["o3_group"] = "known_o1o2_class"
        parts.append(kp)

    for unseen_lbl, target_n in (("Fast_Scattering", n_fast), ("Blip_Low_Frequency", n_blf)):
        pool = raw[(raw["ml_label"] == unseen_lbl) & (raw["ml_confidence"] >= 0.85)]
        if len(pool) > 0:
            k = min(len(pool), target_n)
            idx = rng.choice(pool.index.to_numpy(), size=k, replace=False)
            sub = pool.loc[idx].copy()
            sub["o3_group"] = f"unseen_{unseen_lbl}"
            parts.append(sub)

    used_ids = set(pd.concat(parts, axis=0)["gravityspy_id"]) if parts else set()
    low_pool = raw[(raw["ml_confidence"] < 0.5) & (~raw["gravityspy_id"].isin(used_ids))]
    if len(low_pool) > 0 and n_lowconf > 0:
        k = min(len(low_pool), n_lowconf)
        idx = rng.choice(low_pool.index.to_numpy(), size=k, replace=False)
        sub_low = low_pool.loc[idx].copy()
        sub_low["o3_group"] = "low_conf_ambiguous"
        parts.append(sub_low)

    probe_df = pd.concat(parts, axis=0).drop_duplicates(subset=["gravityspy_id"]).reset_index(drop=True)
    probe_df["is_unseen_o3_class"] = ~probe_df["ml_label"].isin(known_set)

    o3_cache = data_dir / "o3b_png_cache"
    probe_df = _cache_subset_images(probe_df, cache_dir=o3_cache, views=views, max_workers=16)
    probe_df["manifest_idx"] = np.arange(len(probe_df), dtype=np.int64)
    probe_df.to_csv(data_dir / "manifest_o3b_probe.csv", index=False)

    image_size_list = data_cfg.get("image_size", [160, 192])
    image_size = (int(image_size_list[0]), int(image_size_list[1]))
    crop_box_raw = data_cfg.get("crop_box", [0.1275, 0.1033, 0.84, 0.8967])
    crop_box = (
        float(crop_box_raw[0]),
        float(crop_box_raw[1]),
        float(crop_box_raw[2]),
        float(crop_box_raw[3]),
    )
    class_to_idx = {name: i for i, name in enumerate(known_class_names)}
    ds = GravitySpyDataset(
        probe_df,
        class_to_idx=class_to_idx,
        source="subset_urls",
        image_size=image_size,
        views=views,
        crop_box=crop_box,
        cache_dir=o3_cache,
        transform=None,
        align_png_to_hdf5=align_to_hdf5,
    )
    loader = DataLoader(
        ds,
        batch_size=int(data_cfg.get("batch_size", 64)),
        shuffle=False,
        num_workers=int(data_cfg.get("num_workers", 4)),
        pin_memory=torch.cuda.is_available(),
    )
    return loader, probe_df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare and verify Gravity Spy dataset.")
    parser.add_argument("--config", required=True, help="Path to YAML config file.")
    parser.add_argument(
        "--source",
        choices=["subset_urls", "hdf5", "synthetic"],
        default=None,
        help="Optional override for data.source.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = load_config(args.config)
    bundle = prepare_dataloaders(cfg, source_override=args.source)
    print(f"Source: {bundle.source}")
    print(f"Classes ({len(bundle.class_names)}): {bundle.class_names}")
    print(f"Leakage report: {bundle.leakage_report}")
    batch_x, batch_y, _ = next(iter(bundle.train_loader))
    print(f"Sample batch: x={tuple(batch_x.shape)} dtype={batch_x.dtype} y={tuple(batch_y.shape)}")


if __name__ == "__main__":
    main()
