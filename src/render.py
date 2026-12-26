"""Offline 1080x1920 @ 60fps telemetry renderer using FFmpeg (h264_nvenc).

Reads lightweight snapshots exported by ``src/train.py`` (never imported from
``train.py``) and produces a 3-band vertical video ready for Shorts/TikTok.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec
from scipy.linalg import orthogonal_procrustes
from sklearn.decomposition import PCA

from src.config import resolve_safe_path

BG_COLOR = "#0B0F19"
PANEL_COLOR = "#131A2B"
GRID_COLOR = "#25304A"
TEXT_COLOR = "#E6EDF7"
MUTED_COLOR = "#8FA0BF"
ACCENT_CYAN = "#22D3EE"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
ACCENT_GREEN = "#10B981"


def _probe_codec(preferred: str = "h264_nvenc", fallback: str = "libx264") -> str:
    """Test whether the preferred FFmpeg video encoder works on this host."""
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=256x256:d=0.1",
        "-c:v",
        preferred,
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=10,
        )
        if proc.returncode == 0:
            return preferred
    except (OSError, subprocess.TimeoutExpired):
        pass
    return fallback


def _project_2d(embeddings: np.ndarray) -> np.ndarray:
    """Fast deterministic 2D projection for snapshot embeddings."""
    arr = np.nan_to_num(np.asarray(embeddings, dtype=np.float32))
    if arr.shape[1] == 2:
        return arr
    if len(arr) < 3:
        out = np.zeros((len(arr), 2), dtype=np.float32)
        out[:, : min(2, arr.shape[1])] = arr[:, : min(2, arr.shape[1])]
        return out
    pca = PCA(n_components=2, random_state=42)
    return pca.fit_transform(arr).astype(np.float32)


def _normalize_2d(pts: np.ndarray) -> np.ndarray:
    lo = pts.min(axis=0, keepdims=True)
    hi = pts.max(axis=0, keepdims=True)
    span = np.where((hi - lo) > 1e-6, hi - lo, 1.0)
    return (pts - lo) / span * 2.0 - 1.0


def _align_procrustes(ref: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Align ``target`` 2D coordinates to ``ref`` to prevent PCA axis flips."""
    if ref.shape != target.shape or len(ref) < 3:
        return target
    ref_c = ref - ref.mean(axis=0, keepdims=True)
    tgt_c = target - target.mean(axis=0, keepdims=True)
    rot, _ = orthogonal_procrustes(tgt_c, ref_c)
    return _normalize_2d((tgt_c @ rot).astype(np.float32))


def render_telemetry_video(
    snapshots_dir: str | Path,
    output_path: str | Path,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    seconds_per_epoch: float = 1.2,
    preferred_codec: str = "h264_nvenc",
    fallback_codec: str = "libx264",
    bitrate: str = "8M",
    anomaly_embeddings_path: str | Path | None = None,
) -> dict[str, Any]:
    """Render a 3-band scientific telemetry MP4 from exported epoch snapshots."""
    snap_dir = resolve_safe_path(snapshots_dir)
    out_file = resolve_safe_path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    history_file = snap_dir / "history.json"
    if not history_file.is_file():
        raise FileNotFoundError(f"history.json not found in {snap_dir}")
    with history_file.open("r", encoding="utf-8") as handle:
        summary = json.load(handle)

    history: list[dict[str, Any]] = summary.get("history", [])
    class_names: list[str] = summary.get("class_names", ["Class_0"])
    task: str = str(summary.get("task", "supervised"))

    snap_files = sorted(snap_dir.glob("epoch_*.npz"))
    if not snap_files:
        raise FileNotFoundError(f"No epoch_*.npz snapshots found in {snap_dir}")

    snaps: list[dict[str, np.ndarray]] = []
    coords_list: list[np.ndarray] = []
    for path in snap_files:
        with np.load(path, allow_pickle=False) as data:
            item = {k: data[k].copy() for k in data.files}
        snaps.append(item)
        proj = _normalize_2d(_project_2d(item["embeddings"]))
        if coords_list:
            proj = _align_procrustes(coords_list[-1], proj)
        coords_list.append(proj)

    # Optional final UMAP projection from anomaly.py.
    if anomaly_embeddings_path is not None:
        anom_path = resolve_safe_path(anomaly_embeddings_path)
        if anom_path.is_file():
            with np.load(anom_path, allow_pickle=False) as adata:
                if "umap_2d" in adata.files and len(adata["umap_2d"]) == len(coords_list[-1]):
                    coords_list[-1] = _align_procrustes(
                        coords_list[-1], _normalize_2d(adata["umap_2d"])
                    )

    codec = _probe_codec(preferred_codec, fallback_codec)
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor=BG_COLOR)
    gs = GridSpec(
        3,
        1,
        height_ratios=[1.15, 1.35, 0.72],
        hspace=0.22,
        left=0.07,
        right=0.95,
        top=0.90,
        bottom=0.05,
    )

    ax_umap = fig.add_subplot(gs[0])
    gs_mid = gs[1].subgridspec(2, 1, height_ratios=[1.55, 0.85], hspace=0.28)
    first_img = snaps[0]["sample_image"]
    is_quad_view = first_img.ndim == 3 and first_img.shape[0] == 4
    if is_quad_view:
        gs_spec = gs_mid[0].subgridspec(2, 2, wspace=0.06, hspace=0.20)
        ax_spec_list = [fig.add_subplot(gs_spec[r, c]) for r in range(2) for c in range(2)]
        ax_spec = ax_spec_list[0]
    else:
        ax_spec = fig.add_subplot(gs_mid[0])
        ax_spec_list = [ax_spec]
    ax_bars = fig.add_subplot(gs_mid[1])
    ax_curve = fig.add_subplot(gs[2])

    frames_per_epoch = max(1, int(round(fps * seconds_per_epoch)))
    total_epochs = len(snaps)
    total_frames = max(1, total_epochs * frames_per_epoch)

    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{width}x{height}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        bitrate,
        "-movflags",
        "+faststart",
        str(out_file),
    ]

    cmap = plt.get_cmap("tab10")
    epochs_axis = [int(h.get("epoch", i + 1)) for i, h in enumerate(history)]
    curve_key = "pr_auc" if task == "supervised" else "recon_loss"
    curve_label = "PR-AUC (Val)" if task == "supervised" else "Recon Loss (Val)"
    curve_vals = [float(h.get(curve_key, h.get("val_loss", 0.0))) for h in history]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        shell=False,
    )
    assert proc.stdin is not None

    try:
        for e_idx in range(total_epochs):
            curr = snaps[e_idx]
            nxt = snaps[min(e_idx + 1, total_epochs - 1)]
            pts_a = coords_list[e_idx]
            pts_b = coords_list[min(e_idx + 1, total_epochs - 1)]
            same_len = len(pts_a) == len(pts_b)

            rec = history[min(e_idx, len(history) - 1)]
            targets = curr["targets"]
            scores = curr["anomaly_scores"]
            img = curr["sample_image"]
            sample_attn = curr.get("sample_attn_weights")

            max_score = float(np.max(scores)) if len(scores) else 0.0
            is_anom = max_score > (0.65 if task == "supervised" else 2.5)
            probs = curr.get("probs")
            top_arr = curr.get("top_anomaly_idx")
            if probs is not None and len(probs):
                if top_arr is not None and len(top_arr) and 0 <= int(top_arr[0]) < len(probs):
                    top_idx = int(top_arr[0])
                else:
                    top_idx = int(np.argmax(scores)) if len(scores) == len(probs) else 0
                bar_vals = probs[top_idx]
            else:
                bar_vals = np.ones(len(class_names), dtype=np.float32) / max(1, len(class_names))
                top_idx = int(np.argmax(scores)) if len(scores) else 0

            for f_idx in range(frames_per_epoch):
                alpha = f_idx / float(max(1, frames_per_epoch - 1)) if same_len else 0.0
                pts = (1.0 - alpha) * pts_a + alpha * pts_b

                # Clear axes & redraw 3-band telemetry dashboard.
                for ax in (ax_umap, *ax_spec_list, ax_bars, ax_curve):
                    ax.clear()
                    ax.set_facecolor(PANEL_COLOR)
                    for spine in ax.spines.values():
                        spine.set_color(GRID_COLOR)

                # Header telemetry strip.
                fig.texts.clear()
                fig.text(
                    0.07,
                    0.962,
                    "GRAVITY SPY  |  OMEGA-SCAN ANOMALY TELEMETRY",
                    color=ACCENT_CYAN,
                    fontsize=18,
                    fontweight="bold",
                )
                kpi_line = (
                    f"ÉPOCA {int(rec.get('epoch', e_idx + 1)):02d}/{total_epochs:02d}   "
                    f"PR-AUC {float(rec.get('pr_auc', 0.0)):.3f}   "
                    f"LOSS {float(rec.get('val_loss', 0.0)):.4f}   "
                    f"OUTLIERS {int(rec.get('outlier_count', 0))}   "
                    f"LR {float(rec.get('lr', 0.0)):.1e}"
                )
                fig.text(0.07, 0.928, kpi_line, color=TEXT_COLOR, fontsize=13, family="monospace")

                # Top band: 2D latent projection.
                colors = [cmap(int(t) % 10) for t in targets]
                ax_umap.scatter(pts[:, 0], pts[:, 1], c=colors, s=36, alpha=0.88, edgecolors="none")
                anom_mask = scores > (0.65 if task == "supervised" else 2.5)
                if np.any(anom_mask):
                    ax_umap.scatter(
                        pts[anom_mask, 0],
                        pts[anom_mask, 1],
                        s=110,
                        facecolors="none",
                        edgecolors=ACCENT_RED,
                        linewidths=1.8,
                        label="OOD / Anomalia",
                    )
                    ax_umap.legend(
                        loc="upper right",
                        facecolor=BG_COLOR,
                        edgecolor=ACCENT_RED,
                        labelcolor=TEXT_COLOR,
                        fontsize=10,
                    )
                ax_umap.set_xlim(-1.2, 1.2)
                ax_umap.set_ylim(-1.2, 1.2)
                ax_umap.set_title("ESPAÇO LATENTE 2D (EVOLUÇÃO)", color=TEXT_COLOR, fontsize=13, pad=10)
                ax_umap.tick_params(colors=MUTED_COLOR, labelsize=9)
                ax_umap.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.6)

                # Center band (upper): Omega-scan spectrogram (1-view or 2x2 quad-view).
                view_labels = ("0.5 s", "1.0 s", "2.0 s", "4.0 s")
                if is_quad_view and img.ndim == 3 and img.shape[0] == 4:
                    for vi, sax in enumerate(ax_spec_list):
                        sax.imshow(
                            img[vi], aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=1.0
                        )
                        w_txt = (
                            f"  |  attn={float(sample_attn[vi]) * 100:.0f}%"
                            if sample_attn is not None and len(sample_attn) == 4
                            else ""
                        )
                        sax.set_title(
                            f"JANELA {view_labels[vi]}{w_txt}",
                            color=ACCENT_CYAN if vi == 1 else TEXT_COLOR,
                            fontsize=10.5,
                            pad=3,
                        )
                        sax.set_xticks([])
                        sax.set_yticks([])
                    if is_anom:
                        badge_alpha = 0.88 if (f_idx // 10) % 2 == 0 else 0.55
                        ax_spec_list[1].text(
                            0.97,
                            0.91,
                            "ANOMALIA / ALTA DÚVIDA",
                            transform=ax_spec_list[1].transAxes,
                            ha="right",
                            va="top",
                            color="white",
                            fontsize=9.5,
                            fontweight="bold",
                            bbox={
                                "boxstyle": "round,pad=0.25",
                                "facecolor": ACCENT_RED,
                                "alpha": badge_alpha,
                            },
                        )
                else:
                    single_img = img[0] if img.ndim == 3 else img
                    ax_spec.imshow(
                        single_img, aspect="auto", origin="lower", cmap="inferno", vmin=0.0, vmax=1.0
                    )
                    ax_spec.set_title("ESPECTROGRAMA OMEGA-SCAN", color=TEXT_COLOR, fontsize=13, pad=8)
                    ax_spec.set_xlabel("Tempo (janela normalizada)", color=MUTED_COLOR, fontsize=10)
                    ax_spec.set_ylabel("Freq. (log proxy)", color=MUTED_COLOR, fontsize=10)
                    ax_spec.tick_params(colors=MUTED_COLOR, labelsize=9)
                    if is_anom:
                        badge_alpha = 0.85 if (f_idx // 10) % 2 == 0 else 0.55
                        ax_spec.text(
                            0.98,
                            0.92,
                            "ANOMALIA DETECTADA",
                            transform=ax_spec.transAxes,
                            ha="right",
                            va="top",
                            color="white",
                            fontsize=12,
                            fontweight="bold",
                            bbox={
                                "boxstyle": "round,pad=0.35",
                                "facecolor": ACCENT_RED,
                                "alpha": badge_alpha,
                            },
                        )

                # Center band (lower): class confidence bars.
                n_bars = min(len(class_names), len(bar_vals), 8)
                y_pos = np.arange(n_bars)
                ax_bars.barh(y_pos, bar_vals[:n_bars], color=ACCENT_CYAN, alpha=0.9)
                ax_bars.set_yticks(y_pos)
                ax_bars.set_yticklabels(class_names[:n_bars], color=TEXT_COLOR, fontsize=10)
                ax_bars.invert_yaxis()
                ax_bars.set_xlim(0.0, 1.0)
                ax_bars.set_title("CONFIANÇA POR CLASSE", color=TEXT_COLOR, fontsize=12, pad=6)
                ax_bars.tick_params(colors=MUTED_COLOR, labelsize=9)
                ax_bars.grid(True, axis="x", color=GRID_COLOR, linestyle="--", linewidth=0.5)

                # Bottom band: real-time evolution curve.
                x_vals = epochs_axis[: e_idx + 1]
                y_vals = curve_vals[: e_idx + 1]
                curve_color = ACCENT_GREEN if task == "supervised" else ACCENT_AMBER
                ax_curve.plot(x_vals, y_vals, color=curve_color, linewidth=2.6, marker="o", markersize=5)
                ax_curve.fill_between(x_vals, y_vals, color=curve_color, alpha=0.14)
                ax_curve.set_xlim(1, max(2, total_epochs))
                ax_curve.set_title(curve_label.upper(), color=TEXT_COLOR, fontsize=13, pad=8)
                ax_curve.set_xlabel("Época", color=MUTED_COLOR, fontsize=10)
                ax_curve.tick_params(colors=MUTED_COLOR, labelsize=9)
                ax_curve.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.6)

                fig.canvas.draw()
                rgba = np.asarray(fig.canvas.buffer_rgba())
                rgb = rgba[:, :, :3].tobytes()
                proc.stdin.write(rgb)
    finally:
        plt.close(fig)
        if proc.stdin:
            proc.stdin.close()

    stderr_bytes = proc.stderr.read() if proc.stderr else b""
    ret = proc.wait()
    if ret != 0:
        msg = stderr_bytes.decode("utf-8", errors="replace")[-1000:]
        raise RuntimeError(f"FFmpeg encoding failed (code {ret}): {msg}")

    return {
        "output_path": str(out_file),
        "codec": codec,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": total_frames,
        "size_bytes": int(out_file.stat().st_size),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Render 1080x1920 telemetry MP4 from snapshots.")
    parser.add_argument("--snapshots", required=True, help="Directory with epoch_*.npz and history.json.")
    parser.add_argument("--output", required=True, help="Destination MP4 path.")
    parser.add_argument("--fps", type=int, default=60, help="Output frame rate.")
    parser.add_argument("--seconds-per-epoch", type=float, default=1.2, help="Duration per epoch.")
    parser.add_argument("--codec", default="h264_nvenc", help="Preferred FFmpeg codec.")
    parser.add_argument("--fallback-codec", default="libx264", help="Fallback FFmpeg codec.")
    parser.add_argument("--anomaly-embeddings", default=None, help="Optional anomaly_embeddings.npz.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    info = render_telemetry_video(
        snapshots_dir=args.snapshots,
        output_path=args.output,
        fps=args.fps,
        seconds_per_epoch=args.seconds_per_epoch,
        preferred_codec=args.codec,
        fallback_codec=args.fallback_codec,
        anomaly_embeddings_path=args.anomaly_embeddings,
    )
    print(f"[RENDER] Done: {info}")


if __name__ == "__main__":
    main()
