"""Safe configuration loading, path validation, and deterministic seeding."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "experiment",
    "paths",
    "data",
    "model",
    "train",
)

ENV_PATH_OVERRIDES: dict[str, str] = {
    "DATA_DIR": "data_dir",
    "ARTIFACT_DIR": "artifact_dir",
    "REPORTS_DIR": "reports_dir",
}


def resolve_safe_path(path: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path and optionally enforce containment inside ``base_dir``.

    Raises:
        ValueError: If ``path`` is empty or escapes ``base_dir``.
    """
    raw = str(path).strip()
    if not raw:
        raise ValueError("Path must not be empty.")
    if "\x00" in raw:
        raise ValueError("Path must not contain null bytes.")

    resolved = Path(raw).expanduser().resolve(strict=False)
    if base_dir is not None:
        base_resolved = Path(base_dir).expanduser().resolve(strict=False)
        try:
            resolved.relative_to(base_resolved)
        except ValueError as exc:
            raise ValueError(
                f"Path '{resolved}' escapes allowed base directory '{base_resolved}'."
            ) from exc
    return resolved


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML config file using ``yaml.safe_load``.

    Applies ``DATA_DIR``, ``ARTIFACT_DIR``, and ``REPORTS_DIR`` environment
    variable overrides when set (enabling seamless Google Colab / Drive runs).
    """
    cfg_path = resolve_safe_path(config_path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")

    with cfg_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)

    if not isinstance(loaded, dict):
        raise ValueError(f"Expected YAML mapping in {cfg_path}, got {type(loaded).__name__}.")

    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in loaded]
    if missing:
        raise ValueError(f"Missing required config sections in {cfg_path}: {missing}")

    paths = loaded.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("Config section 'paths' must be a mapping.")

    for env_var, cfg_key in ENV_PATH_OVERRIDES.items():
        override = os.environ.get(env_var, "").strip()
        if override:
            paths[cfg_key] = str(resolve_safe_path(override))

    return loaded


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible experiments."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
