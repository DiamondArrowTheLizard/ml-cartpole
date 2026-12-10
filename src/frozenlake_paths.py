from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "FrozenLake"
VIDEO_DIR = DATA_DIR / "videos"


def ensure_dirs() -> None:
    """Create data directories if missing (idempotent)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def fmt_lr(lr: float) -> str:
    """Readable lr token: 0.001, 0.0001 (no scientific notation)."""
    return np.format_float_positional(float(lr), trim="-")


def run_tag(map_size: str, lr: float, slippery: bool) -> str:
    """Stable filename token for one experiment configuration."""
    return f"{map_size}_lr{fmt_lr(lr)}_slip{int(bool(slippery))}"


def parse_tag(tag: str) -> tuple[str, float, bool]:
    """Inverse of run_tag for --all mode in visualize.py."""
    map_size, lr_part, slip_part = tag.split("_")
    lr = float(lr_part.replace("lr", ""))
    slippery = slip_part.replace("slip", "") == "1"
    return map_size, lr, slippery


def existing_tags() -> list[str]:
    """Tags that already have policy weights on disk, sorted."""
    return sorted(p.stem.replace("policy_", "") for p in DATA_DIR.glob("policy_*.pt"))