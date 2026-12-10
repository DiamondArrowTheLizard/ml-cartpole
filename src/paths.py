from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "CartPole"
VIDEO_DIR = DATA_DIR / "videos"


def lr_tag(lr: float) -> str:
    """Stable filename token for a learning rate (0.5 and 0.50 -> same)."""
    return f"lr_{float(lr)}"


def ensure_dirs() -> None:
    """Create data directories if missing (idempotent)."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)


def existing_lrs() -> list[float]:
    """Return sorted learning rates that already have policy weights on disk."""
    lrs = []
    for p in DATA_DIR.glob("policy_lr_*.pt"):
        try:
            lrs.append(float(p.stem.replace("policy_lr_", "")))
        except ValueError:
            continue
    return sorted(lrs)
