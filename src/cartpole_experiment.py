import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cartpole_paths import DATA_DIR, ensure_dirs, existing_lrs, lr_tag
from cartpole_pg_cartpole import train

DEFAULT_LRS = [0.01, 0.1, 0.5]


def moving_average(x, w=50):
    """Simple moving average of window w."""
    if len(x) < w:
        return np.array(x, dtype=float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


def save_history(history, lr: float) -> None:
    """Persist per-episode returns as .npz and .csv under data/CartPole/."""
    tag = lr_tag(lr)
    episodes = np.arange(1, len(history) + 1)
    returns = np.asarray(history, dtype=np.float32)

    np.savez(DATA_DIR / f"{tag}.npz", episodes=episodes, returns=returns)
    with open(DATA_DIR / f"{tag}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "return"])
        writer.writerows(zip(episodes.tolist(), returns.tolist()))


def load_history(lr: float):
    """Load cached per-episode returns for a learning rate, or None."""
    path = DATA_DIR / f"{lr_tag(lr)}.npz"
    if not path.exists():
        return None
    data = np.load(path)
    return data["returns"].tolist()


def plot_comparison(histories: dict, out_path: Path, title: str) -> None:
    """Plot raw returns + moving average for each lr in histories."""
    plt.figure(figsize=(10, 6))
    for lr, hist in sorted(histories.items()):
        plt.plot(hist, alpha=0.25)
        plt.plot(moving_average(hist, 50), label=f"lr={lr}")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def run_experiment(lrs: list[float], episodes: int, seed: int, overwrite: bool) -> dict:
    """Train (or reuse cached) histories for each lr; return {lr: history}."""
    histories = {}
    for lr in lrs:
        cached = None if overwrite else load_history(lr)
        if cached is not None and len(cached) >= episodes:
            print(f"[skip] lr={lr} cached ({len(cached)} eps)")
            histories[lr] = cached[:episodes]
            continue

        print(f"\n=== Training with lr={lr} ===")
        hist, _ = train(lr=lr, episodes=episodes, seed=seed)
        save_history(hist, lr)
        histories[lr] = hist
    return histories


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, nargs="+", default=None,
                        help="Learning rates to train; default: 0.01 0.1 0.5")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-train even if cached history exists")
    args = parser.parse_args()

    ensure_dirs()
    target_lrs = args.lr if args.lr is not None else DEFAULT_LRS
    print(f"Learning rates: {target_lrs}  |  episodes={args.episodes}  seed={args.seed}")

    fresh = run_experiment(target_lrs, args.episodes, args.seed, args.overwrite)

    if len(fresh) >= 1:
        plot_comparison(fresh, DATA_DIR / "learning_rate_comparison_fresh.png",
                        f"REINFORCE on CartPole-v1 (this run): {sorted(fresh)}")

    all_histories = {}
    for lr in existing_lrs():
        cached = load_history(lr)
        if cached is not None:
            all_histories[lr] = cached
    if len(all_histories) >= 1:
        plot_comparison(all_histories, DATA_DIR / "learning_rate_comparison.png",
                        "REINFORCE on CartPole-v1: all runs on disk")

    print(f"\nArtifacts saved to: {DATA_DIR}")


if __name__ == "__main__":
    main()