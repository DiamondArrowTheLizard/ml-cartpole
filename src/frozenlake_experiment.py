import argparse
import csv

import matplotlib.pyplot as plt
import numpy as np
import torch

from frozenlake_dqn import train
from frozenlake_paths import DATA_DIR, ensure_dirs, run_tag

DEFAULT_LRS = [1e-3]


def moving_average(x, w: int = 50) -> np.ndarray:
    """Simple moving average of window w (returns raw copy if too short)."""
    if len(x) < w:
        return np.asarray(x, dtype=float)
    return np.convolve(x, np.ones(w) / w, mode="valid")


def save_history(returns: list[float], tag: str) -> None:
    """Persist per-episode returns as .npz and .csv under data/FrozenLake/."""
    episodes = np.arange(1, len(returns) + 1)
    returns_arr = np.asarray(returns, dtype=np.float32)
    np.savez(DATA_DIR / f"{tag}.npz", episodes=episodes, returns=returns_arr)
    with open(DATA_DIR / f"{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["episode", "return"])
        w.writerows(zip(episodes.tolist(), returns_arr.tolist()))


def load_history(tag: str):
    """Return cached returns for a tag, or None."""
    path = DATA_DIR / f"{tag}.npz"
    if not path.exists():
        return None
    return np.load(path)["returns"].tolist()


def plot_comparison(histories: dict[str, list[float]], out_path, title: str) -> None:
    """Plot raw returns + moving average for each experiment tag."""
    plt.figure(figsize=(10, 6))
    for tag, hist in histories.items():
        plt.plot(hist, alpha=0.2)
        plt.plot(moving_average(hist, 50), label=tag)
    plt.xlabel("Episode")
    plt.ylabel("Return (1 = goal reached)")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, nargs="+", default=None,
                   help=f"Learning rates to train (default: {DEFAULT_LRS})")
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--map", choices=["4x4", "8x8"], default="4x4")
    p.add_argument("--slippery", action="store_true",
                   help="Enable stochastic transitions (harder, needs more episodes)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    ensure_dirs()
    lrs = args.lr if args.lr is not None else DEFAULT_LRS
    print(f"DQN on FrozenLake-{args.map} (slippery={args.slippery}) "
          f"| lrs={lrs} | episodes={args.episodes} | seed={args.seed}")

    histories: dict[str, list[float]] = {}
    for lr in lrs:
        tag = run_tag(args.map, lr, args.slippery)
        cached = None if args.overwrite else load_history(tag)
        if cached is not None and len(cached) >= args.episodes:
            print(f"[skip] {tag} cached ({len(cached)} eps); use --overwrite to retrain")
            histories[tag] = cached[:args.episodes]
            continue

        print(f"\n=== Training {tag} ===")
        returns, agent = train(
            lr=lr, episodes=args.episodes, map_size=args.map,
            slippery=args.slippery, seed=args.seed,
        )
        save_history(returns, tag)
        torch.save(agent.q.state_dict(), DATA_DIR / f"policy_{tag}.pt")
        histories[tag] = returns

    if histories:
        out = DATA_DIR / f"frozenlake_{args.map}_slip{int(args.slippery)}.png"
        plot_comparison(
            histories, out,
            f"DQN on FrozenLake-{args.map} (slippery={args.slippery})",
        )

    print(f"\nArtifacts saved to: {DATA_DIR}")


if __name__ == "__main__":
    main()