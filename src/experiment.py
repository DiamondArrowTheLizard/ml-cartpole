from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pg_cartpole import train

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def moving_average(x, w=50):
    """Simple moving average of window w."""
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    learning_rates = [0.01, 0.1, 0.5]
    results = {}

    for lr in learning_rates:
        print(f"\n=== Training with lr={lr} ===")
        hist, _ = train(lr=lr, episodes=1000, seed=42, out_dir=DATA_DIR)
        results[lr] = hist

    plt.figure(figsize=(10, 6))
    for lr, hist in results.items():
        plt.plot(hist, alpha=0.25)
        plt.plot(moving_average(hist, 50), label=f"lr={lr}")
    plt.xlabel("Episode")
    plt.ylabel("Return")
    plt.title("REINFORCE on CartPole-v1: effect of learning rate")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(DATA_DIR / "learning_rate_comparison.png", dpi=120)

    print(f"\nArtifacts saved to: {DATA_DIR}")


if __name__ == "__main__":
    main()