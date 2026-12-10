import matplotlib.pyplot as plt
import numpy as np

from pg_cartpole import train


def moving_average(x, w=50):
    """Simple moving average of window w."""
    return np.convolve(x, np.ones(w) / w, mode="valid")


def main():
    learning_rates = [0.01, 0.1, 0.5]
    episodes = 1000
    results = {}

    for lr in learning_rates:
        print(f"\n=== Training with lr={lr} ===")
        results[lr] = train(lr=lr, episodes=episodes, seed=42)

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
    plt.savefig("learning_rate_comparison.png", dpi=120)
    plt.show()


if __name__ == "__main__":
    main()