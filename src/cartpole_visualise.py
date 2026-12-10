import argparse

import gymnasium as gym
import torch

from cartpole_paths import DATA_DIR, VIDEO_DIR, ensure_dirs, existing_lrs, lr_tag
from cartpole_pg_cartpole import PolicyNetwork


def load_policy(lr: float) -> PolicyNetwork:
    """Load saved policy weights for a given learning rate."""
    path = DATA_DIR / f"policy_{lr_tag(lr)}.pt"
    if not path.exists():
        available = existing_lrs()
        hint = f"Available: {available}" if available else "No policies on disk yet."
        raise FileNotFoundError(
            f"No policy for lr={lr} at {path}. {hint}\nRun experiment.py first."
        )

    env = gym.make("CartPole-v1")
    policy = PolicyNetwork(env.observation_space.shape[0], env.action_space.n)
    state = torch.load(path, map_location="cpu")
    policy.load_state_dict(state)
    policy.eval()
    env.close()
    return policy


def run_episode(env, policy, seed=0):
    """Play one greedy episode; return total reward."""
    state, _ = env.reset(seed=seed)
    done, total = False, 0.0
    while not done:
        with torch.no_grad():
            probs = policy(torch.as_tensor(state, dtype=torch.float32))
        action = int(torch.argmax(probs).item())
        state, reward, terminated, truncated, _ = env.step(action)
        total += reward
        done = terminated or truncated
    return total


def play_human(lr: float, episodes: int = 3):
    """Open a live window (requires display)."""
    policy = load_policy(lr)
    env = gym.make("CartPole-v1", render_mode="human")
    for ep in range(episodes):
        total = run_episode(env, policy, seed=ep)
        print(f"[human] lr={lr} ep={ep} return={total:.1f}")
    env.close()


def record_video(lr: float, episodes: int = 3):
    """Record episodes to data/CartPole/videos/lr_<lr>.mp4 (headless-friendly)."""
    from gymnasium.wrappers import RecordVideo

    policy = load_policy(lr)
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(VIDEO_DIR),
        name_prefix=lr_tag(lr),
        episode_trigger=lambda ep: ep < episodes,
    )
    for ep in range(episodes):
        total = run_episode(env, policy, seed=ep)
        print(f"[video] lr={lr} ep={ep} return={total:.1f}")
    env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Learning rate of the policy to visualize",
    )
    parser.add_argument(
        "--all", action="store_true", help="Visualize every lr that has weights on disk"
    )
    parser.add_argument("--mode", choices=["video", "human"], default="video")
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    ensure_dirs()

    if args.all:
        lrs = existing_lrs()
        if not lrs:
            raise SystemExit("No policies found. Run experiment.py first.")
    elif args.lr is not None:
        lrs = [args.lr]
    else:
        raise SystemExit(
            "Provide --lr <float> or --all. "
            "Example: --lr 0.01 --mode human --episodes 25"
        )

    for lr in lrs:
        if args.mode == "video":
            record_video(lr, args.episodes)
        else:
            play_human(lr, args.episodes)


if __name__ == "__main__":
    main()
