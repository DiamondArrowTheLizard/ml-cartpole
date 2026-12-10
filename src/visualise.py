import argparse
from pathlib import Path

import gymnasium as gym
import torch
from gymnasium.wrappers import RecordVideo

from pg_cartpole import PolicyNetwork

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
VIDEO_DIR = DATA_DIR / "videos"


def load_policy(lr: float, device="cpu"):
    """Load saved policy weights for a given learning rate."""
    env = gym.make("CartPole-v1")
    policy = PolicyNetwork(env.observation_space.shape[0], env.action_space.n)
    state = torch.load(DATA_DIR / f"policy_lr_{lr}.pt", map_location=device)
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


def record_video(lr: float, episodes: int = 3):
    """Record episodes to data/videos/lr_<lr>.mp4 (headless-friendly)."""
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    policy = load_policy(lr)

    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(VIDEO_DIR),
        name_prefix=f"lr_{lr}",
        episode_trigger=lambda ep: ep < episodes,
    )
    for ep in range(episodes):
        total = run_episode(env, policy, seed=ep)
        print(f"[video] lr={lr} ep={ep} return={total:.1f}")
    env.close()


def play_human(lr: float, episodes: int = 3):
    """Open a live window (requires display)."""
    policy = load_policy(lr)
    env = gym.make("CartPole-v1", render_mode="human")
    for ep in range(episodes):
        total = run_episode(env, policy, seed=ep)
        print(f"[human] lr={lr} ep={ep} return={total:.1f}")
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr", type=float, default=0.1,
                        choices=[0.01, 0.1, 0.5])
    parser.add_argument("--mode", choices=["video", "human"], default="video")
    parser.add_argument("--episodes", type=int, default=3)
    args = parser.parse_args()

    if args.mode == "video":
        record_video(args.lr, args.episodes)
    else:
        play_human(args.lr, args.episodes)