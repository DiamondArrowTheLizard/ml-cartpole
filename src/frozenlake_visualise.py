import argparse
import time

from frozenlake_dqn import load_policy, make_env

from frozenlake_paths import VIDEO_DIR, ensure_dirs, existing_tags, parse_tag, run_tag

ACTION_NAMES = {0: "←", 1: "↓", 2: "→", 3: "↑"}


def _run_episode(
    env, policy, seed: int = 0, sleep: float = 0.0, log: bool = True
) -> tuple[float, int]:
    """Play one greedy episode; print the board if log=True."""
    state, _ = env.reset(seed=seed)
    total, steps, done = 0.0, 0, False
    if log:
        print(env.render())
    while not done:
        action = int(
            policy(__import__("torch").tensor([state], dtype=__import__("torch").long))
            .argmax(dim=1)
            .item()
        )
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total += reward
        steps += 1
        if log:
            print(env.render())
            print(f"  action={ACTION_NAMES[action]} reward={reward}")
        if sleep > 0:
            time.sleep(sleep)
    return total, steps


def play_text(tag: str, map_size: str, slippery: bool, episodes: int, delay: float):
    """Text rollout using render_mode='ansi'."""
    from frozenlake_paths import DATA_DIR

    policy = load_policy(DATA_DIR / f"policy_{tag}.pt", map_size=map_size)
    env = make_env(map_size, slippery, render_mode="ansi")
    for ep in range(episodes):
        total, steps = _run_episode(env, policy, seed=ep, sleep=delay)
        print(f"=== episode {ep}: steps={steps} return={total} ===\n")
    env.close()


def play_human(tag: str, map_size: str, slippery: bool, episodes: int):
    """pygame window (requires display and pygame installed)."""
    from frozenlake_paths import DATA_DIR

    policy = load_policy(DATA_DIR / f"policy_{tag}.pt", map_size=map_size)
    env = make_env(map_size, slippery, render_mode="human")
    for ep in range(episodes):
        total, steps = _run_episode(env, policy, seed=ep, log=False)
        print(f"[human] ep={ep} steps={steps} return={total}")
    env.close()


def play_video(tag: str, map_size: str, slippery: bool, episodes: int):
    """Record episodes to data/FrozenLake/videos/<tag>-*.mp4 (headless-friendly)."""
    from gymnasium.wrappers import RecordVideo

    from frozenlake_paths import DATA_DIR

    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    policy = load_policy(DATA_DIR / f"policy_{tag}.pt", map_size=map_size)
    env = make_env(map_size, slippery, render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_folder=str(VIDEO_DIR),
        name_prefix=tag,
        episode_trigger=lambda ep: ep < episodes,
    )
    for ep in range(episodes):
        total, steps = _run_episode(env, policy, seed=ep, log=False)
        print(f"[video] ep={ep} steps={steps} return={total}")
    env.close()


def visualize(tag: str, mode: str, episodes: int, delay: float) -> None:
    map_size, _, slippery = parse_tag(tag)
    if mode == "text":
        play_text(tag, map_size, slippery, episodes, delay)
    elif mode == "human":
        play_human(tag, map_size, slippery, episodes)
    else:
        play_video(tag, map_size, slippery, episodes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--map", choices=["4x4", "8x8"], default="4x4")
    p.add_argument("--slippery", action="store_true")
    p.add_argument("--all", action="store_true", help="Visualize every policy on disk")
    p.add_argument("--mode", choices=["text", "human", "video"], default="text")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument(
        "--delay", type=float, default=0.3, help="Seconds between steps in text mode"
    )
    args = p.parse_args()

    ensure_dirs()

    if args.all:
        tags = existing_tags()
        if not tags:
            raise SystemExit("No policies found. Run frozenlake_experiment.py first.")
    elif args.lr is not None:
        tags = [run_tag(args.map, args.lr, args.slippery)]
    else:
        raise SystemExit(
            "Provide --lr <float> or --all. "
            "Example: --lr 0.001 --mode text --episodes 3"
        )

    for tag in tags:
        print(f"\n########## {tag} ##########")
        visualize(tag, args.mode, args.episodes, args.delay)


if __name__ == "__main__":
    main()
