import csv
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, hidden)
        self.fc2 = nn.Linear(hidden, act_dim)

    def forward(self, x):
        return torch.softmax(self.fc2(torch.relu(self.fc1(x))), dim=-1)


def collect_episode(env, policy):
    log_probs, rewards = [], []
    state, _ = env.reset()
    done = False
    while not done:
        state_t = torch.as_tensor(state, dtype=torch.float32)
        dist = torch.distributions.Categorical(policy(state_t))
        action = dist.sample()
        log_probs.append(dist.log_prob(action))
        state, reward, terminated, truncated, _ = env.step(action.item())
        rewards.append(reward)
        done = terminated or truncated
    return log_probs, rewards, float(sum(rewards))


def compute_returns(rewards, gamma=0.99):
    """Discounted returns G_t for each timestep."""
    returns, R = [], 0.0
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    return returns


def save_history(history, lr, out_dir: Path):
    """Persist per-episode returns as .npz and .csv."""
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = np.arange(1, len(history) + 1)
    returns = np.asarray(history, dtype=np.float32)

    np.savez(out_dir / f"lr_{lr}.npz", episodes=episodes, returns=returns)

    with open(out_dir / f"lr_{lr}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["episode", "return"])
        writer.writerows(zip(episodes.tolist(), returns.tolist()))


def train(lr, episodes=1000, gamma=0.99, seed=42, log_every=100,
          out_dir: Path | None = None):
    """Train REINFORCE on CartPole-v1; persist history & weights if out_dir given."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = gym.make("CartPole-v1")
    policy = PolicyNetwork(env.observation_space.shape[0], env.action_space.n)
    optimizer = optim.Adam(policy.parameters(), lr=lr)

    history = []
    for ep in range(episodes):
        log_probs, rewards, total = collect_episode(env, policy)
        history.append(total)

        returns = torch.tensor(compute_returns(rewards, gamma))
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        loss = torch.stack([-lp * G for lp, G in zip(log_probs, returns)]).sum()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if (ep + 1) % log_every == 0:
            print(f"lr={lr:<5} ep={ep + 1:<5} "
                  f"avg_return={np.mean(history[-log_every:]):.1f}")

    env.close()

    if out_dir is not None:
        save_history(history, lr, out_dir)
        torch.save(policy.state_dict(), out_dir / f"policy_lr_{lr}.pt")

    return history, policy