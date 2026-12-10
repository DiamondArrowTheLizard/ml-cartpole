import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim

from cartpole_paths import DATA_DIR, lr_tag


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


def train(lr, episodes=1000, gamma=0.99, seed=42, log_every=100):
    """Train REINFORCE on CartPole-v1; save weights to data/CartPole/."""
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
            print(f"lr={lr:<6} ep={ep + 1:<5} "
                  f"avg_return={np.mean(history[-log_every:]):.1f}")

    env.close()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), DATA_DIR / f"policy_{lr_tag(lr)}.pt")

    return history, policy