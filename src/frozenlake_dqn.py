import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
from torch import nn, optim


class QNetwork(nn.Module):
    """Tiny MLP: integer state -> Q-values for each action."""

    def __init__(self, n_states: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.n_states = n_states
        self.fc1 = nn.Linear(n_states, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, n_actions)

    def forward(self, state_idx: torch.Tensor) -> torch.Tensor:
        x = nn.functional.one_hot(state_idx, self.n_states).float()
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    """Fixed-capacity FIFO of (s, a, r, s', terminated) transitions."""

    def __init__(self, capacity: int):
        self.buf: deque = deque(maxlen=capacity)

    def push(self, s, a, r, s2, d) -> None:
        self.buf.append((s, a, r, s2, d))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, d = zip(*batch)
        return (
            np.asarray(s, dtype=np.int64),
            np.asarray(a, dtype=np.int64),
            np.asarray(r, dtype=np.float32),
            np.asarray(s2, dtype=np.int64),
            np.asarray(d, dtype=np.float32),
        )

    def __len__(self) -> int:
        return len(self.buf)


class DQNAgent:
    """Vanilla DQN: replay + target network + epsilon-greedy."""

    def __init__(self, n_states: int, n_actions: int, *,
                 lr: float = 1e-3, gamma: float = 0.99,
                 buffer_size: int = 10_000, batch_size: int = 64,
                 target_update_every: int = 200,
                 eps_start: float = 1.0, eps_end: float = 0.05,
                 eps_decay_steps: int = 5_000,
                 grad_clip: float = 10.0,
                 hidden: int = 64, device: str = "cpu", seed: int = 0):
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update_every = target_update_every
        self.eps_start, self.eps_end = eps_start, eps_end
        self.eps_decay_steps = eps_decay_steps
        self.grad_clip = grad_clip
        self.device = device

        random.seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.q = QNetwork(n_states, n_actions, hidden).to(device)
        self.q_target = QNetwork(n_states, n_actions, hidden).to(device)
        self.q_target.load_state_dict(self.q.state_dict())
        self.q_target.eval()
        self.optimizer = optim.Adam(self.q.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.env_steps = 0

    def epsilon(self) -> float:
        frac = min(1.0, self.env_steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state: int, greedy: bool = False) -> int:
        if not greedy and random.random() < self.epsilon():
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.tensor([state], dtype=torch.long, device=self.device)
            return int(self.q(s).argmax(dim=1).item())

    def push(self, s, a, r, s2, terminated: bool) -> None:
        self.buffer.push(s, a, r, s2, float(terminated))

    def on_env_step(self) -> None:
        """Increment step counter and refresh target network periodically."""
        self.env_steps += 1
        if self.env_steps % self.target_update_every == 0:
            self.q_target.load_state_dict(self.q.state_dict())

    def learn(self) -> float | None:
        if len(self.buffer) < self.batch_size:
            return None
        s, a, r, s2, d = self.buffer.sample(self.batch_size)
        s = torch.as_tensor(s, device=self.device)
        a = torch.as_tensor(a, device=self.device)
        r = torch.as_tensor(r, device=self.device)
        s2 = torch.as_tensor(s2, device=self.device)
        d = torch.as_tensor(d, device=self.device)

        q_sa = self.q(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.q_target(s2).max(dim=1).values
            target = r + self.gamma * q_next * (1.0 - d)
        loss = nn.functional.smooth_l1_loss(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), self.grad_clip)
        self.optimizer.step()
        return float(loss.item())


def make_env(map_size: str = "4x4", slippery: bool = False, render_mode=None):
    """Build FrozenLake-v1 or FrozenLake8x8-v1 with given render mode."""
    env_id = "FrozenLake-v1" if map_size == "4x4" else "FrozenLake8x8-v1"
    return gym.make(env_id, is_slippery=slippery, render_mode=render_mode)


def train(lr: float = 1e-3, episodes: int = 2000, *,
          map_size: str = "4x4", slippery: bool = False,
          gamma: float = 0.99, seed: int = 0,
          log_every: int = 200, verbose: bool = True):
    """Train DQN on FrozenLake; return (episode_returns, agent)."""
    env = make_env(map_size, slippery)
    env.reset(seed=seed)
    n_states = env.observation_space.n
    n_actions = env.action_space.n

    agent = DQNAgent(n_states, n_actions, lr=lr, gamma=gamma, seed=seed)

    returns: list[float] = []
    for ep in range(episodes):
        state, _ = env.reset()
        total, steps, done = 0.0, 0, False
        while not done:
            action = agent.act(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            agent.push(state, action, reward, next_state, terminated)
            agent.on_env_step()
            agent.learn()
            total += reward
            state = next_state
            steps += 1
        returns.append(total)

        if verbose and (ep + 1) % log_every == 0:
            window = returns[-log_every:]
            print(f"[{map_size} slip={int(slippery)} lr={lr}] "
                  f"ep={ep + 1:<5} win_rate={np.mean(window):.3f} "
                  f"eps={agent.epsilon():.3f}")

    env.close()
    return returns, agent


def load_policy(path, map_size: str = "4x4", device: str = "cpu") -> QNetwork:
    """Load a trained QNetwork from state_dict on disk."""
    env = make_env(map_size, False)
    n_states, n_actions = env.observation_space.n, env.action_space.n
    env.close()
    net = QNetwork(n_states, n_actions)
    net.load_state_dict(torch.load(path, map_location=device))
    net.to(device).eval()
    return net