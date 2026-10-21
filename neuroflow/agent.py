# neuroflow/agent.py
# ============================================================
# Double DQN with one network SHARED by all four junctions (parameter
# sharing): every junction's experience trains the same network, and
# every junction acts with it using only its own local observation.
# ============================================================

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

# The network is tiny; extra threads only add overhead (and two training
# runs side by side fight over CPU cores), so use a single thread.
torch.set_num_threads(1)

from neuroflow.env import OBS_SIZES, N_ACTIONS


class QNet(nn.Module):
    def __init__(self, obs_size, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_size, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, N_ACTIONS))

    def forward(self, x):
        return self.net(x)


class Replay:
    def __init__(self, capacity=100_000):
        self.buf = deque(maxlen=capacity)

    def add(self, s, a, r, s2, d):
        self.buf.append((s, a, r, s2, d))

    def sample(self, n):
        batch = random.sample(self.buf, n)
        s, a, r, s2, d = zip(*batch)
        return (torch.as_tensor(np.array(s)), torch.as_tensor(a),
                torch.as_tensor(r, dtype=torch.float32), torch.as_tensor(np.array(s2)),
                torch.as_tensor(d, dtype=torch.float32))

    def __len__(self):
        return len(self.buf)


class Agent:
    def __init__(self, lr=1e-3, gamma=0.95, batch=128, tau=0.01, hidden=128, seed=0,
                 obs_mode="basic", delta=5, max_green=None):
        torch.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        self.obs_mode, self.delta, self.hidden, self.max_green = obs_mode, delta, hidden, max_green
        self.q = QNet(OBS_SIZES[obs_mode], hidden)
        self.target = QNet(OBS_SIZES[obs_mode], hidden)
        self.target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma, self.batch, self.tau = gamma, batch, tau
        self.memory = Replay()
        self.loss_fn = nn.SmoothL1Loss()

    @torch.no_grad()
    def greedy(self, obs):
        return int(self.q(torch.as_tensor(obs).unsqueeze(0)).argmax())

    def act(self, obs, epsilon):
        if random.random() < epsilon:
            return random.randrange(N_ACTIONS)
        return self.greedy(obs)

    def learn(self):
        if len(self.memory) < 2000:
            return None
        s, a, r, s2, d = self.memory.sample(self.batch)
        q = self.q(s).gather(1, a.long().unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            best = self.q(s2).argmax(1, keepdim=True)                  # Double DQN:
            q2 = self.target(s2).gather(1, best).squeeze(1)            # online picks, target scores
            target = r + self.gamma * q2 * (1 - d)
        loss = self.loss_fn(q, target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q.parameters(), 10.0)
        self.opt.step()
        with torch.no_grad():                                          # soft target update
            for p, tp in zip(self.q.parameters(), self.target.parameters()):
                tp.mul_(1 - self.tau).add_(self.tau * p)
        return float(loss.detach())

    def set_lr(self, lr):
        for g in self.opt.param_groups:
            g["lr"] = lr

    def save(self, path):
        torch.save({"q": self.q.state_dict(),
                    "cfg": {"obs_mode": self.obs_mode, "delta": self.delta, "hidden": self.hidden,
                            "max_green": self.max_green}}, path)

    @classmethod
    def from_file(cls, path):
        """Load a saved model with the settings it was trained with."""
        ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck.get("cfg", {"obs_mode": "basic", "delta": 5, "hidden": 128})
        a = cls(**cfg)
        a.q.load_state_dict(ck["q"])
        a.target.load_state_dict(ck["q"])
        a.q.eval()
        return a

    def load(self, path):
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.q.load_state_dict(ck["q"])
        self.target.load_state_dict(ck["q"])
