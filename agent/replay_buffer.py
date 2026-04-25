# agent/replay_buffer.py
# ============================================================
# EXPERIENCE REPLAY BUFFER
# The agent's "memory" — stores past experiences and
# randomly samples them for training.
#
# WHY DO WE NEED THIS?
# If we trained on each experience immediately, consecutive
# experiences would be highly correlated (similar states).
# Random sampling breaks this correlation and makes training
# much more stable.
# ============================================================

import random
import numpy as np
from collections import deque, namedtuple


# A single experience: what happened at one timestep
Experience = namedtuple("Experience", [
    "state",       # What the agent saw
    "action",      # What the agent did
    "reward",      # What reward it got
    "next_state",  # What happened next
    "done",        # Was the episode over?
])


class ReplayBuffer:
    """
    Fixed-size circular buffer storing past experiences.
    When full, oldest experiences are automatically discarded.

    Example:
        buffer = ReplayBuffer(capacity=10000)
        buffer.add(state, action, reward, next_state, done)
        batch = buffer.sample(64)  # Get 64 random experiences
    """

    def __init__(self, capacity):
        """
        Args:
            capacity (int): max number of experiences to store
        """
        self.buffer = deque(maxlen=capacity)  # auto-discards old entries

    def add(self, state, action, reward, next_state, done):
        """
        Store one experience in the buffer.

        Args:
            state (np.array):      current state observation
            action (int):          action taken (0 or 1)
            reward (float):        reward received
            next_state (np.array): resulting state
            done (bool):           episode ended?
        """
        experience = Experience(
            state=np.array(state, dtype=np.float32),
            action=int(action),
            reward=float(reward),
            next_state=np.array(next_state, dtype=np.float32),
            done=bool(done),
        )
        self.buffer.append(experience)

    def sample(self, batch_size):
        """
        Randomly sample a batch of experiences.

        Returns a tuple of numpy arrays, one per field.
        """
        assert len(self.buffer) >= batch_size, \
            f"Buffer has {len(self.buffer)} experiences, need {batch_size}"

        experiences = random.sample(self.buffer, batch_size)

        # Stack into arrays for efficient PyTorch processing
        states      = np.stack([e.state      for e in experiences])
        actions     = np.array([e.action     for e in experiences])
        rewards     = np.array([e.reward     for e in experiences], dtype=np.float32)
        next_states = np.stack([e.next_state for e in experiences])
        dones       = np.array([e.done       for e in experiences], dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)

    def is_ready(self, batch_size):
        """Return True if buffer has enough experiences to sample."""
        return len(self.buffer) >= batch_size
