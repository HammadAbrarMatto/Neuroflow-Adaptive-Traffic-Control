# agent/dqn_agent.py
# ============================================================
# THE DEEP Q-NETWORK (DQN) AGENT
# This is the AI brain that learns to control traffic lights.
#
# HOW DQN WORKS (simple explanation):
# 1. Agent sees state → predicts Q-value for each action
# 2. Q-value = "how much total reward will I get if I take this action?"
# 3. Agent picks action with highest Q-value (or random for exploration)
# 4. Agent observes reward, stores experience in memory
# 5. Agent randomly samples memory and trains neural network
# 6. Repeat thousands of times until agent is smart
#
# KEY TRICK: We use TWO networks:
# - "Online" network: being trained, changes every step
# - "Target" network: used to calculate target Q-values, updated slowly
# This prevents training instability (chasing a moving target)
# ============================================================

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from agent.neural_network import TrafficQNetwork
from agent.replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Deep Q-Network agent for traffic signal control.

    The agent learns to choose between:
    - Action 0: Keep current traffic phase
    - Action 1: Switch to the next traffic phase

    It learns this by trial and error in the SUMO simulation.
    """

    def __init__(self, config):
        self.config = config

        # Use GPU if available (much faster training), otherwise CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🖥️  Using device: {self.device}")

        # ---- Two neural networks ----
        # Online network: trained every step
        self.online_network = TrafficQNetwork(
            state_size=config.STATE_SIZE,
            action_size=config.ACTION_SIZE,
            hidden_layers=config.HIDDEN_LAYERS
        ).to(self.device)

        # Target network: copied from online every N steps (stable reference)
        self.target_network = TrafficQNetwork(
            state_size=config.STATE_SIZE,
            action_size=config.ACTION_SIZE,
            hidden_layers=config.HIDDEN_LAYERS
        ).to(self.device)

        # Start target network with same weights as online
        self.target_network.load_state_dict(self.online_network.state_dict())
        self.target_network.eval()  # Target network is never trained directly

        # ---- Optimizer & Loss ----
        self.optimizer = optim.Adam(
            self.online_network.parameters(),
            lr=config.LEARNING_RATE
        )
        self.loss_fn = nn.MSELoss()  # Mean Squared Error between predicted and target Q

        # ---- Memory ----
        self.memory = ReplayBuffer(capacity=config.MEMORY_SIZE)

        # ---- Exploration (Epsilon-Greedy) ----
        # Start fully random, gradually become smarter
        self.epsilon = config.EPSILON_START
        self.epsilon_min = config.EPSILON_END
        self.epsilon_decay = config.EPSILON_DECAY

        # ---- Training counters ----
        self.step_count = 0     # Total steps taken (across all episodes)
        self.training_losses = []

    # ------------------------------------------------------------------
    # ACTION SELECTION
    # ------------------------------------------------------------------

    def select_action(self, state):
        """
        Choose an action using Epsilon-Greedy strategy.

        With probability epsilon:  pick RANDOM action (explore)
        With probability 1-epsilon: pick BEST action (exploit)

        Early training: mostly random (epsilon ≈ 1.0)
        Late training:  mostly smart (epsilon ≈ 0.01)

        Args:
            state (np.array): current traffic observation

        Returns:
            int: 0 (keep phase) or 1 (switch phase)
        """
        if np.random.random() < self.epsilon:
            # EXPLORE: random action
            return np.random.randint(self.config.ACTION_SIZE)
        else:
            # EXPLOIT: best action according to Q-network
            return self._get_best_action(state)

    def _get_best_action(self, state):
        """Ask the neural network which action has the highest Q-value."""
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)

        self.online_network.eval()
        with torch.no_grad():  # No gradient calculation needed for inference
            q_values = self.online_network(state_tensor)
        self.online_network.train()

        return q_values.argmax().item()  # Return index of highest Q-value

    # ------------------------------------------------------------------
    # LEARNING
    # ------------------------------------------------------------------

    def remember(self, state, action, reward, next_state, done):
        """Store one experience in memory."""
        self.memory.add(state, action, reward, next_state, done)

    def learn(self):
        """
        Sample a batch from memory and train the neural network.

        This is where the actual learning happens.
        Only called when we have enough experiences in memory.

        Returns:
            float: training loss (lower = better), or None if not enough data
        """
        if not self.memory.is_ready(self.config.BATCH_SIZE):
            return None  # Not enough experiences yet

        # Sample random batch from memory
        states, actions, rewards, next_states, dones = self.memory.sample(
            self.config.BATCH_SIZE
        )

        # Convert to PyTorch tensors
        states_t      = torch.FloatTensor(states).to(self.device)
        actions_t     = torch.LongTensor(actions).to(self.device)
        rewards_t     = torch.FloatTensor(rewards).to(self.device)
        next_states_t = torch.FloatTensor(next_states).to(self.device)
        dones_t       = torch.FloatTensor(dones).to(self.device)

        # ---- Calculate current Q-values ----
        # For each experience, get Q-value for the action that was actually taken
        current_q_values = self.online_network(states_t)
        current_q = current_q_values.gather(1, actions_t.unsqueeze(1)).squeeze(1)

        # ---- Calculate target Q-values (what they SHOULD be) ----
        # Using Bellman equation: Q(s,a) = r + γ * max Q(s', a')
        # where γ (gamma) = discount factor (how much future rewards matter)
        with torch.no_grad():
            next_q_values = self.target_network(next_states_t)
            max_next_q = next_q_values.max(1)[0]
            # If episode done, no future reward
            target_q = rewards_t + self.config.GAMMA * max_next_q * (1 - dones_t)

        # ---- Calculate loss and update network ----
        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()  # Clear old gradients
        loss.backward()             # Calculate new gradients
        # Clip gradients to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.online_network.parameters(), max_norm=1.0)
        self.optimizer.step()       # Update weights

        # Track loss
        loss_value = loss.item()
        self.training_losses.append(loss_value)

        # ---- Update target network periodically ----
        self.step_count += 1
        if self.step_count % self.config.TARGET_UPDATE_FREQ == 0:
            self._update_target_network()

        return loss_value

    def _update_target_network(self):
        """Copy online network weights to target network."""
        self.target_network.load_state_dict(self.online_network.state_dict())

    def decay_epsilon(self):
        """Reduce epsilon after each episode (become less random over time)."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------
    # SAVE / LOAD
    # ------------------------------------------------------------------

    def save(self, filepath):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        torch.save({
            "online_network_state":  self.online_network.state_dict(),
            "target_network_state":  self.target_network.state_dict(),
            "optimizer_state":       self.optimizer.state_dict(),
            "epsilon":               self.epsilon,
            "step_count":            self.step_count,
        }, filepath)
        print(f"💾 Model saved to {filepath}")

    def load(self, filepath):
        """Load a previously trained model from disk."""
        if not os.path.exists(filepath):
            print(f"⚠️  No saved model found at {filepath}")
            return False

        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)
        self.online_network.load_state_dict(checkpoint["online_network_state"])
        self.target_network.load_state_dict(checkpoint["target_network_state"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state"])
        self.epsilon = checkpoint.get("epsilon", self.epsilon_min)
        self.step_count = checkpoint.get("step_count", 0)
        print(f"✅ Model loaded from {filepath}")
        return True

    def get_stats(self):
        """Return training statistics."""
        recent_losses = self.training_losses[-100:] if self.training_losses else [0]
        return {
            "epsilon": round(self.epsilon, 4),
            "memory_size": len(self.memory),
            "avg_loss": round(np.mean(recent_losses), 6),
            "total_steps": self.step_count,
        }
