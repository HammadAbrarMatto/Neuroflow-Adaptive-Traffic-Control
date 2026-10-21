# agent/neural_network.py
# ============================================================
# THE NEURAL NETWORK
# This is the "brain" of the DQN agent.
# It takes in the traffic state and outputs Q-values
# (estimated future rewards) for each possible action.
# ============================================================

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrafficQNetwork(nn.Module):
    """
    A simple feedforward neural network.

    Input:  state vector (7 values describing current traffic)
    Output: Q-values for each action (2 actions: keep or switch)

    Architecture:
        Input (7) → Hidden (128) → Hidden (64) → Output (2)

    Why these sizes?
    - 7 inputs: our state has 7 features
    - 128 neurons: enough capacity to learn traffic patterns
    - 64 neurons: compress to most important features
    - 2 outputs: one Q-value per action (keep=0, switch=1)
    """

    def __init__(self, state_size, action_size, hidden_layers):
        """
        Args:
            state_size (int):    number of input features (7)
            action_size (int):   number of possible actions (2)
            hidden_layers (list): sizes of hidden layers e.g. [128, 64]
        """
        super(TrafficQNetwork, self).__init__()

        # Build layers dynamically based on config
        layer_sizes = [state_size] + hidden_layers + [action_size]

        # Create the layers
        self.layers = nn.ModuleList()
        for i in range(len(layer_sizes) - 1):
            self.layers.append(
                nn.Linear(layer_sizes[i], layer_sizes[i + 1])
            )

        # Batch normalization helps training stability
        self.batch_norms = nn.ModuleList()
        for size in hidden_layers:
            self.batch_norms.append(nn.BatchNorm1d(size))

        # Dropout prevents overfitting
        self.dropout = nn.Dropout(p=0.2)

        # Initialize weights properly (helps training)
        self._initialize_weights()

    def forward(self, x):
        """
        Forward pass: convert state → Q-values.

        Args:
            x (tensor): state vector, shape (batch_size, state_size)

        Returns:
            tensor: Q-values, shape (batch_size, action_size)
        """
        # Pass through hidden layers with ReLU activation
        for i, layer in enumerate(self.layers[:-1]):
            x = layer(x)
            # Apply batch norm only during training (not for single samples)
            if x.shape[0] > 1:
                x = self.batch_norms[i](x)
            x = F.relu(x)
            x = self.dropout(x)

        # Output layer (no activation — raw Q-values)
        x = self.layers[-1](x)
        return x

    def _initialize_weights(self):
        """Initialize weights using Xavier uniform — good for ReLU networks."""
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.constant_(layer.bias, 0.0)
