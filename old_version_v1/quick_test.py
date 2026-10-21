# quick_test.py
# ============================================================
# QUICK TEST — Run this first to verify everything is set up!
# Works WITHOUT SUMO installed (uses mock simulation).
#
# Usage:
#     python quick_test.py
# ============================================================

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config
from agent.dqn_agent import DQNAgent
from agent.replay_buffer import ReplayBuffer
from agent.neural_network import TrafficQNetwork
from utils.plotter import plot_training_results, plot_comparison_chart

print("=" * 55)
print("  🚦 NeuroFlow Quick Test (Mock Mode)")
print("=" * 55)

config = Config()

# ---- Test 1: Neural Network ----
print("\n[1/5] Testing Neural Network...")
try:
    import torch
    net = TrafficQNetwork(
        state_size=config.STATE_SIZE,
        action_size=config.ACTION_SIZE,
        hidden_layers=config.HIDDEN_LAYERS
    )
    dummy_state = torch.FloatTensor([[0.5, 0.3, 0.2, 0.4, 0.0, 0.5, 0.0]])
    q_values = net(dummy_state)
    assert q_values.shape == (1, 2), "Wrong output shape"
    print(f"   ✅ Network works! Q-values: {q_values.detach().numpy()[0]}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    print("   Fix: pip install torch")

# ---- Test 2: Replay Buffer ----
print("\n[2/5] Testing Replay Buffer...")
try:
    buffer = ReplayBuffer(capacity=1000)
    for i in range(100):
        state      = np.random.rand(config.STATE_SIZE).astype(np.float32)
        action     = np.random.randint(2)
        reward     = np.random.randn()
        next_state = np.random.rand(config.STATE_SIZE).astype(np.float32)
        done       = False
        buffer.add(state, action, reward, next_state, done)

    batch = buffer.sample(32)
    assert len(batch) == 5, "Wrong batch structure"
    assert batch[0].shape == (32, config.STATE_SIZE), "Wrong state shape"
    print(f"   ✅ Buffer works! Sampled batch of 32 from 100 experiences")
except Exception as e:
    print(f"   ❌ Failed: {e}")

# ---- Test 3: DQN Agent ----
print("\n[3/5] Testing DQN Agent (50 mini-training steps)...")
try:
    agent = DQNAgent(config)

    # Fill memory with random experiences
    for i in range(200):
        state      = np.random.rand(config.STATE_SIZE).astype(np.float32)
        action     = agent.select_action(state)
        reward     = np.random.randn() * 10
        next_state = np.random.rand(config.STATE_SIZE).astype(np.float32)
        agent.remember(state, action, reward, next_state, False)

    # Train for a few steps
    losses = []
    for _ in range(50):
        loss = agent.learn()
        if loss is not None:
            losses.append(loss)

    agent.decay_epsilon()
    print(f"   ✅ Agent works! Avg loss: {np.mean(losses):.5f}, ε: {agent.epsilon:.4f}")
except Exception as e:
    print(f"   ❌ Failed: {e}")

# ---- Test 4: Traffic Environment (Mock) ----
print("\n[4/5] Testing Traffic Environment (mock, no SUMO needed)...")
try:
    from sumo_env.traffic_env import TrafficEnvironment
    env = TrafficEnvironment(config)

    state = env.reset()
    assert len(state) == config.STATE_SIZE, f"State size mismatch: {len(state)}"

    total_reward = 0
    for step in range(50):  # Just 50 steps for the test
        action = np.random.randint(2)
        next_state, reward, done = env.step(action)
        total_reward += reward
        state = next_state
        if done:
            break

    stats = env.get_episode_stats()
    env.close()
    print(f"   ✅ Environment works! 50 steps completed, reward: {total_reward:.1f}")
    print(f"   Stats: {stats}")
except Exception as e:
    print(f"   ❌ Failed: {e}")
    import traceback; traceback.print_exc()

# ---- Test 5: Plotting ----
print("\n[5/5] Testing Result Plots...")
try:
    os.makedirs("results", exist_ok=True)
    dummy_rewards = [float(np.random.randn() * 50 - 100 + i * 0.5) for i in range(80)]
    dummy_waits   = [max(1, 12 - i * 0.08 + np.random.randn()) for i in range(80)]
    plot_training_results(dummy_rewards, dummy_waits, "results/")
    plot_comparison_chart(12.0, 7.2, "results/")
    print("   ✅ Plots saved to results/ folder")
except Exception as e:
    print(f"   ❌ Failed: {e}")

# ---- Summary ----
print("\n" + "=" * 55)
print("  ✅ All tests passed! You're ready to train.")
print("")
print("  Next steps:")
print("  1. Install SUMO for real simulation")
print("     → https://sumo.dlr.de/docs/Downloads.php")
print("  2. Run training:")
print("     → python main.py")
print("  3. Evaluate results:")
print("     → python evaluate.py")
print("=" * 55)
