# main.py
# ============================================================
# NEUROFLOW — MAIN TRAINING SCRIPT
# Run this file to train the NeuroFlow DQN agent.
#
# Usage:
#     python main.py
#
# What happens:
# 1. SUMO simulation starts (or mock mode if SUMO not installed)
# 2. Agent starts taking random actions (epsilon = 1.0)
# 3. Agent stores experiences in memory
# 4. Agent trains neural network from random memory batches
# 5. Agent gradually becomes smarter (epsilon decreases)
# 6. Results saved to results/ folder
# ============================================================

import os
import sys
import time
import numpy as np
from tqdm import tqdm  # Progress bar

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config
from sumo_env.traffic_env import TrafficEnvironment
from agent.dqn_agent import DQNAgent
from utils.logger import TrainingLogger
from utils.plotter import plot_training_results, plot_comparison_chart


def train():
    """Main training loop."""
    config = Config()

    print("=" * 60)
    print("  🚦 NeuroFlow: Adaptive Traffic Signal Control")
    print("  Training the DQN Agent")
    print("=" * 60)

    # Create results folder
    os.makedirs(config.RESULTS_PATH, exist_ok=True)

    # Initialize components
    env    = TrafficEnvironment(config)
    agent  = DQNAgent(config)
    logger = TrainingLogger(config.RESULTS_PATH)

    # Track metrics
    episode_rewards = []
    episode_waits   = []
    best_reward     = float("-inf")
    fixed_timer_waits = []  # Baseline comparison

    print(f"\n🏋️  Starting training for {config.NUM_EPISODES} episodes...")
    print(f"   Each episode = {config.MAX_STEPS_PER_EPISODE} simulation steps (1 hour)\n")

    # ================================================================
    # MAIN TRAINING LOOP
    # ================================================================
    for episode in range(1, config.NUM_EPISODES + 1):
        episode_start = time.time()

        # Reset environment, get initial state
        state = env.reset()
        total_reward = 0
        step_losses  = []

        # ---- Run one episode ----
        for step in range(config.MAX_STEPS_PER_EPISODE):

            # 1. Agent picks action (random or smart, based on epsilon)
            action = agent.select_action(state)

            # 2. Environment applies action, returns new state + reward
            next_state, reward, done = env.step(action)

            # 3. Store experience in memory
            agent.remember(state, action, reward, next_state, done)

            # 4. Train the neural network (if enough memory)
            loss = agent.learn()
            if loss is not None:
                step_losses.append(loss)

            # 5. Move to next state
            state = next_state
            total_reward += reward

            if done:
                break

        # ---- End of episode ----
        env_stats   = env.get_episode_stats()
        agent_stats = agent.get_stats()
        duration    = time.time() - episode_start

        # Decay epsilon (become less random)
        agent.decay_epsilon()

        # Record metrics
        episode_rewards.append(total_reward)
        episode_waits.append(env_stats["avg_waiting_vehicles"])

        # Track best model
        if total_reward > best_reward:
            best_reward = total_reward
            agent.save(config.MODEL_SAVE_PATH)

        # Save checkpoint periodically
        if episode % config.SAVE_EVERY == 0:
            checkpoint_path = os.path.join(
                config.RESULTS_PATH, f"checkpoint_ep{episode}.pth"
            )
            agent.save(checkpoint_path)

        # Log this episode
        logger.log_episode(episode, total_reward, env_stats, agent_stats, duration)

        # ---- Print progress ----
        avg_reward = np.mean(episode_rewards[-20:])  # Last 20 episodes
        avg_wait   = np.mean(episode_waits[-20:])

        print(
            f"Episode {episode:3d}/{config.NUM_EPISODES} | "
            f"Reward: {total_reward:7.1f} | "
            f"Avg(20): {avg_reward:7.1f} | "
            f"Wait: {avg_wait:.1f} veh | "
            f"ε: {agent_stats['epsilon']:.3f} | "
            f"Loss: {agent_stats['avg_loss']:.5f} | "
            f"{duration:.1f}s"
        )

        # Early stopping if performance is very good
        if len(episode_rewards) >= 50 and avg_wait < 2.0:
            print("\n🎉 Excellent performance achieved! Stopping early.")
            break

    # ================================================================
    # TRAINING COMPLETE
    # ================================================================
    env.close()

    print("\n" + "=" * 60)
    print("  ✅ Training Complete!")
    print("=" * 60)

    # Calculate fixed timer baseline (simulate it separately)
    fixed_timer_wait = _run_fixed_timer_baseline(config)

    # Save training summary
    logger.save_summary(fixed_timer_baseline=fixed_timer_wait)

    # Generate plots
    print("\n📈 Generating result graphs...")
    plot_training_results(episode_rewards, episode_waits, config.RESULTS_PATH)
    plot_comparison_chart(
        fixed_timer_wait=fixed_timer_wait,
        neuroflow_wait=float(np.mean(episode_waits[-20:])),
        results_path=config.RESULTS_PATH
    )

    print(f"\n📁 All results saved to: {config.RESULTS_PATH}")
    print("   Run python evaluate.py to see detailed evaluation")


def _run_fixed_timer_baseline(config):
    """
    Simulate the fixed-timer baseline (no AI) for comparison.
    This gives us the "standard traffic light" result to compare against.
    """
    print("\n⏱️  Running fixed-timer baseline simulation for comparison...")

    baseline_config = Config()
    baseline_config.SUMO_BINARY = "sumo"  # Always non-GUI for baseline

    env = TrafficEnvironment(baseline_config)

    # Simple fixed-timer controller: switch every 30 seconds
    FIXED_TIMER = 30
    state = env.reset()
    total_wait = 0
    steps = 0

    for step in range(baseline_config.MAX_STEPS_PER_EPISODE):
        # Fixed timer: always switch at 30-second intervals
        action = 1 if (step % FIXED_TIMER == 0) else 0
        state, reward, done = env.step(action)

        queues = env._get_queue_lengths()
        total_wait += sum(queues.values())
        steps += 1

        if done:
            break

    env.close()
    avg_wait = total_wait / max(steps, 1)
    print(f"   Fixed Timer baseline: {avg_wait:.2f} avg vehicles waiting")
    return avg_wait


if __name__ == "__main__":
    train()
