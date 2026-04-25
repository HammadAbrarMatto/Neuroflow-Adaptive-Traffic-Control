# evaluate.py
# ============================================================
# NEUROFLOW — EVALUATION SCRIPT
# Run this AFTER training to test the saved model.
#
# Usage:
#   python evaluate.py
# ============================================================

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import Config
from sumo_env.traffic_env import TrafficEnvironment
from agent.dqn_agent import DQNAgent
from utils.plotter import plot_comparison_chart


def evaluate(num_eval_episodes=5):
    config = Config()

    print("=" * 60)
    print(" 🚦 NeuroFlow — Evaluation Mode")
    print("=" * 60)

    agent = DQNAgent(config)
    loaded = agent.load(config.MODEL_SAVE_PATH)

    if not loaded:
        print("⚠️  No trained model found. Run 'python main.py' first!")
        return

    agent.epsilon = 0.0
    env = TrafficEnvironment(config)

    neuroflow_waits = []
    neuroflow_rewards = []
    emergency_rates = []

    print(f"\n🧪 Running {num_eval_episodes} evaluation episodes...\n")

    for ep in range(1, num_eval_episodes + 1):
        state = env.reset()
        total_reward = 0
        emergency_total = 0
        emergency_granted = 0

        for step in range(config.MAX_STEPS_PER_EPISODE):
            action = agent._get_best_action(state)
            next_state, reward, done = env.step(action)

            # State vector: [n_queue, s_queue, e_queue, w_queue,
            #                current_phase, time_since_switch, emergency_detected]
            if next_state[6] == 1.0:
                emergency_total += 1
                if action == 0:  # Agent held/gave green corridor
                    emergency_granted += 1

            state = next_state
            total_reward += reward
            if done:
                break

        stats = env.get_episode_stats()
        neuroflow_waits.append(stats["avg_waiting_vehicles"])
        neuroflow_rewards.append(total_reward)

        if emergency_total > 0:
            rate = emergency_granted / emergency_total * 100
        else:
            rate = stats.get("emergency_priority_rate", 0.0)

        emergency_rates.append(rate)

        print(
            f"  Episode {ep}: "
            f"Avg wait = {stats['avg_waiting_vehicles']:.2f} veh | "
            f"Emergency priority = {rate:.1f}% | "
            f"Reward = {total_reward:.1f}"
        )

    env.close()

    print("\n⏱️  Running Fixed Timer baseline for comparison...")
    fixed_waits = []
    env2 = TrafficEnvironment(config)

    for _ in range(3):
        state = env2.reset()
        total_wait = 0
        steps = 0
        for step in range(config.MAX_STEPS_PER_EPISODE):
            action = 1 if (step % 30 == 0) else 0
            state, _, done = env2.step(action)
            q = env2._get_queue_lengths()
            total_wait += sum(q.values())
            steps += 1
            if done:
                break
        fixed_waits.append(total_wait / max(steps, 1))

    env2.close()

    neuroflow_avg = float(np.mean(neuroflow_waits))
    fixed_avg     = float(np.mean(fixed_waits))
    improvement   = (fixed_avg - neuroflow_avg) / fixed_avg * 100 if fixed_avg > 0 else 0
    emg_rate      = float(np.mean(emergency_rates))

    print("\n" + "=" * 60)
    print(" 📊 FINAL RESULTS")
    print("=" * 60)
    print(f"  Fixed Timer (Baseline):  {fixed_avg:.2f} avg vehicles waiting")
    print(f"  NeuroFlow (Ours):        {neuroflow_avg:.2f} avg vehicles waiting")
    print(f"  Improvement:             {improvement:.1f}% reduction ✅")
    print(f"  Emergency Priority:      {emg_rate:.1f}% success rate 🚑")
    print("=" * 60)

    plot_comparison_chart(fixed_avg, neuroflow_avg, config.RESULTS_PATH)
    print(f"\n📁 Results saved to {config.RESULTS_PATH}/")


if __name__ == "__main__":
    evaluate()
