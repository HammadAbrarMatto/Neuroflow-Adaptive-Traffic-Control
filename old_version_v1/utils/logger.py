# utils/logger.py
# ============================================================
# TRAINING LOGGER
# Tracks and saves all metrics during training.
# ============================================================

import os
import csv
import json
from datetime import datetime


class TrainingLogger:
    """Logs training metrics to CSV and JSON for analysis."""

    def __init__(self, results_path):
        self.results_path = results_path
        os.makedirs(results_path, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.csv_path  = os.path.join(results_path, f"training_log_{timestamp}.csv")
        self.json_path = os.path.join(results_path, f"training_summary_{timestamp}.json")

        self.episode_data = []
        self._write_csv_header()

    def _write_csv_header(self):
        with open(self.csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "episode", "total_reward", "avg_waiting_vehicles",
                "epsilon", "avg_loss", "emergency_priority_rate",
                "steps", "duration_seconds"
            ])

    def log_episode(self, episode, reward, env_stats, agent_stats, duration):
        """Log one episode's results."""
        row = {
            "episode":                  episode,
            "total_reward":             round(reward, 2),
            "avg_waiting_vehicles":     env_stats.get("avg_waiting_vehicles", 0),
            "epsilon":                  agent_stats.get("epsilon", 0),
            "avg_loss":                 agent_stats.get("avg_loss", 0),
            "emergency_priority_rate":  env_stats.get("emergency_priority_rate", 0),
            "steps":                    env_stats.get("total_steps", 0),
            "duration_seconds":         round(duration, 1),
        }
        self.episode_data.append(row)

        with open(self.csv_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(list(row.values()))

    def save_summary(self, fixed_timer_baseline):
        """Save final training summary as JSON."""
        if not self.episode_data:
            return

        neuroflow_avg = sum(d["avg_waiting_vehicles"] for d in self.episode_data) / len(self.episode_data)
        best_reward   = max(d["total_reward"] for d in self.episode_data)
        improvement   = ((fixed_timer_baseline - neuroflow_avg) / fixed_timer_baseline * 100) if fixed_timer_baseline > 0 else 0

        summary = {
            "total_episodes":            len(self.episode_data),
            "best_episode_reward":       round(best_reward, 2),
            "neuroflow_avg_wait":        round(neuroflow_avg, 2),
            "fixed_timer_baseline_wait": round(fixed_timer_baseline, 2),
            "improvement_percent":       round(improvement, 1),
            "final_epsilon":             self.episode_data[-1]["epsilon"],
        }

        with open(self.json_path, "w") as f:
            json.dump(summary, f, indent=2)

        print("\n📊 Training Summary:")
        print(f"   NeuroFlow avg waiting:   {summary['neuroflow_avg_wait']} vehicles")
        print(f"   Fixed Timer baseline:    {summary['fixed_timer_baseline_wait']} vehicles")
        print(f"   Improvement:             {summary['improvement_percent']}%")
        return summary
