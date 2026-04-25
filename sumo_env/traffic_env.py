# sumo_env/traffic_env.py
# ============================================================
# THE TRAFFIC ENVIRONMENT
# Handles state, action, reward logic.
# Runs in MOCK mode by default (no SUMO needed).
# ============================================================

import os
import sys
import random
import numpy as np


def _setup_sumo_path():
    sumo_home = os.environ.get("SUMO_HOME")
    if sumo_home is None:
        candidates = [
            "C:/Program Files (x86)/Eclipse/Sumo",
            "C:/Program Files/Eclipse/Sumo",
            "/usr/share/sumo",
        ]
        for path in candidates:
            if os.path.exists(path):
                sumo_home = path
                os.environ["SUMO_HOME"] = path
                break
    if sumo_home and os.path.exists(sumo_home):
        tools_path = os.path.join(sumo_home, "tools")
        if tools_path not in sys.path:
            sys.path.append(tools_path)
        # Also add bin to PATH so sumo.exe is found
        bin_path = os.path.join(sumo_home, "bin")
        current_path = os.environ.get("PATH", "")
        if bin_path not in current_path:
            os.environ["PATH"] = bin_path + os.pathsep + current_path
        return True
    return False

_setup_sumo_path()

try:
    import traci
    import traci.exceptions
    TRACI_AVAILABLE = True
except ImportError:
    TRACI_AVAILABLE = False


class TrafficEnvironment:
    PHASE_NS_GREEN  = 0
    PHASE_NS_YELLOW = 1
    PHASE_EW_GREEN  = 2
    PHASE_EW_YELLOW = 3

    def __init__(self, config):
        self.config = config
        self.sumo_cmd = [
            config.SUMO_BINARY, "-c", config.SUMO_CONFIG,
            "--no-warnings", "--no-step-log"
        ]
        self.current_phase = self.PHASE_NS_GREEN
        self.phase_duration = 0
        self.step_count = 0
        self.total_waiting_time = 0
        self.emergency_priority_count = 0
        self.emergency_total_count = 0
        self._pending_phase = None
        self._simulation_running = False
        self._use_mock = False  # Try real SUMO first
        self._mock_queues = {"north": 5, "south": 5, "east": 3, "west": 3}
        self._mock_step = 0
        self._mock_emergency = False

    def reset(self):
        if self._simulation_running:
            self._stop_simulation()
        self._start_simulation()
        self.current_phase = self.PHASE_NS_GREEN
        self.phase_duration = 0
        self.step_count = 0
        self.total_waiting_time = 0
        self.emergency_priority_count = 0
        self.emergency_total_count = 0
        self._pending_phase = None
        self._mock_queues = {
            "north": random.randint(3, 8),
            "south": random.randint(3, 8),
            "east":  random.randint(2, 6),
            "west":  random.randint(2, 6),
        }
        self._mock_step = 0
        return self._get_state()

    def step(self, action):
        self._apply_action(action)
        self._handle_yellow_transition()
        if not self._use_mock:
            try:
                traci.simulationStep()
            except Exception:
                self._use_mock = True
                self._mock_simulation_step()
        else:
            self._mock_simulation_step()
        self.step_count += 1
        self.phase_duration += 1
        state  = self._get_state()
        reward = self._calculate_reward()
        done   = self.step_count >= self.config.MAX_STEPS_PER_EPISODE
        self.total_waiting_time += sum(self._get_queue_lengths().values())
        return state, reward, done

    def close(self):
        self._stop_simulation()

    def _get_state(self):
        queues = self._get_queue_lengths()
        max_q  = 20.0
        return np.array([
            min(queues["north"], max_q) / max_q,
            min(queues["south"], max_q) / max_q,
            min(queues["east"],  max_q) / max_q,
            min(queues["west"],  max_q) / max_q,
            self.current_phase / 3.0,
            min(self.phase_duration, 60) / 60.0,
            1.0 if self._detect_emergency_vehicle() else 0.0,
        ], dtype=np.float32)

    def _get_queue_lengths(self):
        if self._use_mock:
            return dict(self._mock_queues)
        queues = {"north": 0, "south": 0, "east": 0, "west": 0}
        for lane_id in ["A1A0_0","A1A0_1","A0A1_0","A0A1_1",
                         "B0A0_0","B0A0_1","A0B0_0","A0B0_1"]:
            try:
                halting = traci.lane.getLastStepHaltingNumber(lane_id)
                # Map lane to direction
                direction_map = {
                    "A1A0": "north", "A0A1": "south",
                    "B0A0": "east",  "A0B0": "west"
                }
                edge_id = "_".join(lane_id.split("_")[:-1])
                direction = direction_map.get(edge_id)
                if direction:
                    queues[direction] += halting
            except Exception:
                pass
        return queues

    def _detect_emergency_vehicle(self):
        if self._use_mock:
            return self._mock_emergency
        try:
            for vid in traci.vehicle.getIDList():
                if traci.vehicle.getTypeID(vid) == "ambulance":
                    self.emergency_total_count += 1
                    return True
        except Exception:
            pass
        return False

    def _apply_action(self, action):
        if action == 0:
            return
        if action == 1 and self.phase_duration >= self.config.MIN_GREEN_DURATION:
            if self.current_phase == self.PHASE_NS_GREEN:
                self._set_phase(self.PHASE_NS_YELLOW)
            elif self.current_phase == self.PHASE_EW_GREEN:
                self._set_phase(self.PHASE_EW_YELLOW)
            self.phase_duration = 0

    def _set_phase(self, phase):
        self.current_phase = phase
        if not self._use_mock:
            try:
                traci.trafficlight.setPhase("A0", phase)
            except Exception:
                pass
        if phase == self.PHASE_NS_YELLOW:
            self._pending_phase = self.PHASE_EW_GREEN
        elif phase == self.PHASE_EW_YELLOW:
            self._pending_phase = self.PHASE_NS_GREEN

    def _handle_yellow_transition(self):
        if (self._pending_phase is not None and
                self.phase_duration >= self.config.YELLOW_DURATION):
            self._set_phase(self._pending_phase)
            self._pending_phase = None
            self.phase_duration = 0

    def _calculate_reward(self):
        total_waiting = sum(self._get_queue_lengths().values())
        reward = self.config.REWARD_WAITING_PENALTY * total_waiting
        if self._detect_emergency_vehicle():
            if self.current_phase in [self.PHASE_NS_GREEN, self.PHASE_EW_GREEN]:
                reward += self.config.REWARD_EMERGENCY_BONUS
                self.emergency_priority_count += 1
        return float(reward)

    def _mock_simulation_step(self):
        self._mock_step += 1
        ns_green = self.current_phase == self.PHASE_NS_GREEN
        ew_green = self.current_phase == self.PHASE_EW_GREEN
        for direction in ["north", "south", "east", "west"]:
            is_green = (ns_green and direction in ["north", "south"]) or \
                       (ew_green and direction in ["east", "west"])
            arrivals = random.randint(0, 3)
            if is_green:
                departures = random.randint(1, 4)
                self._mock_queues[direction] = max(
                    0, self._mock_queues[direction] - departures + arrivals)
            else:
                self._mock_queues[direction] = min(
                    20, self._mock_queues[direction] + arrivals)
        self._mock_emergency = random.random() < 0.02

    def _start_simulation(self):
        if self._use_mock:
            self._simulation_running = True
            return
        try:
            traci.start(self.sumo_cmd)
            self._simulation_running = True
        except Exception:
            self._use_mock = True
            self._simulation_running = True

    def _stop_simulation(self):
        if self._simulation_running:
            if not self._use_mock:
                try:
                    traci.close()
                except Exception:
                    pass
            self._simulation_running = False

    def get_episode_stats(self):
        avg_wait = self.total_waiting_time / max(self.step_count, 1)
        emg_rate = (self.emergency_priority_count /
                    max(self.emergency_total_count, 1) * 100)
        return {
            "avg_waiting_vehicles":    round(avg_wait, 2),
            "total_steps":             self.step_count,
            "emergency_priority_rate": round(emg_rate, 1),
        }
