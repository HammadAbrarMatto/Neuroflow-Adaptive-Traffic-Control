# neuroflow/env.py
# ============================================================
# Multi-intersection SUMO environment for NeuroFlow.
#
# The network (sumo_env/intersection.net.xml) is a 2x2 grid with four
# signalised junctions: A0, A1, B0, B1. Every route crosses TWO of them,
# so all four are controlled.
#
# Control model (one decision every DELTA seconds, per junction):
#   action 0 -> give green to North-South   (SUMO phase 0)
#   action 1 -> give green to East-West     (SUMO phase 2)
#   Switching inserts a YELLOW-second amber phase first, and a green is
#   held at least MIN_GREEN seconds. SUMO's own 42 s timer is disabled,
#   so "keep" really keeps.
#   Safety layer (on when max_green is set): if cars wait on the red road
#   and the green road has had green for max_green seconds, or the green
#   road is completely empty, the light switches whatever the controller
#   says (real actuated signals have the same two rules).
#
# Observation per junction, "rich" mode (39 numbers, used by v2.1):
#   phase: green is NS, green is EW, min-green passed, time in phase,
#          amber in progress                                        (5)
#   for each of the 8 incoming lanes:
#          vehicles / capacity, halted / capacity,
#          moving vehicles within 60 m of the stop line (arriving soon),
#          mean speed                                              (32)
#   ambulance approaching on NS, on EW                              (2)
# "basic" mode (21 numbers) is the v2.0 observation, kept so older
# models still load: phase (3), vehicles (8), halted (8), ambulance (2).
#
# Reward per junction: reduction in total accumulated waiting time of
# the vehicles on its incoming lanes since the last decision (seconds,
# scaled by 1/100), with ambulances' waiting weighted x10.
# ============================================================

import os
import sys
import random
import tempfile
import xml.etree.ElementTree as ET

import numpy as np

try:
    import libsumo as traci          # in-process, ~5-10x faster than TraCI
    USING_LIBSUMO = True
except ImportError:                  # fall back to the TraCI socket API
    import traci
    USING_LIBSUMO = False

HERE = os.path.dirname(os.path.abspath(__file__))
SUMO_DIR = os.path.normpath(os.path.join(HERE, "..", "sumo_env"))
NET_FILE = os.path.join(SUMO_DIR, "intersection.net.xml")
ROUTE_FILE = os.path.join(SUMO_DIR, "intersection.rou.xml")

TLS_IDS = ["A0", "A1", "B0", "B1"]
GREEN_PHASES = [0, 2]                # 0 = N-S green, 2 = E-W green
YELLOW_OF = {0: 1, 2: 3}             # amber phase that follows each green
AMBULANCE_WEIGHT = 10.0
OBS_SIZE = 21                        # "basic" observation
OBS_SIZES = {"basic": 21, "rich": 39}
N_ACTIONS = 2
NEAR_M = 60.0                        # "about to arrive" zone before the stop line


def sumo_binary(gui=False):
    name = "sumo-gui" if gui else "sumo"
    try:
        import sumo
        path = os.path.join(sumo.SUMO_HOME, "bin", name)
        if os.path.exists(path) or os.path.exists(path + ".exe"):
            return path
    except ImportError:
        pass
    if "SUMO_HOME" in os.environ:
        return os.path.join(os.environ["SUMO_HOME"], "bin", name)
    return name


# ---------------------------------------------------------------- demand
# Base demand of the original route file (vehicles/hour per direction and
# period). Used to generate randomised training/evaluation scenarios.
PERIODS = [(0, 1800, {"ns": 400, "sn": 380, "ew": 300, "we": 310}),
           (1800, 3000, {"ns": 200, "sn": 190, "ew": 180, "we": 170}),
           (3000, 3600, {"ns": 350, "sn": 360, "ew": 280, "we": 290})]
ROUTES = {"ns": "top0A1 A1A0 A0bottom0", "sn": "bottom0A0 A0A1 A1top0",
          "ew": "right0B0 B0A0 A0left0", "we": "left0A0 A0B0 B0right0"}


def make_random_routes(seed, scale_range=(0.8, 1.25), path=None):
    """A route file with the original 3-period pattern, but each flow's
    volume scaled by a random factor and vehicles arriving at random
    (Poisson-like) instead of evenly spaced. Ambulance times are random."""
    rng = random.Random(seed)
    lines = ['<?xml version="1.0" encoding="UTF-8"?>', "<routes>",
             '  <vType id="car" accel="2.6" decel="4.5" sigma="0.5" length="5" minGap="2.5" maxSpeed="13.89"/>',
             '  <vType id="bus" accel="1.2" decel="4.0" sigma="0.5" length="12" minGap="3" maxSpeed="11.11"/>',
             '  <vType id="ambulance" accel="3.0" decel="5.0" sigma="0" length="6" minGap="2" maxSpeed="22.22" vClass="emergency"/>']
    for rid, edges in ROUTES.items():
        lines.append(f'  <route id="{rid}" edges="{edges}"/>')
    # SUMO silently DROPS entries that are not sorted by start time, so
    # flows and ambulances are collected first and written in time order.
    items = []
    for (b, e, flows) in PERIODS:
        for rid, vph in flows.items():
            v = vph * rng.uniform(*scale_range)
            items.append((b, f'  <flow id="f_{rid}_{b}" type="car" route="{rid}" begin="{b}" end="{e}" '
                             f'probability="{v / 3600.0:.5f}"/>'))
    items.append((0, '  <flow id="f_bus" type="bus" route="ns" begin="0" end="1800" probability="0.00833"/>'))
    for k in range(5):
        t, rid = rng.randint(60, 3400), rng.choice(list(ROUTES))
        items.append((t, f'  <vehicle id="amb_{k}" type="ambulance" route="{rid}" depart="{t}" departSpeed="max"/>'))
    for _, line in sorted(items, key=lambda x: x[0]):
        lines.append(line)
    lines.append("</routes>")
    if path is None:
        fd, path = tempfile.mkstemp(suffix=".rou.xml", prefix="nf_")
        os.close(fd)
    with open(path, "w") as f:
        f.write("\n".join(lines))
    return path


# ------------------------------------------------------------ environment
class GridEnv:
    def __init__(self, route_file=ROUTE_FILE, seed=0, delta=5, yellow=3, min_green=10,
                 sim_seconds=3600, gui=False, controlled=True, preempt=False, obs_mode="basic", max_green=None):
        self.obs_mode = obs_mode
        self.max_green = max_green       # safety cap: no road red longer than this while cars wait
        self.route_file = route_file
        self.seed = seed
        self.delta = delta
        self.yellow = yellow
        self.min_green = min_green
        self.sim_seconds = sim_seconds
        self.gui = gui
        self.controlled = controlled     # False = leave SUMO's own programs running
        self.preempt = preempt           # True = ambulances override min-green
        self._running = False

    # ---- lifecycle ----
    def _start(self):
        cmd = [sumo_binary(self.gui), "-n", NET_FILE, "-r", self.route_file,
               "--begin", "0", "--end", str(self.sim_seconds + 1800),
               "--seed", str(self.seed), "--no-step-log", "true", "--no-warnings", "true",
               "--time-to-teleport", "300", "--collision.action", "remove",
               "--waiting-time-memory", "10000", "--duration-log.disable", "true"]
        traci.start(cmd)
        self._running = True

    def close(self):
        if self._running:
            try:
                traci.close()
            except Exception:
                pass
            self._running = False

    def reset(self):
        self.close()
        self._start()
        self.t = 0
        self.lanes = {}
        self.cap = {}
        for tl in TLS_IDS:
            lanes = list(dict.fromkeys(traci.trafficlight.getControlledLanes(tl)))
            self.lanes[tl] = lanes
            # max vehicles a lane can hold (7.5 m per car incl. gap)
            self.cap[tl] = np.array([max(1.0, traci.lane.getLength(l) / 7.5) for l in lanes])
        # lanes 0-3 of each junction are N and E approaches, 4-7 S and W
        # (SUMO lists them in junction incLanes order: N, E, S, W)
        self.lane_len = {l: traci.lane.getLength(l) for tl in TLS_IDS for l in self.lanes[tl]}
        self.ns_idx = [0, 1, 4, 5]
        self.ew_idx = [2, 3, 6, 7]
        self.green = {tl: 0 for tl in TLS_IDS}
        self.since_change = {tl: 0 for tl in TLS_IDS}
        self.pending = {tl: None for tl in TLS_IDS}
        self.yellow_left = {tl: 0 for tl in TLS_IDS}
        if self.controlled:
            for tl in TLS_IDS:
                traci.trafficlight.setPhase(tl, 0)
                traci.trafficlight.setPhaseDuration(tl, 1e6)
        self.last_wait = {tl: self._lane_wait(tl) for tl in TLS_IDS}
        self.metrics = Metrics()
        return {tl: self._obs(tl) for tl in TLS_IDS}

    # ---- measurements ----
    def _lane_wait(self, tl):
        total = 0.0
        for lane in self.lanes[tl]:
            for v in traci.lane.getLastStepVehicleIDs(lane):
                w = traci.vehicle.getAccumulatedWaitingTime(v)
                if traci.vehicle.getTypeID(v) == "ambulance":
                    w *= AMBULANCE_WEIGHT
                total += w
        return total

    def _ambulance_axis(self, tl):
        ns = ew = 0.0
        for i, lane in enumerate(self.lanes[tl]):
            for v in traci.lane.getLastStepVehicleIDs(lane):
                if traci.vehicle.getTypeID(v) == "ambulance":
                    if i in self.ns_idx:
                        ns = 1.0
                    else:
                        ew = 1.0
        return ns, ew

    def _obs(self, tl):
        if self.obs_mode == "rich":
            return self._obs_rich(tl)
        lanes = self.lanes[tl]
        dens = np.array([traci.lane.getLastStepVehicleNumber(l) for l in lanes]) / self.cap[tl]
        queue = np.array([traci.lane.getLastStepHaltingNumber(l) for l in lanes]) / self.cap[tl]
        g = self.green[tl] if self.pending[tl] is None else self.pending[tl]
        amb_ns, amb_ew = self._ambulance_axis(tl)
        return np.concatenate([[1.0 if g == 0 else 0.0, 1.0 if g == 2 else 0.0,
                                1.0 if self.since_change[tl] >= self.min_green else 0.0],
                               np.clip(dens, 0, 1), np.clip(queue, 0, 1),
                               [amb_ns, amb_ew]]).astype(np.float32)

    def _obs_rich(self, tl):
        """Per lane: vehicles/capacity, halted/capacity, moving vehicles in
        the last NEAR_M metres (arriving soon), mean speed of the lane;
        plus phase info: which green, time in phase, amber in progress."""
        n = len(self.lanes[tl])
        dens, queue, near, speed = np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n)
        amb_ns = amb_ew = 0.0
        for i, lane in enumerate(self.lanes[tl]):
            L = self.lane_len[lane]
            ids = traci.lane.getLastStepVehicleIDs(lane)
            dens[i] = len(ids)
            queue[i] = traci.lane.getLastStepHaltingNumber(lane)
            if ids:
                speed[i] = traci.lane.getLastStepMeanSpeed(lane) / 13.89
            for v in ids:
                if L - traci.vehicle.getLanePosition(v) <= NEAR_M and traci.vehicle.getSpeed(v) >= 0.1:
                    near[i] += 1
                if v.startswith("amb"):
                    if i in self.ns_idx:
                        amb_ns = 1.0
                    else:
                        amb_ew = 1.0
        cap = self.cap[tl]
        g = self.green[tl] if self.pending[tl] is None else self.pending[tl]
        phase = [1.0 if g == 0 else 0.0, 1.0 if g == 2 else 0.0,
                 1.0 if self.since_change[tl] >= self.min_green else 0.0,
                 min(self.since_change[tl], 120) / 120.0,
                 1.0 if self.pending[tl] is not None else 0.0]
        return np.concatenate([phase, np.clip(dens / cap, 0, 1), np.clip(queue / cap, 0, 1),
                               np.clip(near / (NEAR_M / 7.5), 0, 1), np.clip(speed, 0, 1.5),
                               [amb_ns, amb_ew]]).astype(np.float32)

    def queues(self, tl):
        """Halted vehicles on (NS, EW) approaches; used by max-pressure."""
        q = [traci.lane.getLastStepHaltingNumber(l) for l in self.lanes[tl]]
        return sum(q[i] for i in self.ns_idx), sum(q[i] for i in self.ew_idx)

    def _must_switch(self, tl):
        """Safety layer (active when max_green is set). Forces a switch when
        cars are waiting on the red road and either
          - the green road has had green for max_green seconds, or
          - the green road is completely empty (no vehicle anywhere on its
            incoming lanes) and min-green has passed.
        A trained model can never override these two rules."""
        ns_q, ew_q = self.queues(tl)
        red_waiting = ew_q if self.green[tl] == 0 else ns_q
        if red_waiting == 0:
            return False
        if self.since_change[tl] >= self.max_green:
            return True
        if self.since_change[tl] >= self.min_green:
            idx = self.ns_idx if self.green[tl] == 0 else self.ew_idx
            if all(traci.lane.getLastStepVehicleNumber(self.lanes[tl][i]) == 0 for i in idx):
                return True
        return False

    # ---- control ----
    def _apply(self, tl, action):
        want = GREEN_PHASES[int(action)]
        if self.pending[tl] is not None:
            return                                   # already changing
        # emergency preemption: an ambulance approaching on the axis we want
        # to switch to skips the minimum-green wait
        o_amb = self._ambulance_axis(tl) if self.preempt else (0.0, 0.0)
        urgent = (want == 0 and o_amb[0]) or (want == 2 and o_amb[1])
        if want != self.green[tl] and (self.since_change[tl] >= self.min_green or urgent):
            traci.trafficlight.setPhase(tl, YELLOW_OF[self.green[tl]])
            traci.trafficlight.setPhaseDuration(tl, 1e6)
            self.pending[tl] = want
            self.yellow_left[tl] = self.yellow

    def _sim_step(self):
        traci.simulationStep()
        self.t += 1
        self.metrics.update()
        if getattr(self, "on_step", None):
            self.on_step(self)
        if not self.controlled:
            return
        for tl in TLS_IDS:
            if self.pending[tl] is not None:
                self.yellow_left[tl] -= 1
                if self.yellow_left[tl] <= 0:
                    self.green[tl] = self.pending[tl]
                    self.pending[tl] = None
                    self.since_change[tl] = 0
                    traci.trafficlight.setPhase(tl, self.green[tl])
                    traci.trafficlight.setPhaseDuration(tl, 1e6)
            else:
                self.since_change[tl] += 1

    def step(self, actions):
        """actions: dict tl -> 0/1 (ignored when controlled=False)."""
        self.executed = dict(actions)
        if self.controlled:
            for tl, a in actions.items():
                if self.max_green and self.pending[tl] is None and self._must_switch(tl):
                    a = 1 if self.green[tl] == 0 else 0          # safety layer forces the switch
                self.executed[tl] = int(a)
                self._apply(tl, a)
        for _ in range(self.delta):
            self._sim_step()
        rewards = {}
        for tl in TLS_IDS:
            w = self._lane_wait(tl)
            rewards[tl] = (self.last_wait[tl] - w) / 100.0
            self.last_wait[tl] = w
        done = self.t >= self.sim_seconds
        return {tl: self._obs(tl) for tl in TLS_IDS}, rewards, done

    def finish(self):
        """Run until every vehicle has left (keeps the current policy's last
        settings), so trip-based metrics include every vehicle."""
        self.close()
        return self.metrics.summary()


class Metrics:
    """Network-wide metrics, sampled every simulated second."""

    def __init__(self):
        self.halting_sum = 0.0
        self.steps = 0
        self.depart = {}
        self.wait = {}
        self.trips = []           # (travel time, waiting time, is_ambulance)
        self.amb_wait = []

    def update(self):
        self.steps += 1
        ids = traci.vehicle.getIDList()
        halting = 0
        for v in ids:
            if traci.vehicle.getSpeed(v) < 0.1:
                halting += 1
            self.wait[v] = traci.vehicle.getAccumulatedWaitingTime(v)
        self.halting_sum += halting
        t = traci.simulation.getTime()
        for v in traci.simulation.getDepartedIDList():
            self.depart[v] = t
        for v in traci.simulation.getArrivedIDList():
            if v in self.depart:
                self.trips.append((t - self.depart.pop(v), self.wait.pop(v, 0.0), v.startswith("amb")))

    def summary(self):
        cars = [t for t in self.trips if not t[2]]
        amb = [t for t in self.trips if t[2]]
        return {
            "avg_wait_s": float(np.mean([w for _, w, _ in cars])) if cars else float("nan"),
            "avg_travel_s": float(np.mean([tt for tt, _, _ in cars])) if cars else float("nan"),
            "avg_halting": self.halting_sum / max(1, self.steps),
            "vehicles_done": len(cars),
            "vehicles_unfinished": len(self.depart),
            "ambulance_wait_s": float(np.mean([w for _, w, _ in amb])) if amb else float("nan"),
        }
