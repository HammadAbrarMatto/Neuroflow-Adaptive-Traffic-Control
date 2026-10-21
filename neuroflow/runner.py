# neuroflow/runner.py
# ============================================================
# Runs one controller on one scenario and returns network metrics.
# Every controller is measured identically: the simulation runs the full
# hour, then keeps going under the same controller until every vehicle
# has finished its trip, so no controller looks good by leaving cars stuck.
# ============================================================

import numpy as np

from neuroflow.env import GridEnv, TLS_IDS, traci


class FixedTimer:
    """The 'normal traffic light': SUMO's own static program from the
    network file (42 s green, 3 s amber, each direction)."""
    name = "Fixed timer (42 s)"
    controlled = False

    def act(self, obs, env):
        return {}


class MaxPressure:
    """Classic adaptive rule (Varaiya 2013): give green to the axis whose
    approaching queue minus its downstream queue is larger."""
    name = "Max-pressure (rule)"
    controlled = True

    def act(self, obs, env):
        acts = {}
        for tl in TLS_IDS:
            ns, ew = env.queues(tl)
            acts[tl] = 0 if ns >= ew else 1
        return acts


class Actuated:
    """Hand-tuned vehicle-actuated control (how many modern adaptive
    signals work): keep the green while cars are still arriving on it,
    switch when it has emptied and someone waits on the red road, or when
    the red road's demand clearly outweighs the green one. Uses the same
    rich information as NeuroFlow, so it shows what careful hand-tuning
    reaches without learning."""
    name = "Actuated (hand-tuned rule)"
    controlled = True
    obs_mode = "rich"
    delta = 5

    def act(self, obs, env):
        acts = {}
        for tl in TLS_IDS:
            o = obs[tl]
            queue, near = o[13:21], o[21:29]
            ns_green = o[0] == 1
            g, r = (env.ns_idx, env.ew_idx) if ns_green else (env.ew_idx, env.ns_idx)
            green_demand = near[g].sum() + queue[g].sum()
            red_demand = queue[r].sum() + near[r].sum()
            switch = (red_demand > 0 and green_demand < 0.05) or red_demand > 3 * green_demand + 0.3
            keep = 0 if ns_green else 1
            acts[tl] = (1 - keep) if switch else keep
        return acts


class EmergencyPreempt:
    """Wraps any adaptive controller: when an ambulance is approaching a
    junction on the axis that currently has red, that junction switches to
    it at once (skipping the minimum green). Otherwise the wrapped
    controller decides."""
    controlled = True
    preempt = True

    def __init__(self, inner):
        self.inner = inner
        self.name = inner.name + " + ambulance priority"
        self.obs_mode = getattr(inner, "obs_mode", "basic")
        self.delta = getattr(inner, "delta", 5)
        self.max_green = getattr(inner, "max_green", None)

    def act(self, obs, env):
        acts = self.inner.act(obs, env)
        for tl in TLS_IDS:
            amb_ns, amb_ew = env._ambulance_axis(tl)
            if amb_ns and not amb_ew:
                acts[tl] = 0
            elif amb_ew and not amb_ns:
                acts[tl] = 1
        return acts


class DQNPolicy:
    """Greedy policy of one trained network, or of several (an ensemble:
    their Q-values are averaged, which smooths out each one's mistakes)."""
    name = "NeuroFlow (DQN)"
    controlled = True

    def __init__(self, agent, name=None):
        self.agents = agent if isinstance(agent, (list, tuple)) else [agent]
        self.obs_mode = self.agents[0].obs_mode
        self.delta = self.agents[0].delta
        self.max_green = getattr(self.agents[0], "max_green", None)
        if name:
            self.name = name

    def act(self, obs, env):
        import torch
        with torch.no_grad():
            x = torch.as_tensor(np.stack([obs[tl] for tl in TLS_IDS]))
            q = sum(a.q(x) for a in self.agents)
        return {tl: int(q[i].argmax()) for i, tl in enumerate(TLS_IDS)}


def run_policy(policy, route_file, seed, sim_seconds=3600, max_extra=1800):
    env = GridEnv(route_file=route_file, seed=seed, sim_seconds=sim_seconds,
                  controlled=policy.controlled, preempt=getattr(policy, "preempt", False),
                  obs_mode=getattr(policy, "obs_mode", "basic"), delta=getattr(policy, "delta", 5),
                  max_green=getattr(policy, "max_green", None))
    obs = env.reset()
    try:
        done = False
        while not done:
            obs, _, done = env.step(policy.act(obs, env))
        # drain: keep controlling until all vehicles have arrived
        extra = 0
        while traci.simulation.getMinExpectedNumber() > 0 and extra < max_extra:
            obs, _, _ = env.step(policy.act(obs, env))
            extra += env.delta
        return env.finish()
    finally:
        env.close()


def evaluate(policy, scenarios):
    """scenarios: list of (route_file, seed). Returns mean of each metric."""
    rows = [run_policy(policy, r, s) for r, s in scenarios]
    keys = rows[0].keys()
    return {k: float(np.nanmean([r[k] for r in rows])) for k in keys}, rows
