# evaluate.py
# ============================================================
# NeuroFlow v2 -- held-out test.
#
#   python evaluate.py
#   python evaluate.py --model results/neuroflow_v2_best.pth
#
# Test scenarios are NEVER used in training or for choosing the model:
#   A) the project's original traffic file (sumo_env/intersection.rou.xml)
#      with 5 different SUMO seeds (driver behaviour differs per seed)
#   B) 10 randomised traffic patterns (volumes 0.8-1.25x, random arrivals)
#
# Controllers compared, all run identically (full hour, then until every
# vehicle has finished its trip):
#   Fixed timer (42 s)  -- the 'normal traffic light' in the network file
#   Random              -- coin flip every 5 s (sanity check)
#   Max-pressure (rule) -- a well-known hand-designed adaptive controller
#   Actuated (hand-tuned rule) -- gap-out actuated control using the same
#                          rich sensor information as NeuroFlow
#   NeuroFlow (DQN)     -- the trained model on its own
#   NeuroFlow + ambulance priority -- the full system (DQN + emergency
#                          preemption): this is the headline row
#
# Main metric: average waiting time per vehicle (seconds), over all trips.
# ============================================================

import os
import sys
import json
import random
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neuroflow.env import ROUTE_FILE, make_random_routes
from neuroflow.agent import Agent
from neuroflow.runner import FixedTimer, MaxPressure, Actuated, DQNPolicy, EmergencyPreempt, run_policy, TLS_IDS

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def require_model(path):
    """Stop with a clear message if the trained model doesn't exist yet."""
    if not os.path.exists(path):
        sys.exit(f"\nNo trained model found at:\n  {path}\n\n"
                 "Train one first:\n  python train.py\n"
                 "(about 10-25 minutes; the best model is saved automatically)\n")


class RandomPolicy:
    name = "Random (coin flip)"
    controlled = True

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, obs, env):
        return {tl: self.rng.randint(0, 1) for tl in TLS_IDS}


def test_scenarios():
    route_dir = os.path.join(RESULTS, "routes")
    os.makedirs(route_dir, exist_ok=True)
    a = [("original", ROUTE_FILE, s) for s in (101, 102, 103, 104, 105)]
    b = [("randomised", make_random_routes(s, path=os.path.join(route_dir, f"test_{s}.rou.xml")), s)
         for s in range(9001, 9011)]
    return a + b


def rush_hour(final):
    """Same randomised test patterns at 2x and 3x the normal volume:
    heavier than anything in validation, up to 1.5x above training."""
    route_dir = os.path.join(RESULTS, "routes")
    ctrls = [FixedTimer(), Actuated(), final]
    out = {}
    print("C) Rush hour: test patterns 9001-9005 at 2x and 3x normal traffic")
    print(f"  {'traffic':<9}{'controller':<34}{'avg wait':>10}{'vs fixed':>10}{'unfinished':>12}")
    for scale in (2.0, 3.0):
        sc = [(make_random_routes(s, scale_range=(scale, scale),
                                  path=os.path.join(route_dir, f"test_{s}_x{scale}.rou.xml")), s)
              for s in range(9001, 9006)]
        out[f"x{scale}"] = {}
        for c in ctrls:
            rows = [run_policy(c, r, s) for r, s in sc]
            out[f"x{scale}"][c.name] = {"avg_wait_s": float(np.mean([r["avg_wait_s"] for r in rows])),
                                       "unfinished": int(sum(r["vehicles_unfinished"] for r in rows))}
        b = out[f"x{scale}"][ctrls[0].name]["avg_wait_s"]
        for c in ctrls:
            r = out[f"x{scale}"][c.name]
            print(f"  {f'{scale:g}x':<9}{c.name:<34}{r['avg_wait_s']:>8.2f} s{(b - r['avg_wait_s']) / b * 100:>+9.1f}%"
                  f"{r['unfinished']:>12}")
    print()
    return out


def summarise(rows):
    return {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(RESULTS, "neuroflow_v2_best.pth"))
    p.add_argument("--out", default=os.path.join(RESULTS, "test_results_v2.json"))
    p.add_argument("--no-heavy", action="store_true", help="skip the rush-hour (2x/3x traffic) section")
    args = p.parse_args()
    require_model(args.model)

    agent = Agent.from_file(args.model)
    final = EmergencyPreempt(DQNPolicy(agent, name="NeuroFlow"))
    controllers = [FixedTimer(), RandomPolicy(), MaxPressure(), Actuated(), DQNPolicy(agent), final]
    scenarios = test_scenarios()
    print(f"Model: {args.model}")
    print(f"Testing {len(controllers)} controllers on {len(scenarios)} held-out scenarios ...\n")

    results = {}
    for c in controllers:
        per = {"original": [], "randomised": []}
        for group, route, seed in scenarios:
            per[group].append(run_policy(c, route, seed))
        results[c.name] = {g: summarise(rows) for g, rows in per.items()}
        results[c.name]["all"] = summarise(per["original"] + per["randomised"])
        results[c.name]["per_scenario_wait"] = [r["avg_wait_s"] for r in per["original"] + per["randomised"]]

    base = results["Fixed timer (42 s)"]
    for group, title in (("original", "A) Original traffic file, 5 seeds"),
                         ("randomised", "B) 10 randomised traffic patterns"),
                         ("all", "ALL 15 held-out scenarios")):
        print(f"{title}")
        print(f"  {'controller':<34}{'avg wait':>10}{'vs fixed':>10}{'travel':>9}{'queue':>8}{'ambulance':>11}")
        b = base[group]["avg_wait_s"]
        for name, r in results.items():
            g = r[group]
            print(f"  {name:<34}{g['avg_wait_s']:>8.2f} s{(b - g['avg_wait_s']) / b * 100:>+9.1f}%"
                  f"{g['avg_travel_s']:>8.1f}s{g['avg_halting']:>8.2f}{g['ambulance_wait_s']:>9.1f} s")
        print()

    dqn = np.array(results[final.name]["per_scenario_wait"])
    fx = np.array(base["per_scenario_wait"])
    mp = np.array(results["Max-pressure (rule)"]["per_scenario_wait"])
    ac = np.array(results["Actuated (hand-tuned rule)"]["per_scenario_wait"])
    imp = (fx - dqn) / fx * 100
    print(f"{final.name} vs fixed timer, per scenario: min {imp.min():+.1f}%  median {np.median(imp):+.1f}%  "
          f"max {imp.max():+.1f}%   (better in {int((dqn < fx).sum())}/{len(fx)} scenarios)")
    print(f"{final.name} vs max-pressure: better in {int((dqn < mp).sum())}/{len(mp)} scenarios, "
          f"mean {((mp - dqn) / mp * 100).mean():+.1f}%")
    print(f"{final.name} vs actuated rule: better in {int((dqn < ac).sum())}/{len(ac)} scenarios, "
          f"mean {((ac - dqn) / ac * 100).mean():+.1f}%")

    if not args.no_heavy:
        heavy = rush_hour(final)
        results["_rush_hour"] = heavy

    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
