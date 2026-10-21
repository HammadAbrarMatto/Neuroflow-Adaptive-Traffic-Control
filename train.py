# train.py
# ============================================================
# NeuroFlow v2.1 training.
#
#   python train.py                    # 2 runs x 150 episodes, keeps the better (~20-40 min)
#   python train.py --runs 1           # one run only (half the time, slightly more luck)
#   python train.py --seed 5           # different random seeds (5 and 6)
#
# You can stop it any time with Ctrl+C: the best model so far is already
# saved, so evaluate.py works on it straight away.
#
# How a run works
# - Every episode is a fresh randomised hour of traffic (each flow scaled
#   0.7-2.0x, random arrival times), so the model sees quiet hours and
#   rush hours and can't memorise one day.
# - Exploration (random actions) falls from 100% to 5% over the first 30%
#   of episodes; after that the learning rate decays 1e-3 -> 1e-4, which
#   keeps late training steady instead of drifting.
# - Every 5 episodes the model is scored on 4 VALIDATION scenarios and a
#   snapshot is kept. At the end the 3 best snapshots are re-checked on 8
#   scenarios (2 of them heavy traffic) and the winner becomes
#   results/neuroflow_v2_best.pth.
# - The safety layer (60 s cap + no green on an empty road while others
#   wait) is active during training too, so the model learns with it.
# - TEST scenarios (evaluate.py) are never seen here.
# ============================================================

import os
import sys
import csv
import time
import shutil
import argparse

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from neuroflow.env import GridEnv, TLS_IDS, ROUTE_FILE, make_random_routes
from neuroflow.agent import Agent
from neuroflow.runner import DQNPolicy, FixedTimer, evaluate

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
ROUTE_DIR = os.path.join(RESULTS, "routes")

OBS_MODE = "rich"       # 39-number observation (see neuroflow/env.py)
DELTA = 5               # seconds between decisions
MAX_GREEN = 60          # safety cap, seconds


def scenarios(orig_seeds, rand_seeds, tag, scale=None):
    """Original traffic file with some SUMO seeds + randomised patterns
    (normal volume 0.8-1.25x, or a fixed heavier volume if scale is set)."""
    os.makedirs(ROUTE_DIR, exist_ok=True)
    sc = [(ROUTE_FILE, s) for s in orig_seeds]
    for s in rand_seeds:
        rng = (scale, scale) if scale else (0.8, 1.25)
        name = f"{tag}_{s}" + (f"_x{scale}" if scale else "")
        sc.append((make_random_routes(s, scale_range=rng, path=os.path.join(ROUTE_DIR, name + ".rou.xml")), s))
    return sc


def train_one(args, seed, out, val, recheck):
    agent = Agent(seed=seed, obs_mode=OBS_MODE, delta=DELTA, max_green=MAX_GREEN)
    base, _ = evaluate(FixedTimer(), val)
    b = base["avg_wait_s"]
    print(f"[seed {seed}] validation baseline (fixed timer): avg wait {b:.2f} s")

    snap_dir = os.path.splitext(out)[0] + "_snapshots"
    os.makedirs(snap_dir, exist_ok=True)
    log_path = os.path.splitext(out)[0] + "_training_log.csv"
    train_route = os.path.join(ROUTE_DIR, f"train_current_{os.getpid()}.rou.xml")
    log = open(log_path, "w", newline="")
    w = csv.writer(log)
    w.writerow(["episode", "epsilon", "learning_rate", "train_reward", "train_avg_wait_s", "loss",
                "val_avg_wait_s", "val_improvement_pct", "seconds"])

    snaps = []                                   # (val wait, episode, path)
    best = float("inf")
    explore_eps = max(1, int(args.episodes * 0.3))
    try:
        for ep in range(1, args.episodes + 1):
            t0 = time.time()
            eps = max(0.05, 1.0 - (ep - 1) / explore_eps)
            lr = 1e-3
            if ep > explore_eps:
                lr = 1e-3 + (1e-4 - 1e-3) * (ep - explore_eps) / max(1, args.episodes - explore_eps)
            agent.set_lr(lr)
            route = make_random_routes(1000 + ep, scale_range=(args.scale_min, args.scale_max), path=train_route)
            env = GridEnv(route_file=route, seed=1000 + ep, obs_mode=OBS_MODE, delta=DELTA,
                          max_green=MAX_GREEN)
            obs = env.reset()
            total_r, losses, done = 0.0, [], False
            while not done:
                acts = {tl: agent.act(obs[tl], eps) for tl in TLS_IDS}
                obs2, rew, done = env.step(acts)
                for tl in TLS_IDS:
                    # learn from what was actually done (the safety cap can override)
                    agent.memory.add(obs[tl], env.executed[tl], rew[tl], obs2[tl], float(done))
                    total_r += rew[tl]
                l = agent.learn()
                if l is not None:
                    losses.append(l)
                obs = obs2
            train_stats = env.finish()

            val_wait, val_imp = "", ""
            if ep % args.eval_every == 0 or ep == args.episodes:
                v, _ = evaluate(DQNPolicy(agent), val)
                val_wait = v["avg_wait_s"]
                val_imp = (b - val_wait) / b * 100
                path = os.path.join(snap_dir, f"ep{ep:03d}.pth")
                agent.save(path)
                snaps.append((val_wait, ep, path))
                tag = ""
                if val_wait < best:
                    best = val_wait
                    agent.save(out)
                    tag = "  <- best so far, saved"
                print(f"  validation: avg wait {val_wait:.2f} s ({val_imp:+.1f}% vs fixed){tag}")
                val_wait, val_imp = round(val_wait, 3), round(val_imp, 2)

            secs = time.time() - t0
            loss = float(np.mean(losses)) if losses else float("nan")
            print(f"Ep {ep:3d}/{args.episodes} | eps {eps:.2f} | lr {lr:.5f} | reward {total_r:7.1f} | "
                  f"train wait {train_stats['avg_wait_s']:6.2f} s | loss {loss:.4f} | {secs:.0f}s")
            w.writerow([ep, round(eps, 3), round(lr, 6), round(total_r, 2), round(train_stats["avg_wait_s"], 3),
                        round(loss, 5), val_wait, val_imp, round(secs, 1)])
            log.flush()
    except KeyboardInterrupt:
        print("\nStopped early (Ctrl+C). Keeping the best model so far.")
    finally:
        log.close()
        try:
            os.remove(train_route)
        except OSError:
            pass

    # re-check the 3 best snapshots on 8 scenarios, so one lucky validation
    # score can't decide the final model
    snaps.sort()
    if len(snaps) > 1:
        print(f"\n[seed {seed}] re-checking the top {min(3, len(snaps))} snapshots on {len(recheck)} scenarios ...")
        scored = []
        for _, ep, path in snaps[:3]:
            r, _ = evaluate(DQNPolicy(Agent.from_file(path)), recheck)
            scored.append((r["avg_wait_s"], ep, path))
            print(f"  episode {ep:3d}: avg wait {r['avg_wait_s']:.2f} s")
        scored.sort()
        shutil.copyfile(scored[0][2], out)
        print(f"  chosen: episode {scored[0][1]}")
        return scored[0][0], log_path
    if snaps:
        r, _ = evaluate(DQNPolicy(Agent.from_file(out)), recheck)
        return r["avg_wait_s"], log_path
    return float("nan"), log_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--runs", type=int, default=2, help="independent runs; keeps the best on the re-check")
    p.add_argument("--out", default=os.path.join(RESULTS, "neuroflow_v2_best.pth"))
    p.add_argument("--scale-min", type=float, default=0.7, help="lightest training traffic (x normal)")
    p.add_argument("--scale-max", type=float, default=2.0, help="heaviest training traffic (x normal)")
    args = p.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    val = scenarios([7], [501, 502, 503], "val")
    # re-check set: the 4 validation scenarios + 2 more at normal volume
    # + 2 heavy ones (1.6x and 2x), so the kept model also handles rush hour
    recheck = (val + scenarios([8], [504], "val") + scenarios([], [505], "val", scale=1.6)
               + scenarios([], [506], "val", scale=2.0))

    if args.runs == 1:
        score, log_path = train_one(args, args.seed, args.out, val, recheck)
    else:
        results = []
        for k in range(args.runs):
            seed = args.seed + k
            out_k = os.path.splitext(args.out)[0] + f"_seed{seed}.pth"
            print(f"\n===== run {k + 1}/{args.runs} (seed {seed}) =====")
            results.append(train_one(args, seed, out_k, val, recheck) + (out_k, seed))
        results.sort(key=lambda r: r[0])
        score, log_path, best_path, seed = results[0]
        shutil.copyfile(best_path, args.out)
        shutil.copyfile(log_path, os.path.splitext(args.out)[0] + "_training_log.csv")
        print(f"\nBest run: seed {seed}")

    if not os.path.exists(args.out):
        sys.exit("No model was saved (training stopped before the first validation check).")
    fx, _ = evaluate(FixedTimer(), recheck)
    f = fx["avg_wait_s"]
    print(f"\nFinal model: avg wait {score:.2f} s on the 8 re-check scenarios (2 heavy) "
          f"({(f - score) / f * 100:+.1f}% vs fixed timer {f:.2f} s)")
    print(f"Saved: {args.out}")
    print("Next: python evaluate.py")


if __name__ == "__main__":
    main()
