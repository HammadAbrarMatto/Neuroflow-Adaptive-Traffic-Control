# view_comparison.py
# ============================================================
# Watch the normal fixed-timer traffic lights and NeuroFlow run the SAME
# traffic side by side on the real 2x2 road grid. Every dot is a real
# SUMO vehicle at its real position (blue = moving, orange = stopped,
# white with a red ring = ambulance). Opens a window on your machine (works from VS Code).
#
#   python view_comparison.py                   # record both runs, then play
#   python view_comparison.py --reuse           # replay the last recording instantly
#   python view_comparison.py --seconds 1200    # shorter recording
#   python view_comparison.py --save results/comparison.mp4
#   python view_comparison.py --scenario random --seed 9003
#
# Keys:  SPACE pause | + / - speed | a / d jump -/+ 30 s | r restart | q / ESC quit
# ============================================================

import os
import sys
import json
import argparse

import numpy as np
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def require_model(path):
    """Stop with a clear message if the trained model doesn't exist yet."""
    if not os.path.exists(path):
        sys.exit(f"\nNo trained model found at:\n  {path}\n\n"
                 "Train one first:\n  python train.py\n"
                 "(about 10-25 minutes; the best model is saved automatically)\n")

# ---- colours (BGR) ----
BG = (24, 24, 28)
ROAD = (70, 70, 78)
LANE_EDGE = (95, 95, 104)
TEXT = (236, 236, 240)
MUTED = (150, 150, 158)
MOVING = (240, 170, 80)
STOPPED = (40, 150, 255)
AMBULANCE = (70, 70, 245)
LIGHT = {"G": (110, 220, 110), "g": (110, 220, 110), "y": (40, 200, 255), "r": (80, 80, 235)}
GOOD = (130, 230, 130)
FONT = cv2.FONT_HERSHEY_SIMPLEX

PANEL = 560          # pixels per side for the 600 m x 600 m network
WORLD = 600.0


# ------------------------------------------------------------- recording
def record(policy, route, seed, seconds):
    from neuroflow.env import GridEnv, TLS_IDS, traci

    env = GridEnv(route_file=route, seed=seed, sim_seconds=seconds,
                  controlled=policy.controlled, preempt=getattr(policy, "preempt", False),
                  obs_mode=getattr(policy, "obs_mode", "basic"), delta=getattr(policy, "delta", 5),
                  max_green=getattr(policy, "max_green", None))
    frames = []

    def on_step(e):
        cars = []
        for v in traci.vehicle.getIDList():
            x, y = traci.vehicle.getPosition(v)
            kind = 2 if v.startswith("amb") else (1 if traci.vehicle.getSpeed(v) < 0.1 else 0)
            cars.append([round(x, 1), round(y, 1), kind])
        lights = {}
        for tl in TLS_IDS:
            st = traci.trafficlight.getRedYellowGreenState(tl)
            lights[tl] = st[0] + st[5]          # N-S signal, E-W signal
        frames.append({"cars": cars, "lights": lights})

    env.on_step = on_step
    obs = env.reset()
    shapes = []
    for lane in traci.lane.getIDList():
        if not lane.startswith(":"):
            shapes.append([[round(x, 1), round(y, 1)] for x, y in traci.lane.getShape(lane)])
    try:
        done = False
        while not done:
            obs, _, done = env.step(policy.act(obs, env))
        stats = env.finish()
    finally:
        env.close()
    return frames, stats, shapes


def make_recording(args):
    from neuroflow.env import ROUTE_FILE, make_random_routes
    from neuroflow.agent import Agent
    from neuroflow.runner import FixedTimer, DQNPolicy, EmergencyPreempt

    if args.scenario == "original":
        route = ROUTE_FILE
    else:
        os.makedirs(os.path.join(RESULTS, "routes"), exist_ok=True)
        route = make_random_routes(args.seed, path=os.path.join(RESULTS, "routes", f"view_{args.seed}.rou.xml"))
    agent = Agent.from_file(args.model)
    neuro = EmergencyPreempt(DQNPolicy(agent))
    print(f"Recording {args.seconds} s of traffic ({args.scenario}, seed {args.seed}) ...")
    fx, fx_stats, shapes = record(FixedTimer(), route, args.seed, args.seconds)
    print(f"  Fixed timer done  (avg wait {fx_stats['avg_wait_s']:.2f} s per vehicle)")
    nf, nf_stats, _ = record(neuro, route, args.seed, args.seconds)
    print(f"  NeuroFlow done    (avg wait {nf_stats['avg_wait_s']:.2f} s per vehicle)")
    data = {"scenario": args.scenario, "seed": args.seed, "shapes": shapes,
            "fixed": {"frames": fx, "stats": fx_stats},
            "neuroflow": {"frames": nf, "stats": nf_stats}}
    os.makedirs(os.path.dirname(args.data) or ".", exist_ok=True)
    with open(args.data, "w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(f"  Saved {args.data}  (replay later with --reuse)")
    return data


# ------------------------------------------------------------- drawing
def to_px(x, y, x0, y0):
    s = PANEL / WORLD
    return int(x0 + x * s), int(y0 + PANEL - y * s)


def put(img, text, org, scale=0.6, color=TEXT, thick=1):
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def build_background(shapes, x0, y0):
    layer = np.zeros((PANEL, PANEL, 3), np.uint8)
    layer[:] = (32, 32, 37)
    for pts in shapes:
        p = [to_px(x, y, 0, 0) for x, y in pts]
        for a, b in zip(p, p[1:]):
            cv2.line(layer, a, b, ROAD, 9, cv2.LINE_AA)
    for pts in shapes:
        p = [to_px(x, y, 0, 0) for x, y in pts]
        for a, b in zip(p, p[1:]):
            cv2.line(layer, a, b, LANE_EDGE, 1, cv2.LINE_AA)
    return layer


JUNCTIONS = {"A0": (200, 200), "A1": (200, 400), "B0": (400, 200), "B1": (400, 400)}


def draw_panel(img, bg, frame, x0, y0, title):
    img[y0:y0 + PANEL, x0:x0 + PANEL] = bg
    for tl, (jx, jy) in JUNCTIONS.items():
        ns, ew = frame["lights"][tl]
        cx, cy = to_px(jx, jy, x0, y0)
        for dx, dy, sig in ((0, -22, ns), (0, 22, ns), (22, 0, ew), (-22, 0, ew)):
            cv2.circle(img, (cx + dx, cy + dy), 6, LIGHT.get(sig, MUTED), -1, cv2.LINE_AA)
        put(img, tl, (cx + 12, cy - 12), 0.45, MUTED)
    for x, y, kind in frame["cars"]:
        if kind == 2:   # ambulance: white dot with a red ring
            cv2.circle(img, to_px(x, y, x0, y0), 9, AMBULANCE, -1, cv2.LINE_AA)
            cv2.circle(img, to_px(x, y, x0, y0), 6, (255, 255, 255), -1, cv2.LINE_AA)
        else:
            color = STOPPED if kind == 1 else MOVING
            cv2.circle(img, to_px(x, y, x0, y0), 5, color, -1, cv2.LINE_AA)
    put(img, title, (x0, y0 - 14), 0.8, TEXT, 2)


class Running:
    def __init__(self, frames):
        self.stopped = [sum(1 for c in f["cars"] if c[2] == 1) for f in frames]
        self.cum = np.cumsum(self.stopped)

    def avg(self, i):
        return self.cum[i] / (i + 1)


def render(i, data, bg, speed, paused):
    W, H = 2 * PANEL + 60, PANEL + 230
    img = np.full((H, W, 3), BG, np.uint8)
    top = 50
    fx, nf = data["fixed"], data["neuroflow"]
    xl, xr = 20, 40 + PANEL
    draw_panel(img, bg, fx["frames"][i], xl, top, "Normal traffic lights (fixed 42 s)")
    draw_panel(img, bg, nf["frames"][i], xr, top, "NeuroFlow (AI)")

    sy = top + PANEL + 30
    for x, run in ((xl, data["_run_fx"]), (xr, data["_run_nf"])):
        put(img, f"Stopped now: {run.stopped[i]}", (x, sy), 0.62)
        put(img, f"Avg stopped so far: {run.avg(i):.2f}", (x + 210, sy), 0.62)

    a, b = fx["stats"]["avg_wait_s"], nf["stats"]["avg_wait_s"]
    put(img, f"Average wait per vehicle -> normal: {a:.1f} s   NeuroFlow: {b:.1f} s   "
             f"({(a - b) / a * 100:.0f}% less waiting)", (xl, sy + 44), 0.7, GOOD, 2)
    n = len(fx["frames"])
    put(img, f"t = {i // 60:02d}:{i % 60:02d} / {n // 60:02d}:{n % 60:02d}   speed {speed}x   "
             f"{'PAUSED' if paused else 'playing'}   scenario {data['scenario']} seed {data['seed']}",
        (xl, sy + 80), 0.55, MUTED)
    put(img, "blue = moving   orange = stopped   white/red ring = ambulance   "
             "SPACE pause | +/- speed | a/d -/+30 s | r restart | q quit", (xl, sy + 108), 0.5, MUTED)
    return img


# ------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.path.join(RESULTS, "neuroflow_v2_best.pth"))
    p.add_argument("--scenario", choices=["original", "random"], default="original")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--seconds", type=int, default=3600)
    p.add_argument("--data", default=os.path.join(RESULTS, "comparison_recording.json"))
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--save", default=None, help="write an .mp4")
    p.add_argument("--save-speed", type=int, default=4, help="simulated seconds per video frame")
    p.add_argument("--png", default=None, help="save one snapshot")
    p.add_argument("--png-time", type=int, default=600)
    p.add_argument("--no-window", action="store_true")
    args = p.parse_args()

    if args.reuse and os.path.exists(args.data):
        with open(args.data) as f:
            data = json.load(f)
        print(f"Loaded {args.data}")
    else:
        if args.reuse:
            print(f"No saved recording at {args.data}; recording a new one.")
        require_model(args.model)
        data = make_recording(args)

    n = min(len(data["fixed"]["frames"]), len(data["neuroflow"]["frames"]))
    data["_run_fx"] = Running(data["fixed"]["frames"][:n])
    data["_run_nf"] = Running(data["neuroflow"]["frames"][:n])
    bg = build_background(data["shapes"], 0, 0)

    if args.png:
        cv2.imwrite(args.png, render(min(args.png_time, n - 1), data, bg, 1, False))
        print(f"Saved snapshot {args.png}")
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        probe = render(0, data, bg, args.save_speed, False)
        vw = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 25,
                             (probe.shape[1], probe.shape[0]))
        for i in range(0, n, args.save_speed):
            vw.write(render(i, data, bg, args.save_speed, False))
        vw.release()
        print(f"Saved video {args.save}")
    if args.no_window:
        return

    speeds = [1, 2, 4, 8, 16, 32]
    si, i, paused = 2, 0, False
    name = "NeuroFlow vs normal traffic lights"
    cv2.namedWindow(name, cv2.WINDOW_AUTOSIZE)
    while True:
        cv2.imshow(name, render(i, data, bg, speeds[si], paused))
        key = cv2.waitKey(33) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key in (ord("+"), ord("=")):
            si = min(len(speeds) - 1, si + 1)
        elif key in (ord("-"), ord("_")):
            si = max(0, si - 1)
        elif key == ord("r"):
            i, paused = 0, False
        elif key == ord("d"):
            i = min(n - 1, i + 30)
        elif key == ord("a"):
            i = max(0, i - 30)
        if not paused:
            i = min(n - 1, i + speeds[si])
        try:
            if cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
