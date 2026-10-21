# test_incident_logic.py
# ============================================================
# Tests the ACCIDENT-detection logic in vision/vehicle_detector.py
# WITHOUT needing a video or YOLO: it feeds the detector simulated
# vehicle bounding boxes (30 fps, 1280x720) for scenarios where the
# correct answer is known.
#
#   python test_incident_logic.py
#
# What this proves:   the decision rules behave as designed
#                     (no alarm on normal traffic, alarm on a
#                     staged stall / collision).
# What it can't prove: how well YOLO + these rules do on REAL
#                     footage. For that you need real video.
# ============================================================

import sys
import os
import random

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vision.config import Config
from vision.vehicle_detector import VehicleDetector

W, H, FPS = 1280, 720, 30
random.seed(7)


def box(cx, cy, w, h, jitter=0.0):
    jx = random.gauss(0, jitter) if jitter else 0.0
    jy = random.gauss(0, jitter) if jitter else 0.0
    return [cx + jx - w / 2, cy + jy - h / 2, cx + jx + w / 2, cy + jy + h / 2]


def cross_traffic(t, n_h=3, n_v=3):
    """Vehicles continuously flowing through the intersection (wrapping)."""
    boxes = []
    for i in range(n_h):  # left -> right, two lanes
        x = (t * 8 + i * 520) % (W + 200) - 100
        y = 330 if i % 2 == 0 else 395
        boxes.append(box(x, y, 90, 50))
    for i in range(n_v):  # top -> bottom, two lanes
        y = (t * 6 + i * 330) % (H + 200) - 100
        x = 610 if i % 2 == 0 else 670
        boxes.append(box(x, y, 50, 90))
    return boxes


def run(frames_fn, seconds, jitter=0.0, duplicates=False, lane_regions=None):
    cfg = Config()
    det = VehicleDetector(cfg)
    det.set_fps(FPS)
    new_events = []
    for t in range(int(seconds * FPS)):
        boxes = frames_fn(t)
        if jitter:
            boxes = [[v + random.gauss(0, jitter) for v in b] for b in boxes]
        if duplicates:  # YOLO-style double detection of every vehicle
            boxes = boxes + [[b[0] + 3, b[1] + 2, b[2] + 6, b[3] + 4] for b in boxes]
        for inc in det._detect_accidents(boxes, (H, W, 3), lane_regions):
            if inc["new"]:
                new_events.append((round(t / FPS, 1), inc["type"]))
    return new_events


# ---------------- scenarios ----------------
def sc_normal(t):
    return cross_traffic(t)


def queue_cars(t, y_first=215, n=5, spacing=62):
    """Cars braking gradually (~3 s) into a bumper-to-bumper queue whose
    boxes overlap ~30% (like perspective occlusion), then stay still."""
    boxes = []
    for i in range(n):
        stop_y = y_first - i * spacing
        start_y = stop_y - 400
        t0 = i * 10                      # staggered arrival
        tt = max(0, t - t0)
        brake_frames = 90
        v0 = 400 * 2 / brake_frames      # constant decel from v0 to 0
        if tt < brake_frames:
            y = start_y + v0 * tt - (v0 / (2 * brake_frames)) * tt * tt
        else:
            y = stop_y
        boxes.append(box(640, y, 60, 90))
    return boxes


def sc_red_queue(t):
    return queue_cars(t) + cross_traffic(t, n_h=3, n_v=0)


def sc_stall(t):
    boxes = cross_traffic(t)
    t_stop = 5 * FPS
    x = min(740, -460 + 8 * t)               # drives in along y=360, stops at x=740
    boxes.append(box(x, 360, 90, 50))
    return boxes


def sc_collision(t):
    boxes = cross_traffic(t, n_h=0, n_v=0)
    t_hit = 4 * FPS
    ax = 700 - 10 * max(0, t_hit - t)        # A moves right at 10 px/frame
    ay = 360
    bx = 640
    by = 360 - 9 * max(0, t_hit - t)         # B moves down at 9 px/frame
    boxes.append(box(ax - 5, ay + 10, 90, 50))
    boxes.append(box(bx + 20, by - 15, 50, 90))
    boxes += cross_traffic(t + 77, n_h=1, n_v=1)  # other traffic far from the crash
    return boxes


def main():
    results = []

    def check(name, events, expect_types):
        got = [e[1] for e in events]
        ok = sorted(got) == sorted(expect_types)
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name:<46} expected {len(expect_types)}, got {len(got)} {events if got else ''}")

    print("Accident-logic scenario tests (simulated tracks, 30 fps)\n")
    check("1. normal flowing traffic", run(sc_normal, 40), [])
    check("2. red-light queue (overlapping, gradual stop)", run(sc_red_queue, 40), [])
    check("3. normal traffic + duplicate YOLO boxes", run(sc_normal, 40, duplicates=True), [])
    check("4. queue + cross traffic + 2px detection jitter", run(sc_red_queue, 40, jitter=2.0), [])
    check("5. staged stall in intersection (flow continues)", run(sc_stall, 25), ["stalled_in_intersection"])
    check("6. staged collision (abrupt stop, overlapping)", run(sc_collision, 20), ["possible_collision"])
    check("7. staged collision with 2px jitter", run(sc_collision, 20, jitter=2.0), ["possible_collision"])

    print(f"\n{sum(results)}/{len(results)} scenarios behaved correctly")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
