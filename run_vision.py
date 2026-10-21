# run_vision.py
# ============================================================
# Runs vision/vehicle_detector.py's VehicleDetector on a video file
# (or webcam) and writes an annotated video with a stats table on the
# LEFT side: vehicles in frame by type, vehicles by approach, and
# running totals of emergency vehicles, accidents and red-light runners.
#
# Usage:
#   python run_vision.py --source intersection.mp4
#   python run_vision.py --source intersection.mp4 --phase NS_GREEN
#   python run_vision.py --source intersection.mp4 --conf 0.5 --model yolov8n.pt   # faster, misses far more
#   python run_vision.py --source intersection.mp4 --intersection 400,250,880,470
#
# --phase         traffic light state to test red-light running against.
#                 Without it that row shows OFF (it can't know the light).
# --conf/--model  detection confidence and YOLO weights. Defaults (config.py):
#                 yolov8s, conf 0.25, 1280 px -- measured to miss far fewer
#                 vehicles than yolov8n at conf 0.5 (28% vs 69% missed).
# --intersection  pixel box x1,y1,x2,y2 of the junction, used by the
#                 "stalled vehicle" accident rule.
# ============================================================

import sys
import os
import argparse
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from vision.config import Config
from vision.vehicle_detector import VehicleDetector
from vision.overlay import (draw_stats_panel, draw_incident_boxes, CLASS_COLORS,
                            WHITE, GRAY, RED, AMBER, GREEN)


class EventCounter:
    """Counts distinct events: a new event starts when something is seen
    again after being absent for more than `hold` frames."""

    def __init__(self, hold):
        self.hold = hold
        self.total = 0
        self.last_seen = -10 ** 9

    def update(self, present, frame_idx):
        if present:
            if frame_idx - self.last_seen > self.hold:
                self.total += 1
            self.last_seen = frame_idx


def fmt_time(seconds):
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="intersection.mp4")
    parser.add_argument("--phase", default=None,
                        help="NS_GREEN, NS_YELLOW, EW_GREEN or EW_YELLOW")
    parser.add_argument("--intersection", default=None, help="x1,y1,x2,y2 in pixels")
    parser.add_argument("--conf", type=float, default=None, help="detection confidence (default from config)")
    parser.add_argument("--model", default=None, help="YOLO weights, e.g. yolov8s.pt")
    parser.add_argument("--output", default="results/vision_output.mp4")
    args = parser.parse_args()

    config = Config()
    if args.conf is not None:
        config.YOLO_CONFIDENCE = args.conf
    if args.model:
        config.YOLO_MODEL = args.model

    lane_regions = None
    if args.intersection:
        x1, y1, x2, y2 = [float(v) for v in args.intersection.split(",")]
        lane_regions = {"intersection": (x1, y1, x2, y2)}

    detector = VehicleDetector(config)

    source = 0 if args.source == "0" else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open source: {args.source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    detector.set_fps(fps)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                             int(fps), (width, height))

    emergency_events = EventCounter(hold=int(fps))
    violation_events = {d: EventCounter(hold=int(2 * fps)) for d in ("north", "south", "east", "west")}
    accident_total = 0
    peak_vehicles = 0
    frame_count = 0

    print(f"Processing {args.source} ({fps:.0f} fps) | conf={config.YOLO_CONFIDENCE} | model={config.YOLO_MODEL}")
    print(f"Red-light check: {args.phase or 'OFF (pass --phase to enable)'}")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1
        t_sec = frame_count / fps

        counts, emergency, annotated, accidents, violations = detector.process_frame(
            frame, lane_regions=lane_regions, traffic_phase=args.phase)

        accident_total += sum(1 for a in accidents if a.get("new"))
        emergency_events.update(emergency, frame_count)
        for v in violations:
            violation_events[v["direction"]].update(True, frame_count)
        violation_total = sum(c.total for c in violation_events.values())

        for a in accidents:
            if a.get("new"):
                print(f"  {fmt_time(t_sec)}  NEW incident: {a['type']}")

        draw_incident_boxes(annotated, accidents, "ACCIDENT")
        draw_incident_boxes(annotated, violations, "RED LIGHT", AMBER)

        cc = detector.last_class_counts
        in_frame = sum(cc.values())
        peak_vehicles = max(peak_vehicles, in_frame)
        accident_now = len(accidents)

        sections = [
            ("VEHICLES IN FRAME", [
                ("Cars", str(cc["car"]), CLASS_COLORS["car"]),
                ("Motorcycles", str(cc["motorcycle"]), CLASS_COLORS["motorcycle"]),
                ("Buses", str(cc["bus"]), CLASS_COLORS["bus"]),
                ("Trucks", str(cc["truck"]), CLASS_COLORS["truck"]),
                ("Total", str(in_frame), WHITE),
            ]),
            ("BY APPROACH", [
                ("North / South", f"{counts['north']} / {counts['south']}", WHITE),
                ("East / West", f"{counts['east']} / {counts['west']}", WHITE),
            ]),
            ("EVENTS SO FAR", [
                ("Emergency vehicle", str(emergency_events.total),
                 AMBER if emergency else (RED if emergency_events.total else GREEN)),
                ("Accidents", str(accident_total),
                 RED if accident_now or accident_total else GREEN),
                ("Red-light runners",
                 str(violation_total) if args.phase else "OFF",
                 (RED if violation_total else GREEN) if args.phase else GRAY),
            ]),
        ]
        draw_stats_panel(annotated, "NEUROFLOW VISION",
                         f"{fmt_time(t_sec)}   frame {frame_count}", sections)

        writer.write(annotated)
        if frame_count % 120 == 0:
            print(f"  ...{frame_count} frames")

    cap.release()
    writer.release()
    print(f"\nDone. {frame_count} frames ({fmt_time(frame_count / fps)}).")
    print(f"  Peak vehicles in one frame: {peak_vehicles}")
    print(f"  Emergency events: {emergency_events.total} | Accidents: {accident_total} | "
          f"Red-light runners: {sum(c.total for c in violation_events.values()) if args.phase else 'OFF'}")
    print(f"  Annotated video: {args.output}")


if __name__ == "__main__":
    main()
