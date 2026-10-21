# vision/vehicle_detector.py
# ============================================================
# VEHICLE DETECTOR USING YOLOv8
# This module handles the Computer Vision side of NeuroFlow.
# It processes camera frames to count vehicles, detect emergency
# vehicles, flag possible accidents and catch red-light running.
#
# In simulation mode: reads from SUMO directly (more accurate)
# In real deployment: processes actual camera footage
# ============================================================

import math
from collections import deque

import numpy as np
import cv2

from vision.overlay import draw_clean_boxes

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    print("⚠️  YOLOv8 not found. Run: pip install ultralytics")


class VehicleDetector:
    """
    Detects and counts vehicles in camera frames using YOLOv8.

    The detector outputs:
    - Vehicle counts per lane/direction
    - Whether an emergency vehicle is present
    - Possible accidents (strict, temporal heuristic -- see _detect_accidents)
    - Red-light-running violations
    - Bounding boxes for visualization

    Usage:
        detector = VehicleDetector(config)
        detector.set_fps(video_fps)     # accident rules are defined in seconds
        counts, emergency, annotated, accidents, violations = detector.process_frame(frame)
    """

    # COCO dataset class IDs for vehicles
    VEHICLE_CLASS_IDS = {
        2: "car",
        3: "motorcycle",
        5: "bus",
        7: "truck",
    }

    # Emergency vehicle detection (by size/color heuristics or fine-tuned model)
    EMERGENCY_COLORS = {
        "red_blue_flash": "ambulance",  # Detected by flashing lights
    }

    def __init__(self, config):
        self.config = config
        self.model = None
        self._load_model()

        # Track detection history for smoothing
        self.detection_history = []
        self.history_size = 5  # Average over last 5 frames

        # ---- Incident (accident) detection state ----
        # v2: a small persistent tracker + strict, time-based rules. The
        # first version flagged single-frame stalls / box overlaps and
        # produced false alarms on ordinary traffic (red-light queues,
        # perspective occlusion, duplicate YOLO boxes).
        self.fps = float(getattr(config, "VIDEO_FPS", 30.0))
        self.STALL_SECONDS = 4.0      # stopped inside intersection this long
        self.COLLISION_SECONDS = 1.5  # overlapping + both stationary this long
        self.WARMUP_SECONDS = 1.0     # ignore the first moments of a clip
        self._tracks = {}
        self._next_track_id = 1
        self._frame_idx = 0
        self._pair_frames = {}
        self._reported = set()
        self.accident_events = []
        self.violation_events = []
        self.last_class_counts = {name: 0 for name in self.VEHICLE_CLASS_IDS.values()}

    def set_fps(self, fps):
        """Tell the detector the video frame rate (rules are in seconds)."""
        if fps and fps > 0:
            self.fps = float(fps)

    def _load_model(self):
        """Load YOLOv8 model (downloads automatically on first run)."""
        if not YOLO_AVAILABLE:
            print("⚠️  Running without YOLOv8 (mock detection mode)")
            return

        try:
            print(f"📥 Loading YOLOv8 model: {self.config.YOLO_MODEL}")
            print("   (downloads once on first run: yolov8n ~6 MB, yolov8s ~22 MB)")
            self.model = YOLO(self.config.YOLO_MODEL)
            print("✅ YOLOv8 model loaded successfully")
        except Exception as e:
            print(f"⚠️  Could not load YOLO model: {e}")
            self.model = None

    def process_frame(self, frame, lane_regions=None, traffic_phase=None):
        """
        Process a single camera frame: count vehicles, and flag emergencies,
        accidents, and lane violations.

        Args:
            frame (np.array):       BGR image from camera (H, W, 3)
            lane_regions (dict):    Optional. Define pixel regions per lane:
                                    {"north": (x1,y1,x2,y2), "south": ...}
                                    An optional "intersection" key
                                    (x1,y1,x2,y2) sets the box used by the
                                    stall rule of the accident detector.
            traffic_phase (str):    Optional. One of "NS_GREEN", "NS_YELLOW",
                                    "EW_GREEN", "EW_YELLOW" -- needed for
                                    red-light-running violation detection.
                                    If omitted, that specific check is skipped
                                    (accident detection still runs).

        Returns:
            counts (dict):      {"north": N, "south": N, "east": N, "west": N}
            emergency (bool):   True if emergency vehicle detected
            annotated (np.array): Frame with detections drawn on it
            accidents (list):   Active incidents: dicts with "type", "id",
                                "bbox" and "new" (True only on the frame an
                                incident is first confirmed -- count these)
            violations (list):  Dicts like {"type": "red_light_running",
                                "direction": "north", "bbox": [...]}
        """
        if frame is None or self.model is None:
            return self._mock_detection(), False, frame, [], []

        # Run YOLOv8 inference
        results = self.model(
            frame,
            conf=self.config.YOLO_CONFIDENCE,
            imgsz=getattr(self.config, "YOLO_IMGSZ", 640),
            verbose=False,
            classes=list(self.VEHICLE_CLASS_IDS.keys())  # Only detect vehicles
        )

        detections = results[0]
        annotated_frame = frame.copy()  # clean boxes are drawn below

        # Count vehicles per region (and per vehicle type)
        counts = {"north": 0, "south": 0, "east": 0, "west": 0}
        class_counts = {name: 0 for name in self.VEHICLE_CLASS_IDS.values()}
        draw_items = []
        emergency_detected = False
        current_boxes = []
        violations = []

        for box in detections.boxes:
            class_id = int(box.cls)
            confidence = float(box.conf)
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

            if class_id not in self.VEHICLE_CLASS_IDS:
                continue

            current_boxes.append(bbox)
            class_name = self.VEHICLE_CLASS_IDS[class_id]
            class_counts[class_name] += 1
            draw_items.append((bbox, class_name, confidence))

            # Determine which lane region this vehicle is in
            direction = self._classify_lane(bbox, frame.shape, lane_regions)
            if direction:
                counts[direction] += 1

            # Emergency vehicle detection by color analysis
            if self._check_emergency_colors(frame, bbox):
                emergency_detected = True

            # Red-light-running: vehicle in a direction's approach region
            # while that direction's light is red.
            if traffic_phase is not None and direction is not None:
                v = self._check_red_light_violation(direction, traffic_phase, bbox)
                if v:
                    violations.append(v)

        draw_clean_boxes(annotated_frame, draw_items)
        self.last_class_counts = class_counts   # read by run_vision.py's stats table

        # Accident detection (tracked across frames, strict rules)
        accidents = self._detect_accidents(current_boxes, frame.shape, lane_regions)

        # Smooth counts over recent frames
        counts = self._smooth_counts(counts)

        new_accidents = [a for a in accidents if a.get("new")]
        if new_accidents:
            self.accident_events.extend(new_accidents)
            self.accident_events = self.accident_events[-50:]
        if violations:
            self.violation_events.extend(violations)
            self.violation_events = self.violation_events[-50:]

        return counts, emergency_detected, annotated_frame, accidents, violations

    # ------------------------------------------------------------------
    # INCIDENT (ACCIDENT) DETECTION  -- v2, strict + temporal
    # ------------------------------------------------------------------
    @staticmethod
    def _iou(a, b):
        xa1, ya1 = max(a[0], b[0]), max(a[1], b[1])
        xa2, ya2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
        area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    @staticmethod
    def _inter_over_min(a, b):
        xa1, ya1 = max(a[0], b[0]), max(a[1], b[1])
        xa2, ya2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
        area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
        m = min(area_a, area_b)
        return inter / m if m > 0 else 0.0

    def _dedupe_boxes(self, boxes):
        """Drop duplicate detections of the same vehicle (YOLO often
        returns e.g. a 'car' box and a 'truck' box on one vehicle)."""
        kept = []
        for b in sorted(boxes, key=lambda b: -((b[2] - b[0]) * (b[3] - b[1]))):
            if any(self._iou(b, k) > 0.65 or self._inter_over_min(b, k) > 0.85
                   for k in kept):
                continue
            kept.append(b)
        return kept

    def _update_tracks(self, boxes):
        """Greedy nearest-centroid tracker with per-track motion state."""
        self._frame_idx += 1
        cands = []
        for bi, b in enumerate(boxes):
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            size = max(b[2] - b[0], b[3] - b[1], 1.0)
            for tid, t in self._tracks.items():
                d = math.hypot(cx - t["cx"], cy - t["cy"])
                if d <= 0.75 * max(size, t["size"]):
                    cands.append((d, bi, tid))
        cands.sort()
        used_b, used_t, matched = set(), set(), {}
        for d, bi, tid in cands:
            if bi in used_b or tid in used_t:
                continue
            used_b.add(bi)
            used_t.add(tid)
            matched[bi] = tid

        seen = []
        for bi, b in enumerate(boxes):
            cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            size = max(b[2] - b[0], b[3] - b[1], 1.0)
            if bi in matched:
                t = self._tracks[matched[bi]]
            else:
                tid = self._next_track_id
                self._next_track_id += 1
                t = {"id": tid, "hist": deque(maxlen=12), "speeds": deque(maxlen=24),
                     "still": 0, "abrupt": -10 ** 9, "missed": 0, "age": 0}
                self._tracks[tid] = t
            t.update({"cx": cx, "cy": cy, "size": size, "bbox": b, "missed": 0})
            t["age"] += 1
            t["hist"].append((cx, cy))

            speed = None
            h = list(t["hist"])
            if len(h) >= 8:  # smoothed displacement over ~5 frames
                new = np.mean(h[-3:], axis=0)
                old = np.mean(h[-8:-5], axis=0)
                speed = float(np.hypot(*(new - old))) / size
            t["speed"] = speed
            if speed is not None:
                t["speeds"].append(speed)
                if speed < 0.05:
                    t["still"] += 1
                    sp = list(t["speeds"])
                    # abrupt stop: was clearly moving a few frames ago, now still
                    if len(sp) > 6 and max(sp[:-5]) > 0.45:
                        t["abrupt"] = self._frame_idx
                else:
                    t["still"] = 0
            seen.append(t)

        seen_ids = {t["id"] for t in seen}
        max_missed = max(5, int(0.7 * self.fps))
        for tid in list(self._tracks.keys()):
            if tid not in seen_ids:
                self._tracks[tid]["missed"] += 1
                if self._tracks[tid]["missed"] > max_missed:
                    del self._tracks[tid]
        return seen

    def _detect_accidents(self, current_boxes, frame_shape, lane_regions=None):
        """
        Heuristic incident detector (NOT a trained accident classifier).

        v2 rules -- deliberately strict so normal traffic raises no alarm:
        1. STALL: a tracked vehicle stays stationary for STALL_SECONDS inside
           the intersection box WHILE other vehicles are still moving past
           (a real red-light queue stops everybody, a breakdown/crash does not).
        2. COLLISION: two tracked vehicles whose boxes overlap, both
           stationary for COLLISION_SECONDS, AND at least one of them
           stopped abruptly (fast -> still in a few frames) shortly before.
           Gradual braking in a queue, vehicles passing each other
           (occlusion) and duplicate YOLO boxes therefore do NOT trigger.

        Returns a list of dicts: {"type", "id", "bbox", "new"}.
        "new" is True only on the first frame an incident is confirmed, so
        callers can count events instead of counting frames.
        """
        h, w = frame_shape[:2]
        boxes = self._dedupe_boxes(current_boxes)
        tracks = self._update_tracks(boxes)

        if self._frame_idx < self.WARMUP_SECONDS * self.fps:
            return []

        stall_frames = int(self.STALL_SECONDS * self.fps)
        collision_frames = int(self.COLLISION_SECONDS * self.fps)

        if lane_regions and "intersection" in lane_regions:
            zx1, zy1, zx2, zy2 = lane_regions["intersection"]
        else:
            zx1, zy1, zx2, zy2 = 0.35 * w, 0.35 * h, 0.65 * w, 0.65 * h

        flowing = sum(1 for t in tracks if t["speed"] is not None and t["speed"] > 0.25)
        incidents = []

        # ---- 1) collision: overlapping, stationary, abrupt stop ----
        in_collision = set()
        live_keys = set()
        for i in range(len(tracks)):
            for j in range(i + 1, len(tracks)):
                a, b = tracks[i], tracks[j]
                overlap = (self._iou(a["bbox"], b["bbox"]) > 0.15 or
                           self._inter_over_min(a["bbox"], b["bbox"]) > 0.30)
                both_still = a["still"] >= 3 and b["still"] >= 3
                if not (overlap and both_still):
                    continue
                key = ("collision",) + tuple(sorted((a["id"], b["id"])))
                live_keys.add(key)
                self._pair_frames[key] = self._pair_frames.get(key, 0) + 1
                recent = max(a["abrupt"], b["abrupt"]) >= self._frame_idx - int(4 * self.fps)
                confirmed = key in self._reported   # stays active while still overlapping
                if confirmed or (self._pair_frames[key] >= collision_frames and recent):
                    in_collision.update((a["id"], b["id"]))
                    incidents.append({"type": "possible_collision", "id": key,
                                      "bbox": a["bbox"], "bbox_other": b["bbox"],
                                      "new": key not in self._reported})
                    self._reported.add(key)
        for key in list(self._pair_frames.keys()):
            if key not in live_keys:
                del self._pair_frames[key]

        # ---- 2) stall in the intersection box while traffic flows ----
        # (vehicles already part of a reported collision are not reported
        #  a second time as "stalled": one accident = one event)
        for t in tracks:
            if t["id"] in in_collision:
                continue
            in_zone = zx1 <= t["cx"] <= zx2 and zy1 <= t["cy"] <= zy2
            if in_zone and t["still"] >= stall_frames and flowing >= 2:
                key = ("stall", t["id"])
                incidents.append({"type": "stalled_in_intersection", "id": key,
                                  "bbox": t["bbox"], "new": key not in self._reported})
                self._reported.add(key)

        return incidents

    def _check_red_light_violation(self, direction, traffic_phase, bbox):
        """
        Flags a vehicle as running a red light if it's inside a direction's
        approach region while that direction's signal is red (i.e. the OTHER
        axis has the green/yellow).
        """
        ns_active = traffic_phase in ("NS_GREEN", "NS_YELLOW")
        ew_active = traffic_phase in ("EW_GREEN", "EW_YELLOW")

        direction_is_ns = direction in ("north", "south")
        direction_is_ew = direction in ("east", "west")

        is_red = (direction_is_ns and not ns_active) or (direction_is_ew and not ew_active)
        if is_red:
            return {"type": "red_light_running", "direction": direction, "bbox": bbox}
        return None

    def _classify_lane(self, bbox, frame_shape, lane_regions=None):
        """
        Classify which lane a detected vehicle is in.

        If lane_regions provided: use pixel-based regions
        If not: use simple quadrant-based classification
        """
        h, w = frame_shape[:2]
        x_center = (bbox[0] + bbox[2]) / 2
        y_center = (bbox[1] + bbox[3]) / 2

        direction_regions = {k: v for k, v in (lane_regions or {}).items()
                             if k != "intersection"}
        if direction_regions:
            # Check against defined regions
            for direction, (x1, y1, x2, y2) in direction_regions.items():
                if x1 <= x_center <= x2 and y1 <= y_center <= y2:
                    return direction
            return None

        # Default: divide frame into 4 quadrants + center zone
        x_norm = x_center / w  # 0 to 1
        y_norm = y_center / h  # 0 to 1

        # Skip center area (the intersection box itself)
        if (0.4 <= x_norm <= 0.6) and (0.4 <= y_norm <= 0.6):
            return None

        # Classify by position
        if y_norm < 0.4:
            return "north"
        elif y_norm > 0.6:
            return "south"
        elif x_norm > 0.6:
            return "east"
        elif x_norm < 0.4:
            return "west"

        return None

    def _check_emergency_colors(self, frame, bbox):
        """
        Heuristic emergency-vehicle detector (documented limitation: this is
        a heuristic, not a trained classifier -- YOLOv8's stock COCO weights
        have no "ambulance" class). Requires the red+blue color ratio to
        fluctuate across recent frames (real light bars flash/strobe)
        instead of just being consistently high, to cut down false
        positives on plain red or dark-blue cars.
        """
        try:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            roi = frame[y1:y2, x1:x2]

            if roi.size == 0:
                return False

            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

            red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]),   np.array([10, 255, 255]))
            red_mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
            red_ratio = (cv2.countNonZero(red_mask1) + cv2.countNonZero(red_mask2)) / roi.size

            blue_mask = cv2.inRange(hsv, np.array([100, 100, 100]), np.array([130, 255, 255]))
            blue_ratio = cv2.countNonZero(blue_mask) / roi.size

            vehicle_area = (x2 - x1) * (y2 - y1)
            is_large = vehicle_area > 5000
            color_ratio = red_ratio + blue_ratio

            if not is_large or color_ratio < 0.10:
                return False

            bucket_key = (x1 // 40, y1 // 40)
            if not hasattr(self, "_flash_history"):
                self._flash_history = {}
            history = self._flash_history.setdefault(bucket_key, [])
            history.append(color_ratio)
            if len(history) > 8:
                history.pop(0)

            if len(history) < 4:
                return False

            fluctuation = float(np.std(history))
            return fluctuation > 0.03

        except Exception:
            return False

    def _smooth_counts(self, counts):
        """Average counts over last N frames to reduce jitter."""
        self.detection_history.append(counts.copy())
        if len(self.detection_history) > self.history_size:
            self.detection_history.pop(0)

        # Average each direction
        smoothed = {}
        for direction in counts:
            values = [h[direction] for h in self.detection_history]
            smoothed[direction] = int(round(np.mean(values)))

        return smoothed

    def _mock_detection(self):
        """Return fake detections when YOLO isn't available."""
        import random
        return {
            "north": random.randint(0, 10),
            "south": random.randint(0, 10),
            "east":  random.randint(0, 8),
            "west":  random.randint(0, 8),
        }

    def process_video_demo(self, video_path, output_path=None):
        """
        Process a full video file and save annotated output.
        Great for demonstrating the system in your submission!

        Args:
            video_path (str):   path to input video
            output_path (str):  path to save annotated video (optional)
        """
        if self.model is None:
            print("⚠️  No model loaded, cannot process video")
            return

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"⚠️  Could not open video: {video_path}")
            return

        fps = int(cap.get(cv2.CAP_PROP_FPS))
        self.set_fps(fps)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        print(f"🎥 Processing video: {video_path}")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            counts, emergency, annotated, accidents, violations = self.process_frame(frame)
            frame_count += 1

            # Add info overlay
            info_text = (f"N:{counts['north']} S:{counts['south']} "
                         f"E:{counts['east']} W:{counts['west']}")
            cv2.putText(annotated, info_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if emergency:
                cv2.putText(annotated, "EMERGENCY VEHICLE",
                            (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if accidents:
                cv2.putText(annotated, f"POSSIBLE ACCIDENT ({len(accidents)})",
                            (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 140, 255), 2)

            if violations:
                cv2.putText(annotated, f"LANE VIOLATION ({len(violations)})",
                            (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if writer:
                writer.write(annotated)

            if frame_count % 30 == 0:
                print(f"   Processed {frame_count} frames...")

        cap.release()
        if writer:
            writer.release()
        print(f"✅ Done. Processed {frame_count} frames.")
