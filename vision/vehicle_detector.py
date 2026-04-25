# vision/vehicle_detector.py
# ============================================================
# VEHICLE DETECTOR USING YOLOv8
# This module handles the Computer Vision side of NeuroFlow.
# It processes camera frames to count vehicles and detect
# emergency vehicles at the intersection.
#
# In simulation mode: reads from SUMO directly (more accurate)
# In real deployment: processes actual camera footage
# ============================================================

import numpy as np
import cv2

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
    - Bounding boxes for visualization

    Usage:
        detector = VehicleDetector(config)
        counts, emergency = detector.process_frame(frame)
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

    def _load_model(self):
        """Load YOLOv8 model (downloads automatically on first run)."""
        if not YOLO_AVAILABLE:
            print("⚠️  Running without YOLOv8 (mock detection mode)")
            return

        try:
            print(f"📥 Loading YOLOv8 model: {self.config.YOLO_MODEL}")
            print("   (This will download ~6MB on first run)")
            self.model = YOLO(self.config.YOLO_MODEL)
            print("✅ YOLOv8 model loaded successfully")
        except Exception as e:
            print(f"⚠️  Could not load YOLO model: {e}")
            self.model = None

    def process_frame(self, frame, lane_regions=None):
        """
        Process a single camera frame and count vehicles.

        Args:
            frame (np.array):       BGR image from camera (H, W, 3)
            lane_regions (dict):    Optional. Define pixel regions per lane:
                                    {"north": (x1,y1,x2,y2), "south": ...}

        Returns:
            counts (dict):      {"north": N, "south": N, "east": N, "west": N}
            emergency (bool):   True if emergency vehicle detected
            annotated (np.array): Frame with detections drawn on it
        """
        if frame is None or self.model is None:
            return self._mock_detection(), False, frame

        # Run YOLOv8 inference
        results = self.model(
            frame,
            conf=self.config.YOLO_CONFIDENCE,
            verbose=False,
            classes=list(self.VEHICLE_CLASS_IDS.keys())  # Only detect vehicles
        )

        detections = results[0]
        annotated_frame = detections.plot()  # Frame with bounding boxes drawn

        # Count vehicles per region
        counts = {"north": 0, "south": 0, "east": 0, "west": 0}
        emergency_detected = False

        for box in detections.boxes:
            class_id = int(box.cls)
            confidence = float(box.conf)
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]

            if class_id not in self.VEHICLE_CLASS_IDS:
                continue

            # Determine which lane region this vehicle is in
            direction = self._classify_lane(bbox, frame.shape, lane_regions)
            if direction:
                counts[direction] += 1

            # Emergency vehicle detection by color analysis
            if self._check_emergency_colors(frame, bbox):
                emergency_detected = True

        # Smooth counts over recent frames
        counts = self._smooth_counts(counts)

        return counts, emergency_detected, annotated_frame

    def _classify_lane(self, bbox, frame_shape, lane_regions=None):
        """
        Classify which lane a detected vehicle is in.

        If lane_regions provided: use pixel-based regions
        If not: use simple quadrant-based classification
        """
        h, w = frame_shape[:2]
        x_center = (bbox[0] + bbox[2]) / 2
        y_center = (bbox[1] + bbox[3]) / 2

        if lane_regions:
            # Check against defined regions
            for direction, (x1, y1, x2, y2) in lane_regions.items():
                if x1 <= x_center <= x2 and y1 <= y_center <= y2:
                    return direction
            return None

        # Default: divide frame into 4 quadrants + center zone
        center_margin = 0.2  # 20% center area = intersection itself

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
        Simple heuristic: check for red/blue flashing lights.
        In production, use a fine-tuned YOLO model instead.
        """
        try:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            roi = frame[y1:y2, x1:x2]

            if roi.size == 0:
                return False

            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

            # Detect red (emergency lights)
            red_mask1 = cv2.inRange(hsv, np.array([0, 100, 100]),   np.array([10, 255, 255]))
            red_mask2 = cv2.inRange(hsv, np.array([160, 100, 100]), np.array([180, 255, 255]))
            red_ratio = (cv2.countNonZero(red_mask1) + cv2.countNonZero(red_mask2)) / roi.size

            # Detect blue (police/ambulance lights)
            blue_mask = cv2.inRange(hsv, np.array([100, 100, 100]), np.array([130, 255, 255]))
            blue_ratio = cv2.countNonZero(blue_mask) / roi.size

            # Emergency vehicle = strong red OR blue presence + large bounding box
            vehicle_area = (x2 - x1) * (y2 - y1)
            is_large = vehicle_area > 5000  # Large vehicle

            return is_large and (red_ratio > 0.15 or blue_ratio > 0.15)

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

            counts, emergency, annotated = self.process_frame(frame)
            frame_count += 1

            # Add info overlay
            info_text = (f"N:{counts['north']} S:{counts['south']} "
                        f"E:{counts['east']} W:{counts['west']}")
            cv2.putText(annotated, info_text, (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            if emergency:
                cv2.putText(annotated, "⚠️ EMERGENCY VEHICLE",
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            if writer:
                writer.write(annotated)

            if frame_count % 30 == 0:
                print(f"   Processed {frame_count} frames...")

        cap.release()
        if writer:
            writer.release()
        print(f"✅ Done. Processed {frame_count} frames.")
