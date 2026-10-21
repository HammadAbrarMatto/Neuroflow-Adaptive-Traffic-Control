# demo_realworld.py
# ============================================================
# NEUROFLOW — Real-World CCTV Demo
# Shows YOLOv8 vehicle detection on any traffic video.
#
# Usage:
#   python demo_realworld.py --source footage.mp4
#   python demo_realworld.py --source 0          # webcam
# ============================================================

import sys
import os
import argparse
import cv2
import time
from ultralytics import YOLO

# COCO vehicle class IDs
VEHICLE_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck
CLASS_NAMES = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}
COLORS = {2: (0, 255, 0), 3: (255, 165, 0), 5: (0, 0, 255), 7: (255, 0, 255)}


def compute_lane_counts(detections, frame_w, frame_h):
    """
    Classify vehicles into quadrants based on position.
    Each vehicle goes into ONE quadrant only.
    """
    counts = {"North": 0, "South": 0, "East": 0, "West": 0}
    
    # Define quadrants with margins to avoid center intersection
    margin_x = frame_w * 0.1
    margin_y = frame_h * 0.1
    
    cx_mid = frame_w // 2
    cy_mid = frame_h // 2
    
    for (x1, y1, x2, y2) in detections:
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        
        # Skip vehicles in the center intersection area
        if (cx_mid - margin_x < cx < cx_mid + margin_x and 
            cy_mid - margin_y < cy < cy_mid + margin_y):
            continue
        
        # Classify into ONE quadrant
        if cy < cy_mid - margin_y:
            counts["North"] += 1
        elif cy > cy_mid + margin_y:
            counts["South"] += 1
        elif cx < cx_mid - margin_x:
            counts["West"] += 1
        elif cx > cx_mid + margin_x:
            counts["East"] += 1
    
    return counts


def draw_hud(frame, counts, total, fps):
    """Draw heads-up display with traffic stats."""
    h, w = frame.shape[:2]
    
    # Semi-transparent black panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (340, 230), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    
    # Title
    cv2.putText(frame, "NeuroFlow - Live Detection",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 150), 2)
    
    # Stats line
    cv2.putText(frame, f"FPS: {fps:.1f}  |  Total: {total} vehicles",
                (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    
    cv2.line(frame, (20, 80), (320, 80), (100, 100, 100), 1)
    
    # Lane counts with bars
    y = 100
    max_count = max(counts.values()) if max(counts.values()) > 0 else 1
    
    for lane, count in counts.items():
        # Color-coded bar
        bar_len = int((count / max(max_count, 1)) * 200)
        bar_color = (0, 200, 255) if count == max(counts.values()) else (50, 150, 200)
        
        cv2.rectangle(frame, (20, y), (20 + bar_len, y + 18), bar_color, -1)
        cv2.putText(frame, f"{lane}: {count}",
                    (25, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
        y += 28
    
    # AI Decision panel
    densest = max(counts, key=counts.get) if total > 0 else "Balanced"
    cv2.rectangle(frame, (10, h - 50), (380, h - 10), (0, 80, 0), -1)
    cv2.putText(frame, f"AI Decision: GREEN -> {densest}",
                (20, h - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    
    return frame


def run_demo(source):
    """Main demo loop."""
    print("=" * 60)
    print("  🚦 NeuroFlow - Real-World CCTV Demo")
    print("=" * 60)
    print(f"  Source: {source}")
    print("  Controls: Q = quit, SPACE = pause")
    print("=" * 60)
    
    # Load YOLO model - check which one exists
    model_path = None
    for candidate in ["yolov8s.pt", "yolov8n.pt"]:
        if os.path.exists(candidate):
            model_path = candidate
            break
    
    if model_path is None:
        print("\n❌ No YOLO model found!")
        print("   Download yolov8n.pt or yolov8s.pt from:")
        print("   https://github.com/ultralytics/assets/releases/")
        sys.exit(1)
    
    print(f"\n📥 Loading model: {model_path}")
    model = YOLO(model_path)
    print("✅ Model loaded successfully\n")
    
    # Open video source
    try:
        src = int(source)  # Webcam
    except ValueError:
        src = source  # Video file
    
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"❌ Cannot open video source: {source}")
        sys.exit(1)
    
    # Get original dimensions
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"📹 Video: {orig_w}x{orig_h}")
    
    prev_time = time.time()
    paused = False
    frame_count = 0
    
    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("\n⚠️  End of video or cannot read frame")
                break
            
            frame_count += 1
            
            # Resize for consistent processing (maintains aspect ratio)
            display_w = 1280
            display_h = int(orig_h * (display_w / orig_w))
            frame = cv2.resize(frame, (display_w, display_h))
            h, w = frame.shape[:2]
            
            # Run YOLO detection
            results = model(frame, classes=VEHICLE_CLASSES, verbose=False, conf=0.4)
            detections = []
            
            for box in results[0].boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Higher confidence threshold for better accuracy
                if conf < 0.4:
                    continue
                
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append((x1, y1, x2, y2))
                
                # Draw bounding box
                color = COLORS.get(cls, (255, 255, 255))
                label = f"{CLASS_NAMES.get(cls, 'Vehicle')} {conf:.0%}"
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                # Label background
                (label_w, label_h), _ = cv2.getTextSize(
                    label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(frame, (x1, y1 - label_h - 8), 
                            (x1 + label_w + 6, y1), color, -1)
                cv2.putText(frame, label, (x1 + 3, y1 - 4),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # Compute lane statistics
            counts = compute_lane_counts(detections, w, h)
            
            # Calculate FPS
            curr_time = time.time()
            fps = 1.0 / max(curr_time - prev_time, 1e-6)
            prev_time = curr_time
            
            # Draw HUD overlay
            frame = draw_hud(frame, counts, len(detections), fps)
        
        # Display frame
        cv2.imshow("NeuroFlow - Live Vehicle Detection", frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print("\n👋 Exiting...")
            break
        elif key == ord(' '):
            paused = not paused
            status = "⏸️  PAUSED" if paused else "▶️  RESUMED"
            print(f"{status} at frame {frame_count}")
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"\n✅ Demo ended. Processed {frame_count} frames.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NeuroFlow Real-World CCTV Demo with YOLOv8"
    )
    parser.add_argument(
        "--source", 
        default="footage.mp4",
        help="Video file path or webcam index (0 for default webcam)"
    )
    args = parser.parse_args()
    
    run_demo(args.source)
