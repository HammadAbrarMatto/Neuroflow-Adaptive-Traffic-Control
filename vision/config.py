# vision/config.py -- settings for the YOLO vision module
# (separate from the traffic-light controller, which needs no config file)
#
# Defaults chosen from a measurement on 548 labelled traffic images
# (VisDrone2019 val, vehicles >= 32 px):
#   yolov8n, conf 0.5  : misses 69% of vehicles (97% of tricycles)
#   yolov8s, conf 0.25 : misses 37%, 12% false detections
#   yolov8s, conf 0.25, 1280 px : misses 28%, 12% false detections
# For Indian traffic (auto-rickshaws, motorbikes) fine-tune on Indian data
# (e.g. IDD) before using the counts to drive signals.


class Config:
    YOLO_MODEL = "yolov8s.pt"     # small model: far fewer missed vehicles than nano
    YOLO_CONFIDENCE = 0.25        # low threshold: dense traffic has many low-score vehicles
    YOLO_IMGSZ = 1280             # larger input finds small / distant vehicles (slower)
    VIDEO_FPS = 30.0              # overridden by the real video FPS when known
