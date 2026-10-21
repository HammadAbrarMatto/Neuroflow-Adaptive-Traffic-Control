# configs/config.py
# ============================================================
# ALL SETTINGS FOR NEUROFLOW IN ONE PLACE
# Change values here to experiment with the model
# ============================================================

class Config:

    # ----- SUMO Simulation Settings -----
    SUMO_BINARY = "sumo"          # Use "sumo-gui" to watch the simulation visually
    SUMO_CONFIG = "sumo_env/intersection.sumocfg"
    MAX_STEPS_PER_EPISODE = 3600  # One simulated hour (3600 seconds)
    SIMULATION_STEP_LENGTH = 1.0  # Each step = 1 second of traffic

    # ----- Intersection Settings -----
    # The 4 traffic phases our agent can choose from:
    # Phase 0: North-South Green (East-West Red)
    # Phase 1: North-South Yellow (transition)
    # Phase 2: East-West Green (North-South Red)
    # Phase 3: East-West Yellow (transition)
    NUM_PHASES = 4
    GREEN_PHASES = [0, 2]         # Phases where traffic actually moves
    YELLOW_DURATION = 4           # Seconds of yellow before switching
    MIN_GREEN_DURATION = 10       # Minimum green time to avoid rapid switching
    MAX_GREEN_DURATION = 60       # Maximum green time

    # ----- State Space -----
    # What the agent "sees":
    # [queue_north, queue_south, queue_east, queue_west,
    #  current_phase, time_since_last_switch, emergency_detected]
    STATE_SIZE = 7

    # ----- Action Space -----
    # Agent picks 0 = Keep current phase, 1 = Switch to next phase
    ACTION_SIZE = 2

    # ----- Deep Q-Network Hyperparameters -----
    LEARNING_RATE = 0.0003         # How fast the neural network learns
    GAMMA = 0.95                  # Discount factor (how much future rewards matter)
    EPSILON_START = 1.0           # Start fully random (explore everything)
    EPSILON_END = 0.01            # End mostly smart (exploit what's learned)
    EPSILON_DECAY = 0.997         # How fast to shift from random → smart
    BATCH_SIZE = 64               # How many memories to learn from at once
    MEMORY_SIZE = 50000           # How many past experiences to remember
    TARGET_UPDATE_FREQ = 200      # How often to update the target network (steps)

    # ----- Neural Network Architecture -----
    HIDDEN_LAYERS = [256, 128]     # Two hidden layers: 128 neurons, then 64

    # ----- Training Settings -----
    NUM_EPISODES = 200            # Total training episodes (increase for better results)
    SAVE_EVERY = 25               # Save model checkpoint every N episodes
    MODEL_SAVE_PATH = "results/neuroflow_model.pth"
    RESULTS_PATH = "results/"

    # ----- YOLOv8 Vision Settings -----
    YOLO_MODEL = "yolov8n.pt"     # nano model = fast; use yolov8s.pt for better accuracy
    YOLO_CONFIDENCE = 0.5         # Only count detections above 50% confidence
    # COCO class IDs for vehicles we care about
    VEHICLE_CLASSES = {
        2:  "car",
        3:  "motorcycle",
        5:  "bus",
        7:  "truck",
    }
    EMERGENCY_CLASSES = {
        # YOLOv8 doesn't have ambulance by default, we detect by color/size heuristic
        # In a real deployment, fine-tune YOLO on ambulance images
    }

    # ----- Reward Function -----
    # Reward = penalize waiting + bonus for emergency priority
    REWARD_WAITING_PENALTY = -1.0   # Per vehicle waiting per step
    REWARD_EMERGENCY_BONUS = +50.0  # If emergency vehicle gets green
    REWARD_LONG_WAIT_PENALTY = -5.0 # Extra penalty if any vehicle waits > 60s
