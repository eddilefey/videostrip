"""VideoStrip configuration constants."""

import os

# Detection settings
YOLO_MODEL = "yolov8n.pt"          # YOLOv8 nano model (auto-downloads on first use)
YOLO_CONFIDENCE = 0.6              # Higher threshold to reduce false positives (plants/shadows)
YOLO_IOU = 0.5                     # NMS IoU threshold
YOLO_IMG_SIZE = 640                # Inference image size
YOLO_DEVICE = "cuda"               # GPU device (falls back to CPU if unavailable)
YOLO_BATCH_SIZE = 32               # Batch size for GPU inference (higher = faster on large GPUs)

# Person class ID in COCO dataset
PERSON_CLASS_ID = 0

# Buffer settings (seconds) - generous to avoid missing person content at edges
BUFFER_SECONDS = 8.0

# Segment merging: merge segments if gap between them is less than this (seconds)
MERGE_GAP_SECONDS = 1.0

# Frame extraction
FRAME_EXTRACTION_THREADS = 4       # FFmpeg threads for decoding

# Web server
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000
DEBUG = False

# Output
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# SD card / media mount paths to scan
MEDIA_PATHS = [
    "/media",
    "/run/media",
    "/mnt",
]

# Video file extensions to look for
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".mts", ".m2ts", ".mpg", ".mpeg"}

# Novelty detection settings (frame-difference based)
NOVELTY_DETECTION_ENABLED = False  # Enable/disable novelty detection
NOVELTY_CONFIDENCE = 0.6           # Minimum novelty score to consider a detection (higher = fewer false positives)
NOVELTY_HISTORY_SIZE = 100         # Frames to keep for temporal analysis
NOVELTY_MAX_WIDTH = 480            # Downscale width for analysis (motion fraction is scale-invariant)
NOVELTY_WARMUP_FRAMES = 150        # Frames to build a reliable baseline before scoring
NOVELTY_MIN_MOTION_AREA = 0.005    # Minimum fraction of frame that changed for a spike to count
NOVELTY_DIFF_THRESHOLD = 25        # Grayscale change level (0-255) that counts as a pixel change
NOVELTY_SPIKE_FACTOR = 4.0         # Minimum multiple of baseline change-area for a spike to count

# Novelty detection buffer (separate from YOLO buffer)
NOVELTY_BUFFER_SECONDS = 3.0       # Buffer for novelty detection segments (smaller than YOLO)
