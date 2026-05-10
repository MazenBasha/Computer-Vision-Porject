from pathlib import Path

ROOT = Path(__file__).parent
VIDEOS_DIR = ROOT / "Videos"
OUTPUT_DIR = ROOT / "output"
MODELS_DIR = ROOT / "models"

for d in (VIDEOS_DIR, OUTPUT_DIR, MODELS_DIR):
    d.mkdir(exist_ok=True)

INPUT_VIDEO = VIDEOS_DIR / "WhatsApp Video 2026-05-08 at 7.53.16 PM.mp4"
OUTPUT_VIDEO = OUTPUT_DIR / "bowling_annotated_7.53.mp4"
RESULTS_JSON = OUTPUT_DIR / "fall_times_7.53.json"

MODEL_WEIGHTS = MODELS_DIR / "yolov8n.pt"

CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.5
TRACKER = "bytetrack.yaml"

FALL_ASPECT_RATIO = 1.0
FALL_CENTER_DROP_RATIO = 0.10  # 10% of frame height drop required
FALL_CONFIRM_FRAMES = 3
BALL_SHAPE_THRESHOLD = 0.75  # Exclude objects with ratio > 0.75 (more circular = likely ball)

PIN_CLASS_NAMES = {"bowling pin", "pin", "bowlingpin", "bowling_pin", "standing pins", "fallen pins"}
