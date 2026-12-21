from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "dataset" / "gestures"
CAMERA_INDEX = 0

# Жест считается законченным, если руки достаточно неподвижны столько секунд.
STABLE_SECONDS = 0.65
MIN_GESTURE_SECONDS = 0.25
MAX_GESTURE_SECONDS = 10.0
# Чем меньше значение, тем чувствительнее детектор остановки.
MOTION_THRESHOLD = 0.05
# Порог расстояния DTW. Его можно будет откалибровать на своих примерах.
MAX_DTW_DISTANCE = 0.11

DATASET_DIR.mkdir(parents=True, exist_ok=True)
