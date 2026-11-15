
import os
from pathlib import Path

from dotenv import load_dotenv # pyright: ignore[reportMissingImports]

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

MODEL_PATH = os.getenv("MODEL_PATH")
DEVICE = os.getenv("DEVICE", "cpu")

IMAGE_SIZE = int(os.getenv("IMAGE_SIZE", 640))
DEFAULT_CONFIDENCE = float(os.getenv("DEFAULT_CONFIDENCE", 0.25))
IOU_THRESHOLD = float(os.getenv("IOU_THRESHOLD", 0.7))
MAX_DETECTIONS = int(os.getenv("MAX_DETECTIONS", 300))
MAX_FILE_SIZE = int(os.getenv("MAX_FILE_SIZE", 10485760))

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
