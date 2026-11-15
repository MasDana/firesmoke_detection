
from pathlib import Path
from ultralytics import YOLO # type: ignore

from app.config import MODEL_PATH, DEVICE

if not MODEL_PATH:
    raise ValueError("MODEL_PATH belum dikonfigurasi di file .env")

if not Path(MODEL_PATH).is_file():
    raise FileNotFoundError(f"Model tidak ditemukan: {MODEL_PATH}")

model = YOLO(MODEL_PATH)

print(f"YOLO model berhasil dimuat: {MODEL_PATH}")
print(f"Inference device: {DEVICE}")
