from pathlib import Path
import sys
import yaml
import torch
import ultralytics
import albumentations as A

from ultralytics import YOLO
from ultralytics.data.augment import Albumentations


# ============================================================
# 1. LOKASI FILE DAN EKSPERIMEN
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CONFIG = ROOT / "Configs" / "train_base.yaml"
WEIGHTS = ROOT / "Training" / "yolo11n.pt"

DATA = ROOT / "Data" / "data.yaml"

PROJECT = ROOT / "outputs" / "training"

NAME = "E3_random_gamma_iso_noise_full"

RUN_DIR = PROJECT / NAME


# ============================================================
# 2. VALIDASI SEBELUM TRAINING
# ============================================================

if not CONFIG.is_file():
    raise FileNotFoundError(f"Config tidak ditemukan: {CONFIG}")

if not DATA.is_file():
    raise FileNotFoundError(f"Dataset tidak ditemukan: {DATA}")

if not WEIGHTS.is_file():
    raise FileNotFoundError(f"Pretrained tidak ditemukan: {WEIGHTS}")

if RUN_DIR.exists():
    raise FileExistsError(
        f"Folder eksperimen sudah ada: {RUN_DIR}\n"
        "Training baru dibatalkan untuk menghindari "
        "penggunaan ulang folder hasil."
    )

if not torch.cuda.is_available():
    raise RuntimeError("GPU CUDA tidak tersedia.")

if ultralytics.__version__ != "8.4.182":
    raise RuntimeError("Versi Ultralytics berbeda dari versi penelitian!")

if A.__version__ != "2.0.8":
    raise RuntimeError("Versi Albumentations berbeda dari versi penelitian!")


# ============================================================
# 3. VERIFIKASI KONFIGURASI DASAR
# ============================================================

with CONFIG.open("r") as f:
    config = yaml.safe_load(f)

expected = {
    "task": "detect",
    "mode": "train",
    "model": "yolo11n.pt",
    "epochs": 100,
    "batch": 8,
    "imgsz": 640,
    "workers": 8,
    "seed": 42,
    "fraction": 1.0,
    "close_mosaic": 10,
    "save_period": 5,
    "resume": False,
}

for key, value in expected.items():
    actual = config.get(key)

    if actual != value:
        raise ValueError(
            f"Konfigurasi {key} tidak sesuai!\n"
            f"Diharapkan : {value}\n"
            f"Ditemukan  : {actual}"
        )

if config.get("augmentations") not in (None, []):
    raise ValueError(
        "train_base.yaml harus menggunakan augmentasi default Ultralytics."
    )


# ============================================================
# 4. AUGMENTASI E3 - RANDOM GAMMA + ISO NOISE
# ============================================================

# Mengambil pipeline augmentasi default seperti E2
pipeline = Albumentations()

if pipeline.transform is None:
    raise RuntimeError("Albumentations tidak tersedia.")

E3_AUGMENTATIONS = list(pipeline.transform.transforms)


# ------------------------------------------------------------
# 4.1 RANDOM GAMMA
# ------------------------------------------------------------

gamma = [t for t in E3_AUGMENTATIONS if isinstance(t, A.RandomGamma)]

if len(gamma) != 1 or gamma[0].p != 0.0:
    raise RuntimeError("RandomGamma default tidak sesuai.")

if tuple(gamma[0].gamma_limit) != (80, 120):
    raise RuntimeError("Rentang gamma default tidak sesuai.")

gamma[0].p = 0.5


# ------------------------------------------------------------
# 4.2 ISO NOISE
# ------------------------------------------------------------

if any(isinstance(t, A.ISONoise) for t in E3_AUGMENTATIONS):
    raise RuntimeError("ISONoise sudah ada pada pipeline default.")

E3_AUGMENTATIONS.append(A.ISONoise(p=0.5))


# ============================================================
# 5. INFORMASI EKSPERIMEN
# ============================================================

print("=" * 65)
print("FULL TRAINING E3 RANDOM GAMMA + ISO NOISE - FASDD_CV")
print("=" * 65)

print("Eksperimen  :", NAME)
print("Model       : YOLO11n pretrained COCO")
print("Dataset     :", DATA)
print("Konfigurasi :", CONFIG)
print("Output      :", RUN_DIR)

print("\nLINGKUNGAN:")
print("Python      :", sys.version.split()[0])
print("PyTorch     :", torch.__version__)
print("Ultralytics :", ultralytics.__version__)
print("Albumentations:", A.__version__)
print("CUDA        :", torch.version.cuda)
print("GPU         :", torch.cuda.get_device_name(0))

print("\nPARAMETER UTAMA:")

for key in [
    "epochs",
    "batch",
    "imgsz",
    "workers",
    "seed",
    "optimizer",
    "amp",
    "mosaic",
    "close_mosaic",
    "fraction",
    "save_period",
]:
    print(f"{key:16}: {config.get(key)}")

print("\nAUGMENTASI KHUSUS E3:")
print("Random Gamma : p=0.5")
print("Gamma Limit  : (80, 120)")
print("ISO Noise    : p=0.5")

print("\nPIPELINE ALBUMENTATIONS:")
for t in E3_AUGMENTATIONS:
    print(f"{type(t).__name__}: p={t.p}")

print("=" * 65, flush=True)


# ============================================================
# 6. MEMUAT MODEL PRETRAINED
# ============================================================

model = YOLO(str(WEIGHTS))


# ============================================================
# 7. FULL TRAINING E3
# ============================================================

model.train(
    cfg=str(CONFIG),
    data=str(DATA),
    project=str(PROJECT),
    name=NAME,
    exist_ok=False,
    augmentations=E3_AUGMENTATIONS,
)

print("\nFULL TRAINING E3 RANDOM GAMMA + ISO NOISE SELESAI!")
print("Hasil:", RUN_DIR)
