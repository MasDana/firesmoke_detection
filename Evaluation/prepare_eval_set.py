from pathlib import Path
import shutil
import cv2
import numpy as np
import albumentations as A
import yaml

ROOT = Path(__file__).resolve().parents[1]

DATA_CONFIG = ROOT / "Data" / "data.yaml"

if not DATA_CONFIG.is_file():
    raise FileNotFoundError(f"Konfigurasi dataset tidak ditemukan: {DATA_CONFIG}")

with DATA_CONFIG.open("r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

if not config or not config.get("path"):
    raise ValueError("Isi path dataset pada Data/data.yaml")

SRC_ROOT = Path(config["path"]).expanduser().resolve()

if not SRC_ROOT.is_dir():
    raise FileNotFoundError(SRC_ROOT)

OUT_ROOT = ROOT / "outputs" / "eval_sets"

SRC_TEST_IMG = SRC_ROOT / "images" / "test"
SRC_TEST_LBL = SRC_ROOT / "labels" / "test"

SRC_TRAIN_IMG = SRC_ROOT / "images" / "train"
SRC_VAL_IMG = SRC_ROOT / "images" / "val"

EXTENSIONS = {".jpg", ".jpeg", ".png"}

# ============================================================
# 2. KONDISI EVALUASI
# ============================================================

CONDITIONS = {
    "T2_brightness75": {"brightness": 0.75, "iso_noise": False},
    "T3_brightness50": {"brightness": 0.50, "iso_noise": False},
    "T4_brightness50_noise": {"brightness": 0.50, "iso_noise": True},
}

# Noise untuk T4
noise_aug = A.Compose([A.ISONoise(p=1.0)], seed=42)

# ============================================================
# 3. UTILITAS
# ============================================================


def apply_brightness(img_bgr, factor):
    return np.clip(img_bgr.astype(np.float32) * factor, 0, 255).astype(np.uint8)


def apply_iso_noise(img_bgr):
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    result = noise_aug(image=img_rgb)["image"]
    return cv2.cvtColor(result, cv2.COLOR_RGB2BGR)


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def count_images(folder: Path):
    return sum(
        1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS
    )


def count_labels(folder: Path):
    return sum(
        1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt"
    )


# ============================================================
# 4. VALIDASI SUMBER
# ============================================================

if not SRC_TEST_IMG.is_dir():
    raise FileNotFoundError(SRC_TEST_IMG)

if not SRC_TEST_LBL.is_dir():
    raise FileNotFoundError(SRC_TEST_LBL)

test_images = sorted(
    [
        p
        for p in SRC_TEST_IMG.iterdir()
        if p.is_file() and p.suffix.lower() in EXTENSIONS
    ]
)

if len(test_images) == 0:
    raise RuntimeError("Tidak ada gambar test ditemukan.")

print("=" * 70)
print("MENYIAPKAN DATASET EVALUASI T1-T4")
print("=" * 70)
print("Jumlah gambar test sumber:", len(test_images))
print("Output root:", OUT_ROOT)
print("=" * 70)

# ============================================================
# 5. BUAT YAML T1 (PAKAI TEST ASLI)
# ============================================================

ensure_dir(OUT_ROOT)

t1_yaml = {
    "path": str(SRC_ROOT),
    "train": str(SRC_TRAIN_IMG),
    "val": str(SRC_ROOT / "images" / "val"),
    "test": str(SRC_TEST_IMG),
    "nc": 2,
    "names": {
        0: "fire",
        1: "smoke",
    },
}

t1_yaml_path = OUT_ROOT / "T1_original.yaml"
with t1_yaml_path.open("w") as f:
    yaml.safe_dump(t1_yaml, f, sort_keys=False)

print("T1 YAML dibuat:", t1_yaml_path)

# ============================================================
# 6. BUAT T2, T3, T4
# ============================================================

for cond_name, cfg in CONDITIONS.items():
    print("\n" + "=" * 70)
    print("MEMPROSES:", cond_name)
    print("=" * 70)

    cond_root = OUT_ROOT / cond_name
    out_img_dir = cond_root / "images" / "test"
    out_lbl_dir = cond_root / "labels" / "test"

    ensure_dir(out_img_dir)
    ensure_dir(out_lbl_dir)

    # Copy labels test apa adanya
    label_files = sorted(SRC_TEST_LBL.glob("*.txt"))
    for i, label_path in enumerate(label_files, 1):
        shutil.copy2(label_path, out_lbl_dir / label_path.name)
        if i % 3000 == 0:
            print(f"  Copy label: {i}/{len(label_files)}")

    # Proses gambar
    for i, img_path in enumerate(test_images, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            raise RuntimeError(f"Gagal membaca gambar: {img_path}")

        # Brightness
        img_out = apply_brightness(img, cfg["brightness"])

        # ISO Noise hanya untuk T4
        if cfg["iso_noise"]:
            img_out = apply_iso_noise(img_out)

        out_path = out_img_dir / img_path.name
        ok = cv2.imwrite(str(out_path), img_out)
        if not ok:
            raise RuntimeError(f"Gagal menyimpan gambar: {out_path}")

        if i % 1000 == 0 or i == len(test_images):
            print(f"  Gambar: {i}/{len(test_images)}")

    # Buat YAML evaluasi untuk kondisi ini
    cond_yaml = {
        "path": str(cond_root),
        "train": str(SRC_TRAIN_IMG),
        "val": str(SRC_ROOT / "images" / "val"),
        "test": str(out_img_dir),
        "nc": 2,
        "names": {
            0: "fire",
            1: "smoke",
        },
    }

    yaml_path = OUT_ROOT / f"{cond_name}.yaml"
    with yaml_path.open("w") as f:
        yaml.safe_dump(cond_yaml, f, sort_keys=False)

    print("YAML dibuat:", yaml_path)
    print("Jumlah gambar hasil:", count_images(out_img_dir))
    print("Jumlah label hasil :", count_labels(out_lbl_dir))

# ============================================================
# 7. RINGKASAN
# ============================================================

print("\n" + "=" * 70)
print("RINGKASAN DATASET EVALUASI")
print("=" * 70)

print("T1:", t1_yaml_path)

for cond_name in CONDITIONS:
    cond_root = OUT_ROOT / cond_name
    out_img_dir = cond_root / "images" / "test"
    out_lbl_dir = cond_root / "labels" / "test"
    yaml_path = OUT_ROOT / f"{cond_name}.yaml"

    print(f"\n{cond_name}")
    print("  YAML   :", yaml_path)
    print("  Images :", count_images(out_img_dir))
    print("  Labels :", count_labels(out_lbl_dir))

print("\nSELESAI. DATASET ASLI TIDAK DIUBAH.")
