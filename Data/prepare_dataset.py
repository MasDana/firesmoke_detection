
from pathlib import Path
from collections import Counter
import csv
import shutil

# ============================================================
# 1. KONFIGURASI DIREKTORI
# ============================================================

SOURCE = Path(
    "/home/robot/Documents/DEVA/FASDD_CV/extracted/FASDD_CV"
)

DEST = Path(
    "/home/robot/Documents/DEVA/FASDD_CV_Kaggle_Training"
)

YOLO = SOURCE / "annotations" / "YOLO_CV"
LABELS = YOLO / "labels"

# Jumlah gambar sesuai split asli Kaggle
SPLITS = {
    "train": 47660,
    "val": 31770,
    "test": 15884,
}

# ============================================================
# 2. DAFTAR GAMBAR YANG DIKECUALIKAN
# ============================================================

# Gambar dengan anotasi bounding box berdimensi nol
# Tidak digunakan dalam training, validation, atau testing.

EXCLUDED_IMAGES = {
    "bothFireAndSmoke_CV018145.jpg": {
        "split": "train",
        "reason": "Bounding box Fire memiliki width=0",
        "line": 1,
        "class_id": 0,
        "dimension_index": 3,
    },
    "bothFireAndSmoke_CV001979.jpg": {
        "split": "train",
        "reason": "Bounding box Fire memiliki width=0",
        "line": 3,
        "class_id": 0,
        "dimension_index": 3,
    },
    "bothFireAndSmoke_CV010851.jpg": {
        "split": "val",
        "reason": "Bounding box Smoke memiliki height=0",
        "line": 3,
        "class_id": 1,
        "dimension_index": 4,
    },
}

# ============================================================
# 3. VALIDASI FOLDER TUJUAN
# ============================================================

if DEST.exists():
    raise SystemExit(
        f"Folder tujuan sudah ada: {DEST}\n"
        "Periksa folder tersebut terlebih dahulu agar "
        "tidak menimpa dataset yang sudah tersedia."
    )

# ============================================================
# 4. VALIDASI PEMBAGIAN DATASET ASLI
# ============================================================

split_entries = {}
all_names = set()

for split, expected in SPLITS.items():

    split_file = YOLO / f"{split}.txt"

    entries = [
        Path(line.strip()).name
        for line in split_file.read_text().splitlines()
        if line.strip()
    ]

    if len(entries) != expected:
        raise ValueError(
            f"Jumlah gambar {split} tidak sesuai."
        )

    if len(entries) != len(set(entries)):
        raise ValueError(
            f"Terdapat duplikasi dalam {split}."
        )

    if all_names.intersection(entries):
        raise ValueError(
            f"Terdapat overlap pada split {split}."
        )

    all_names.update(entries)
    split_entries[split] = entries

if len(all_names) != 95314:
    raise ValueError("Total dataset asli tidak sesuai.")

# ============================================================
# 5. VALIDASI GAMBAR YANG AKAN DIKECUALIKAN
# ============================================================

for filename, info in EXCLUDED_IMAGES.items():

    split = info["split"]

    if filename not in split_entries[split]:
        raise ValueError(
            f"{filename} tidak ditemukan dalam split {split}."
        )

    label_name = Path(filename).stem + ".txt"
    label_path = LABELS / label_name

    lines = label_path.read_text().splitlines()

    parts = lines[info["line"] - 1].split()

    if len(parts) != 5:
        raise ValueError(
            f"Format anotasi tidak sesuai: {label_name}"
        )

    if int(parts[0]) != info["class_id"]:
        raise ValueError(
            f"Class ID tidak sesuai: {label_name}"
        )

    if float(parts[info["dimension_index"]]) != 0.0:
        raise ValueError(
            f"Bounding box tidak berdimensi nol: {label_name}"
        )

print("Validasi split dan daftar pengecualian berhasil.")

# ============================================================
# 6. MENYIAPKAN DATASET TRAINING
# ============================================================

counts = Counter()
excluded_log = []

for split, entries in split_entries.items():

    img_out = DEST / "images" / split
    lbl_out = DEST / "labels" / split

    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    print(f"\nMenyiapkan subset {split.upper()}...", flush=True)

    for number, filename in enumerate(entries, 1):

        image = SOURCE / "images" / filename

        label_name = Path(filename).stem + ".txt"
        label = LABELS / label_name

        # Pastikan gambar dan anotasi tersedia
        if not image.is_file():
            raise FileNotFoundError(image)

        if not label.is_file():
            raise FileNotFoundError(label)

        # Lewati gambar yang memiliki anotasi bermasalah
        if filename in EXCLUDED_IMAGES:

            info = EXCLUDED_IMAGES[filename]

            excluded_log.append([
                split,
                filename,
                label_name,
                info["reason"],
            ])

            print(f"  DIKECUALIKAN: {filename}")
            continue

        # Symlink gambar tanpa menggandakan file asli
        (img_out / filename).symlink_to(image)

        # Salin anotasi YOLO apa adanya
        shutil.copy2(
            label,
            lbl_out / label_name
        )

        counts[split] += 1

        if number % 10000 == 0:
            print(
                f"  Diproses: {number:,}/{len(entries):,}",
                flush=True
            )

# ============================================================
# 7. SIMPAN LAPORAN PENGECUALIAN
# ============================================================

with (DEST / "exclusion_log.csv").open(
    "w", newline=""
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "split",
        "image_filename",
        "annotation_filename",
        "reason",
    ])

    writer.writerows(excluded_log)

# ============================================================
# 8. BUAT DATA.YAML
# ============================================================

data_yaml = f"""path: {DEST}
train: images/train
val: images/val
test: images/test

nc: 2
names:
  0: fire
  1: smoke
"""

(DEST / "data.yaml").write_text(data_yaml)

# ============================================================
# 9. VALIDASI HASIL AKHIR
# ============================================================

EXPECTED_FINAL = {
    "train": 47658,
    "val": 31769,
    "test": 15884,
}

for split, expected in EXPECTED_FINAL.items():
    assert counts[split] == expected, (
        f"Jumlah {split} tidak sesuai."
    )

assert len(excluded_log) == 3
assert sum(counts.values()) == 95311

# ============================================================
# 10. LAPORAN
# ============================================================

print("\n" + "=" * 65)
print("PERSIAPAN DATASET FASDD_CV SELESAI")
print("=" * 65)

for split in SPLITS:
    print(f"{split.upper():6}: {counts[split]:,} gambar")

print("-" * 65)
print(f"Total gambar digunakan : {sum(counts.values()):,}")
print(f"Total gambar dikeluarkan: {len(excluded_log)}")
print(f"Dataset training       : {DEST}")
print("Dataset asli Kaggle    : TIDAK DIUBAH")
print("=" * 65)
