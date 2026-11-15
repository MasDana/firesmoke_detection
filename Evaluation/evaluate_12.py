from pathlib import Path
import argparse
import csv
import gc

import torch
import ultralytics
from ultralytics import YOLO


# ============================================================
# 1. LOKASI PROYEK
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

EVAL_SETS = ROOT / "outputs" / "eval_sets"
OUTPUT = ROOT / "outputs" / "test_results"

SUMMARY = OUTPUT / "evaluation_summary.csv"

MODELS = {
    "E1": ROOT / "Models" / "E1" / "best.pt",
    "E2": ROOT / "Models" / "E2" / "best.pt",
    "E3": ROOT / "Models" / "E3" / "best.pt",
}

CONDITIONS = {
    "T1": "T1_original.yaml",
    "T2": "T2_brightness75.yaml",
    "T3": "T3_brightness50.yaml",
    "T4": "T4_brightness50_noise.yaml",
}

FIELDS = [
    "model",
    "condition",
    "precision_pct",
    "recall_pct",
    "map50_pct",
    "map5095_pct",
    "fire_precision_pct",
    "fire_recall_pct",
    "fire_ap50_pct",
    "fire_ap5095_pct",
    "smoke_precision_pct",
    "smoke_recall_pct",
    "smoke_ap50_pct",
    "smoke_ap5095_pct",
    "output_dir",
]


# ============================================================
# 2. ARGUMEN PROGRAM
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--all", action="store_true", help="Jalankan semua evaluasi yang belum selesai"
)

parser.add_argument("--model", choices=list(MODELS))

parser.add_argument("--condition", choices=list(CONDITIONS))

args = parser.parse_args()

if args.all:
    jobs = [(m, t) for m in MODELS for t in CONDITIONS]
else:
    if not args.model or not args.condition:
        parser.error("Gunakan --all atau --model E1 --condition T1")
    jobs = [(args.model, args.condition)]


# ============================================================
# 3. VALIDASI LINGKUNGAN
# ============================================================

if ultralytics.__version__ != "8.4.182":
    raise RuntimeError("Versi Ultralytics tidak sesuai")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA tidak tersedia")

for model_name, checkpoint in MODELS.items():
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

for condition, yaml_file in CONDITIONS.items():
    yaml_path = EVAL_SETS / yaml_file
    if not yaml_path.is_file():
        raise FileNotFoundError(yaml_path)

OUTPUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# 4. HASIL YANG SUDAH SELESAI
# ============================================================

completed = set()

if SUMMARY.is_file():
    with SUMMARY.open("r", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames != FIELDS:
            raise RuntimeError("Format evaluation_summary.csv tidak sesuai")

        for row in reader:
            completed.add((row["model"], row["condition"]))


# ============================================================
# 5. EVALUASI MODEL
# ============================================================


def evaluate(model_name, condition):
    checkpoint = MODELS[model_name]
    yaml_file = CONDITIONS[condition]

    data_yaml = EVAL_SETS / yaml_file
    run_name = f"{model_name}_{condition}"
    run_dir = OUTPUT / run_name

    if (model_name, condition) in completed:
        print(f"SKIP: {run_name} sudah selesai")
        return

    if run_dir.exists():
        raise RuntimeError(
            f"Folder {run_dir} sudah ada, "
            "tetapi hasil belum tercatat di CSV. "
            "Periksa folder sebelum menjalankan ulang."
        )

    print("\n" + "=" * 70)
    print("EVALUASI:", run_name)
    print("Model :", checkpoint)
    print("Data  :", data_yaml)
    print("=" * 70, flush=True)

    model = YOLO(str(checkpoint))

    metrics = model.val(
        data=str(data_yaml),
        split="test",
        imgsz=640,
        batch=8,
        device=0,
        workers=8,
        conf=0.001,
        iou=0.7,
        max_det=300,
        augment=False,
        rect=True,
        plots=True,
        save_json=False,
        project=str(OUTPUT),
        name=run_name,
        exist_ok=False,
        verbose=True,
    )

    # ========================================================
    # 6. METRIK PER KELAS
    # ========================================================

    class_results = {}

    for i, class_id in enumerate(metrics.box.ap_class_index):
        p, r, ap50, ap5095 = metrics.box.class_result(i)

        class_results[int(class_id)] = [
            float(p) * 100,
            float(r) * 100,
            float(ap50) * 100,
            float(ap5095) * 100,
        ]

    if set(class_results) != {0, 1}:
        raise RuntimeError("Hasil evaluasi tidak memuat kedua kelas Fire dan Smoke")

    fire = class_results[0]
    smoke = class_results[1]

    row = {
        "model": model_name,
        "condition": condition,
        "precision_pct": float(metrics.box.mp) * 100,
        "recall_pct": float(metrics.box.mr) * 100,
        "map50_pct": float(metrics.box.map50) * 100,
        "map5095_pct": float(metrics.box.map) * 100,
        "fire_precision_pct": fire[0],
        "fire_recall_pct": fire[1],
        "fire_ap50_pct": fire[2],
        "fire_ap5095_pct": fire[3],
        "smoke_precision_pct": smoke[0],
        "smoke_recall_pct": smoke[1],
        "smoke_ap50_pct": smoke[2],
        "smoke_ap5095_pct": smoke[3],
        "output_dir": str(run_dir),
    }

    # Simpan segera setelah satu evaluasi selesai
    with SUMMARY.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)

        if f.tell() == 0:
            writer.writeheader()

        writer.writerow(row)

    completed.add((model_name, condition))

    print("\nHASIL:", run_name)
    print(f"mAP@50    : {row['map50_pct']:.4f}%")
    print(f"mAP@50:95 : {row['map5095_pct']:.4f}%")
    print(f"Fire AP@50 : {fire[2]:.4f}%")
    print(f"Smoke AP@50: {smoke[2]:.4f}%")
    print("Tersimpan:", SUMMARY, flush=True)

    del model, metrics
    gc.collect()
    torch.cuda.empty_cache()


# ============================================================
# 7. JALANKAN
# ============================================================

for model_name, condition in jobs:
    evaluate(model_name, condition)

print("\nEVALUASI YANG DIMINTA SELESAI")
print("Ringkasan:", SUMMARY)
