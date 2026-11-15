from pathlib import Path
import csv
import random
import gc

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ============================================================
# 1. KONFIGURASI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "outputs" / "eval_sets" / "T4_brightness50_noise"

IMAGES = DATA / "images" / "test"
LABELS = DATA / "labels" / "test"

OUTPUT = ROOT / "outputs" / "test_results" / "Error_Analysis_T4"

MODELS = {
    "E1": ROOT / "Models" / "E1" / "best.pt",
    "E2": ROOT / "Models" / "E2" / "best.pt",
    "E3": ROOT / "Models" / "E3" / "best.pt",
}

N_PER_CATEGORY = 40
SEED = 42

CONF = 0.25
MATCH_IOU = 0.50
NMS_IOU = 0.70

CLASS_NAMES = {0: "Fire", 1: "Smoke"}

# Mencegah hasil lama tertimpa
if OUTPUT.exists():
    raise FileExistsError(f"Output sudah ada: {OUTPUT}")

for path in [IMAGES, LABELS]:
    if not path.is_dir():
        raise FileNotFoundError(path)

for path in MODELS.values():
    if not path.is_file():
        raise FileNotFoundError(path)


# ============================================================
# 2. MEMILIH SAMPEL TERSTRATIFIKASI
# ============================================================

rng = random.Random(SEED)

groups = {
    "fire_only": [],
    "smoke_only": [],
    "both": [],
    "negative": [],
}

for image_path in sorted(IMAGES.iterdir()):
    if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        continue

    label_path = LABELS / (image_path.stem + ".txt")

    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    lines = label_path.read_text().splitlines()

    classes = {int(float(line.split()[0])) for line in lines if line.strip()}

    if classes == {0}:
        category = "fire_only"
    elif classes == {1}:
        category = "smoke_only"
    elif classes == {0, 1}:
        category = "both"
    elif not classes:
        category = "negative"
    else:
        raise RuntimeError(f"Kelas tidak dikenal: {label_path}")

    groups[category].append(image_path)

samples = []
sample_categories = {}

for category, paths in groups.items():
    rng.shuffle(paths)

    if len(paths) < N_PER_CATEGORY:
        raise RuntimeError(f"Sampel {category} tidak mencukupi")

    selected = paths[:N_PER_CATEGORY]
    samples.extend(selected)

    for path in selected:
        sample_categories[path.name] = category

print("JUMLAH SAMPEL:", len(samples), flush=True)


# ============================================================
# 3. MEMBACA GROUND TRUTH
# ============================================================


def read_ground_truth(image_path, width, height):
    label_path = LABELS / (image_path.stem + ".txt")
    result = []

    for line in label_path.read_text().splitlines():
        if not line.strip():
            continue

        cls, x, y, w, h = map(float, line.split())

        xyxy = [
            (x - w / 2) * width,
            (y - h / 2) * height,
            (x + w / 2) * width,
            (y + h / 2) * height,
        ]

        # Bounding box di tepi gambar dibatasi pada area citra
        xyxy = [
            float(np.clip(xyxy[0], 0, width)),
            float(np.clip(xyxy[1], 0, height)),
            float(np.clip(xyxy[2], 0, width)),
            float(np.clip(xyxy[3], 0, height)),
        ]

        result.append(
            {
                "cls": int(cls),
                "box": xyxy,
            }
        )

    return result


# ============================================================
# 4. MENGHITUNG IOU
# ============================================================


def calculate_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)

    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])

    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


# ============================================================
# 5. PENC0C0KAN TP, FP, DAN FN
# ============================================================


def match_predictions(gt, predictions):
    matched_gt = set()
    statuses = ["FP"] * len(predictions)

    # Prediksi dengan confidence tertinggi diproses dulu
    order = sorted(
        range(len(predictions)),
        key=lambda i: predictions[i]["conf"],
        reverse=True,
    )

    for pi in order:
        pred = predictions[pi]

        best_iou = MATCH_IOU
        best_gt = None

        for gi, truth in enumerate(gt):
            if gi in matched_gt:
                continue

            if pred["cls"] != truth["cls"]:
                continue

            iou = calculate_iou(pred["box"], truth["box"])

            if iou >= best_iou:
                best_iou = iou
                best_gt = gi

        if best_gt is not None:
            matched_gt.add(best_gt)
            statuses[pi] = "TP"

    missed = [i for i in range(len(gt)) if i not in matched_gt]

    counts = {
        "TP_fire": 0,
        "FP_fire": 0,
        "FN_fire": 0,
        "TP_smoke": 0,
        "FP_smoke": 0,
        "FN_smoke": 0,
    }

    for pred, status in zip(predictions, statuses):
        suffix = "fire" if pred["cls"] == 0 else "smoke"
        counts[f"{status}_{suffix}"] += 1

    for gi in missed:
        suffix = "fire" if gt[gi]["cls"] == 0 else "smoke"
        counts[f"FN_{suffix}"] += 1

    return {
        "counts": counts,
        "statuses": statuses,
        "missed": missed,
        "predictions": predictions,
    }


# ============================================================
# 6. INFERENSI KETIGA MODEL
# ============================================================

results = {name: {} for name in MODELS}
image_paths = [str(p) for p in samples]

for model_name, checkpoint in MODELS.items():
    print(f"\nINFERENSI {model_name}: {checkpoint}", flush=True)

    model = YOLO(str(checkpoint))

    predictions_stream = model.predict(
        source=image_paths,
        imgsz=640,
        conf=CONF,
        iou=NMS_IOU,
        max_det=300,
        device=0,
        batch=8,
        stream=True,
        augment=False,
        save=False,
        verbose=False,
    )

    for result in predictions_stream:
        name = Path(result.path).name

        predictions = []

        if result.boxes is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()

            for box, cls, score in zip(boxes, classes, scores):
                predictions.append(
                    {
                        "cls": int(cls),
                        "conf": float(score),
                        "box": box.tolist(),
                    }
                )

        width = result.orig_shape[1]
        height = result.orig_shape[0]

        gt = read_ground_truth(Path(result.path), width, height)

        matched = match_predictions(gt, predictions)

        results[model_name][name] = matched

    if len(results[model_name]) != len(samples):
        raise RuntimeError(f"Jumlah hasil {model_name} tidak sesuai")

    del model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"{model_name} SELESAI", flush=True)


# ============================================================
# 7. MENYIMPAN HASIL KUANTITATIF SAMPEL
# ============================================================

OUTPUT.mkdir(parents=True, exist_ok=False)

csv_path = OUTPUT / "sample_error_analysis.csv"

with csv_path.open("w", newline="") as f:
    fields = [
        "image",
        "category",
        "model",
        "TP_fire",
        "FP_fire",
        "FN_fire",
        "TP_smoke",
        "FP_smoke",
        "FN_smoke",
    ]

    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()

    for path in samples:
        for model_name in MODELS:
            counts = results[model_name][path.name]["counts"]

            writer.writerow(
                {
                    "image": path.name,
                    "category": sample_categories[path.name],
                    "model": model_name,
                    **counts,
                }
            )


# ============================================================
# 8. VISUALISASI GROUND TRUTH DAN PREDIKSI
# ============================================================


def draw_boxes(image, boxes, color, labels):
    for item, label in zip(boxes, labels):
        x1, y1, x2, y2 = map(int, item["box"])

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        cv2.putText(
            image,
            label,
            (max(0, x1), max(20, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )


def make_panel(original, title, gt, analysis=None):
    img = original.copy()

    if analysis is None:
        labels = [f"GT {CLASS_NAMES[obj['cls']]}" for obj in gt]
        draw_boxes(img, gt, (255, 150, 0), labels)

    else:
        predictions = analysis["predictions"]
        statuses = analysis["statuses"]

        for pred, status in zip(predictions, statuses):
            color = (0, 210, 0) if status == "TP" else (0, 0, 255)

            label = f"{status} {CLASS_NAMES[pred['cls']]} {pred['conf']:.2f}"

            draw_boxes(img, [pred], color, [label])

        for gi in analysis["missed"]:
            truth = gt[gi]
            label = f"FN {CLASS_NAMES[truth['cls']]}"
            draw_boxes(img, [truth], (0, 165, 255), [label])

    # Letterbox agar rasio gambar asli tetap terjaga
    panel_w, panel_h = 500, 360
    canvas = np.full((panel_h, panel_w, 3), 32, dtype=np.uint8)

    h, w = img.shape[:2]
    scale = min(panel_w / w, 310 / h)

    nw = max(1, int(w * scale))
    nh = max(1, int(h * scale))

    resized = cv2.resize(img, (nw, nh))

    x = (panel_w - nw) // 2
    y = 40 + (310 - nh) // 2

    canvas[y : y + nh, x : x + nw] = resized

    cv2.putText(
        canvas, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
    )

    return canvas


def save_comparison(image_path, destination):
    image = cv2.imread(str(image_path))

    if image is None:
        raise RuntimeError(image_path)

    h, w = image.shape[:2]
    gt = read_ground_truth(image_path, w, h)

    panels = [
        make_panel(image, "GROUND TRUTH", gt),
    ]

    for model_name in MODELS:
        r = results[model_name][image_path.name]
        c = r["counts"]

        tp = c["TP_fire"] + c["TP_smoke"]
        fp = c["FP_fire"] + c["FP_smoke"]
        fn = c["FN_fire"] + c["FN_smoke"]

        panels.append(
            make_panel(
                image,
                f"{model_name} | TP:{tp} FP:{fp} FN:{fn}",
                gt,
                r,
            )
        )

    comparison = np.vstack(
        [
            np.hstack(panels[:2]),
            np.hstack(panels[2:]),
        ]
    )

    if not cv2.imwrite(str(destination), comparison):
        raise RuntimeError(f"Gagal menyimpan: {destination}")


# ============================================================
# 9. PEMILIHAN CONTOH KESALAHAN
# ============================================================


def get_count(filename, model, key):
    return results[model][filename]["counts"][key]


def total(filename, model, kind):
    return sum(get_count(filename, model, f"{kind}_{cls}") for cls in ("fire", "smoke"))


CASE_RULES = {
    "E3_recovers_fire": lambda n: (
        get_count(n, "E3", "FN_fire")
        < min(get_count(n, "E1", "FN_fire"), get_count(n, "E2", "FN_fire"))
    ),
    "E3_recovers_smoke": lambda n: (
        get_count(n, "E3", "FN_smoke")
        < min(get_count(n, "E1", "FN_smoke"), get_count(n, "E2", "FN_smoke"))
    ),
    "E3_reduces_false_positives": lambda n: (
        total(n, "E3", "FP") < min(total(n, "E1", "FP"), total(n, "E2", "FP"))
    ),
    "E3_worse_than_both": lambda n: (
        total(n, "E3", "FN") > max(total(n, "E1", "FN"), total(n, "E2", "FN"))
        or total(n, "E3", "FP") > max(total(n, "E1", "FP"), total(n, "E2", "FP"))
    ),
    "all_models_have_misses": lambda n: all(total(n, m, "FN") > 0 for m in MODELS),
    "false_alarms_on_negative": lambda n: (
        sample_categories[n] == "negative"
        and any(total(n, m, "FP") > 0 for m in MODELS)
    ),
}

used_images = set()
case_rows = []

for category, rule in CASE_RULES.items():
    folder = OUTPUT / category
    selected = []

    for path in samples:
        name = path.name

        if name in used_images:
            continue

        if rule(name):
            selected.append(path)
            used_images.add(name)

        if len(selected) == 3:
            break

    if selected:
        folder.mkdir(parents=True, exist_ok=True)

    for index, image_path in enumerate(selected, 1):
        out = folder / f"{index:02d}_{image_path.stem}.jpg"

        save_comparison(image_path, out)

        case_rows.append(
            {
                "category": category,
                "image": image_path.name,
                "comparison": str(out),
            }
        )

    print(f"{category}: {len(selected)} contoh", flush=True)

case_csv = OUTPUT / "selected_cases.csv"

with case_csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=["category", "image", "comparison"])
    writer.writeheader()
    writer.writerows(case_rows)


# ============================================================
# 10. RINGKASAN
# ============================================================

print("\n" + "=" * 65)
print("ANALISIS KESALAHAN SELESAI")
print("=" * 65)

print("Jumlah sampel:", len(samples))
print("Confidence  :", CONF)
print("Matching IoU:", MATCH_IOU)
print("Output      :", OUTPUT)

print("\nFile:")
print("-", csv_path)
print("-", case_csv)
print("\nDataset asli dan checkpoint tidak diubah.")
