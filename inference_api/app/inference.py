
from app.model import model
from app.config import (
    DEVICE,
    IMAGE_SIZE,
    DEFAULT_CONFIDENCE,
    IOU_THRESHOLD,
    MAX_DETECTIONS
)


def run_inference(image, confidence=DEFAULT_CONFIDENCE):
    results = model.predict(
        source=image,
        imgsz=IMAGE_SIZE,
        conf=confidence,
        iou=IOU_THRESHOLD,
        max_det=MAX_DETECTIONS,
        device=DEVICE,
        augment=False,
        verbose=False
    )

    return results[0]
