
from io import BytesIO

import cv2
import numpy as np

from fastapi import FastAPI, File, HTTPException, UploadFile, Query # type: ignore
from fastapi.responses import StreamingResponse # type: ignore

from app.validation import validate_image
from app.inference import run_inference

app = FastAPI(
    title="YOLO Inference API",
    description="REST API for YOLO object detection",
    version="1.0.0"
)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    confidence: float = Query(default=0.25, gt=0, le=1)
):
    image = await validate_image(file)

    result = run_inference(image, confidence)

    predictions = []

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            score = float(box.conf.item())

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            predictions.append({
                "class_id": class_id,
                "class_name": result.names[class_id],
                "confidence": round(score, 4),
                "bbox": {
                    "x_min": round(x1, 2),
                    "y_min": round(y1, 2),
                    "x_max": round(x2, 2),
                    "y_max": round(y2, 2)
                }
            })

    return {
        "filename": file.filename,
        "total_detections": len(predictions),
        "predictions": predictions
    }


@app.post("/predict/images")
async def predict_image(file: UploadFile = File(...)):
    image = await validate_image(file)

    result = run_inference(image)

    annotated_image = result.plot()

    success, encoded_image = cv2.imencode(
        ".png",
        annotated_image
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Gagal menghasilkan gambar anotasi."
        )

    return StreamingResponse(
        BytesIO(encoded_image.tobytes()),
        media_type="image/png",
        headers={
            "Content-Disposition": "inline; filename=prediction.png"
        }
    )
