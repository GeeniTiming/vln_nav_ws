import time
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from ultralytics import YOLO, YOLOWorld

BASE_DIR = Path(__file__).resolve().parent
ENGINE_PATH = BASE_DIR / "yolov8s-worldv2.engine"
PT_PATH = BASE_DIR / "yolov8s-worldv2.pt"

HOME_CLASSES = [
    "dining table",
    "table",
    "chair",
    "sofa",
    "couch",
    "bed",
    "refrigerator",
    "door",
    "cabinet",
    "desk",
    "tv",
    "coffee table",
    "bookshelf",
    "trash can",
    "person",
]
HOME_SET = set(HOME_CLASSES)

app = FastAPI(title="Hybrid TensorRT/PyTorch Open-Vocabulary Perception Server")

trt_model = YOLO(str(ENGINE_PATH), task="detect") if ENGINE_PATH.exists() else None
pt_model = None
pt_current_classes = []


def get_pt_model(classes_list):
    global pt_model, pt_current_classes
    if pt_model is None:
        pt_model = YOLOWorld(str(PT_PATH if PT_PATH.exists() else "yolov8s-worldv2.pt"))
    if classes_list != pt_current_classes:
        pt_model.set_classes(classes_list)
        pt_current_classes = list(classes_list)
    return pt_model


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "trt_ready": trt_model is not None,
        "engine_path": ENGINE_PATH.name,
        "home_classes": HOME_CLASSES,
    }


@app.post("/detect")
async def detect(
    image: UploadFile = File(...),
    classes: str = Form(""),
    conf: float = Form(0.45),
):
    req_classes = [c.strip().lower() for c in classes.split(",") if c.strip()]
    if not req_classes:
        req_classes = list(HOME_CLASSES)

    data = await image.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    t0 = time.perf_counter()
    use_trt = trt_model is not None and set(req_classes).issubset(HOME_SET)
    detections = []

    if use_trt:
        backend = "tensorrt_fp16"
        res = trt_model.predict(
            img, imgsz=640, half=True, conf=conf, device=0, verbose=False
        )[0]
        req_set = set(req_classes)
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            if cls_id >= len(HOME_CLASSES):
                continue
            label = HOME_CLASSES[cls_id]
            if label not in req_set:
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "label": label,
                    "score": round(float(box.conf[0].item()), 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
            )
    else:
        backend = "pytorch_open_vocab"
        model = get_pt_model(req_classes)
        res = model.predict(
            img, imgsz=640, half=True, conf=conf, device=0, verbose=False
        )[0]
        for box in res.boxes:
            cls_id = int(box.cls[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "label": pt_current_classes[cls_id],
                    "score": round(float(box.conf[0].item()), 3),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                }
            )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {"backend": backend, "latency_ms": latency_ms, "detections": detections}
