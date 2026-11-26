import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from ultralytics import YOLOWorld

app = FastAPI()
# 首次运行会自动下载约 25MB 的轻量模型 yolov8s-worldv2.pt
model = YOLOWorld("yolov8s-worldv2.pt")
current_classes = ["chair", "table", "sofa", "bed", "trash can", "door", "cabinet"]
model.set_classes(current_classes)


@app.post("/detect")
async def detect(
    image: UploadFile = File(...),
    classes: str = Form(""),
    conf: float = Form(0.25),
):
    global current_classes
    if classes.strip():
        new_cls = [c.strip() for c in classes.split(",") if c.strip()]
        if new_cls != current_classes:
            model.set_classes(new_cls)
            current_classes = new_cls

    data = await image.read()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    results = model.predict(img, conf=conf, verbose=False)[0]

    detections = []
    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        cls_id = int(box.cls[0].item())
        score = float(box.conf[0].item())
        detections.append({
            "label": current_classes[cls_id],
            "score": round(score, 3),
            "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
        })
    return {"detections": detections}