import time
import numpy as np
import torch
from ultralytics import YOLO, YOLOWorld

# 覆盖室内常见家具的高频静态词表（固化进 TensorRT 引擎）
HOME_CLASSES = [
    "dining table", "table", "chair", "sofa", "couch", "bed",
    "refrigerator", "door", "cabinet", "desk", "tv", "coffee table",
    "bookshelf", "trash can", "person",
]


def bench(model, img, half=False, warmup=20, runs=100):
    for _ in range(warmup):
        model.predict(img, imgsz=640, half=half, device=0, verbose=False)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        model.predict(img, imgsz=640, half=half, device=0, verbose=False)
        torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(latencies)
    mean_ms = float(np.mean(arr))
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / mean_ms
    return mean_ms, p95_ms, fps


def main():
    # 模拟真实 640x480 RGB 相机帧
    dummy_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

    print("1/3 Loading PyTorch YOLO-World...")
    pt_model = YOLOWorld("yolov8s-worldv2.pt")
    pt_model.set_classes(HOME_CLASSES)

    fp32_mean, fp32_p95, fp32_fps = bench(pt_model, dummy_img, half=False)
    print(f"[PyTorch FP32] mean={fp32_mean:.2f}ms | p95={fp32_p95:.2f}ms | FPS={fp32_fps:.1f}")

    fp16_mean, fp16_p95, fp16_fps = bench(pt_model, dummy_img, half=True)
    print(f"[PyTorch FP16] mean={fp16_mean:.2f}ms | p95={fp16_p95:.2f}ms | FPS={fp16_fps:.1f}")

    print("\n2/3 Exporting TensorRT FP16 engine (first build takes ~1-2 min)...")
    engine_path = pt_model.export(format="engine", half=True, imgsz=640, device=0)
    print(f"Exported TensorRT engine -> {engine_path}")

    print("\n3/3 Benchmarking TensorRT FP16 engine...")
    # 注意：加载固化词表后的 .engine 必须用 YOLO(..., task="detect")
    trt_model = YOLO(str(engine_path), task="detect")
    trt_mean, trt_p95, trt_fps = bench(trt_model, dummy_img, half=True)
    print(f"[TensorRT FP16] mean={trt_mean:.2f}ms | p95={trt_p95:.2f}ms | FPS={trt_fps:.1f}")

    speedup = fp32_mean / trt_mean
    print("\n=== Markdown Benchmark Table (RTX 3060 12GB, 640x480) ===")
    print("| Backend | Precision | Mean Latency (ms) | P95 Latency (ms) | Throughput (FPS) | Speedup |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: |")
    print(f"| PyTorch | FP32 | {fp32_mean:.2f} | {fp32_p95:.2f} | {fp32_fps:.1f} | 1.00× |")
    print(f"| PyTorch | FP16 | {fp16_mean:.2f} | {fp16_p95:.2f} | {fp16_fps:.1f} | {fp32_mean/fp16_mean:.2f}× |")
    print(f"| **TensorRT** | **FP16** | **{trt_mean:.2f}** | **{trt_p95:.2f}** | **{trt_fps:.1f}** | **{speedup:.2f}×** |")


if __name__ == "__main__":
    main()