"""Single-image defect inference: image -> boxes + class + confidence -> annotated image.

This is the deployment_smoke_test from the problem definition's validation
harness (05): end-to-end path with latency and memory measured on THIS CPU.
No Jetson/Ryzen Embedded hardware is available in this environment -- those
numbers stay unverified (see README status table).
"""
import argparse
import time
from pathlib import Path

import psutil
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "outputs" / "export" / "neu_det_fp32.onnx"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "outputs" / "smoke_test_result.jpg"))
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    process = psutil.Process()
    mem_before_mb = process.memory_info().rss / (1024 * 1024)

    model = YOLO(args.weights)

    t0 = time.perf_counter()
    results = model.predict(source=args.image, conf=args.conf, verbose=False)
    latency_ms = (time.perf_counter() - t0) * 1000

    mem_after_mb = process.memory_info().rss / (1024 * 1024)

    result = results[0]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    result.save(filename=args.out)

    print(f"latency: {latency_ms:.1f} ms (CPU, this machine -- not Jetson/Ryzen Embedded)")
    print(f"peak process memory: {mem_after_mb:.1f} MB (delta {mem_after_mb - mem_before_mb:+.1f} MB)")
    print(f"detections: {len(result.boxes)}")
    for box in result.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        xyxy = box.xyxy.squeeze().tolist()
        print(f"  class={result.names[cls_id]} conf={conf:.2f} box={[round(v, 1) for v in xyxy]}")
    print(f"annotated image saved to: {args.out}")


if __name__ == "__main__":
    main()
