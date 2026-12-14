"""Fine-tune a YOLOv8n baseline on NEU-DET (CPU).

Corresponds to problem-definition lever L1 (baseline before quantization) and
the L5 minimal pilot. This run is CPU-only by design (see plan) -- no Jetson/
TensorRT numbers are produced here.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(PROJECT_ROOT / "configs" / "neu_det.yaml"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", default="yolov8n.pt", help="Pretrained checkpoint (auto-downloaded by ultralytics on first use)")
    parser.add_argument("--name", default="neu_det_baseline")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device="cpu",
        project=str(PROJECT_ROOT / "outputs" / "runs"),
        name=args.name,
        patience=15,
        verbose=True,
    )


if __name__ == "__main__":
    main()
