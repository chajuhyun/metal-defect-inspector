"""Export the trained NEU-DET checkpoint to ONNX and an INT8-quantized ONNX.

This is the CPU-available stand-in for problem-definition lever L1
(TensorRT INT8): we don't have an NVIDIA GPU/Jetson in this environment, so
we use onnxruntime's dynamic INT8 quantization instead. TensorRT numbers
remain unverified until real edge hardware is available (see README).
"""
import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "outputs" / "runs" / "neu_det_baseline" / "weights" / "best.pt"))
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "outputs" / "export"))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    onnx_path = model.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True)
    onnx_path = Path(onnx_path)

    final_fp32 = out_dir / "neu_det_fp32.onnx"
    if onnx_path != final_fp32:
        final_fp32.write_bytes(onnx_path.read_bytes())

    quant_path = out_dir / "neu_det_int8.onnx"
    quantize_dynamic(str(final_fp32), str(quant_path), weight_type=QuantType.QInt8)

    fp32_mb = final_fp32.stat().st_size / (1024 * 1024)
    int8_mb = quant_path.stat().st_size / (1024 * 1024)
    print(f"FP32 ONNX: {final_fp32} ({fp32_mb:.1f} MB)")
    print(f"INT8 ONNX: {quant_path} ({int8_mb:.1f} MB)")


if __name__ == "__main__":
    main()
