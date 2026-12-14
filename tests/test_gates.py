"""Validation harness for the problem definition's section 05 gates.

Each test reports a REAL measurement on this machine. Where this environment
cannot produce a real number (Jetson Nano / Ryzen Embedded latency, active
learning / multi-annotator consistency -- none of which exist in this v1),
the test is skipped with an explicit reason instead of asserting a fabricated
pass. See README.md for the full gate status table.
"""
import sys
import time
from pathlib import Path

import psutil
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

WEIGHTS = PROJECT_ROOT / "outputs" / "runs" / "neu_det_baseline" / "weights" / "best.pt"
FP32_ONNX = PROJECT_ROOT / "outputs" / "export" / "neu_det_fp32.onnx"
INT8_ONNX = PROJECT_ROOT / "outputs" / "export" / "neu_det_int8.onnx"
GC10_IMAGES = PROJECT_ROOT / "data" / "gc10_det_sample" / "images"
GC10_LABELS = PROJECT_ROOT / "data" / "gc10_det_sample" / "labels"
NEU_VAL_IMAGES = PROJECT_ROOT / "data" / "neu_det" / "images" / "val"


def _require(path: Path, what: str):
    if not path.exists():
        pytest.skip(f"{what} not found at {path} -- run the corresponding step first (see README)")


def test_accuracy_per_class():
    """recall(scratches)>=0.85, precision>=0.92, F1>=0.88 on NEU-DET val."""
    _require(WEIGHTS, "trained checkpoint")
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    metrics = model.val(data=str(PROJECT_ROOT / "configs" / "neu_det.yaml"), verbose=False)

    names = metrics.names
    scratches_idx = [i for i, n in names.items() if n == "scratches"][0]
    recall_scratches = metrics.box.r[scratches_idx]
    precision_overall = metrics.box.mp
    f1_overall = metrics.box.f1.mean()

    report = (
        f"recall(scratches)={recall_scratches:.3f} (need >=0.85), "
        f"precision(mean)={precision_overall:.3f} (need >=0.92), "
        f"F1(mean)={f1_overall:.3f} (need >=0.88)"
    )
    print(report)
    assert recall_scratches >= 0.85, report
    assert precision_overall >= 0.92, report
    assert f1_overall >= 0.88, report


def test_model_size():
    """FP32 ONNX <=250MB, INT8 ONNX <=80MB."""
    _require(FP32_ONNX, "exported FP32 ONNX")
    _require(INT8_ONNX, "exported INT8 ONNX")

    fp32_mb = FP32_ONNX.stat().st_size / (1024 * 1024)
    int8_mb = INT8_ONNX.stat().st_size / (1024 * 1024)
    print(f"FP32: {fp32_mb:.2f} MB (need <=250MB), INT8: {int8_mb:.2f} MB (need <=80MB)")
    assert fp32_mb <= 250
    assert int8_mb <= 80


def test_inference_latency():
    """CPU latency measured here; Jetson Nano/Ryzen Embedded are NOT verified (no such hardware in this environment)."""
    _require(FP32_ONNX, "exported FP32 ONNX")
    from ultralytics import YOLO

    sample_images = list(NEU_VAL_IMAGES.glob("*.jpg"))
    if not sample_images:
        pytest.skip("no NEU-DET val images available for a latency sample")

    model = YOLO(str(FP32_ONNX))
    model.predict(source=str(sample_images[0]), verbose=False)  # warm up

    t0 = time.perf_counter()
    for img in sample_images[:20]:
        model.predict(source=str(img), verbose=False)
    elapsed_ms = (time.perf_counter() - t0) * 1000 / min(20, len(sample_images))

    print(f"measured CPU latency: {elapsed_ms:.1f} ms/image (this dev machine)")
    pytest.skip(
        f"informational only: {elapsed_ms:.1f} ms/image on this CPU. "
        "Jetson Nano <=150ms / Ryzen Embedded <=50ms targets remain UNVERIFIED -- no such hardware in this environment."
    )


def test_synthetic_to_real_gap():
    """Class-agnostic recall drop, NEU-DET val -> GC10-DET sample, target <=15 points."""
    _require(WEIGHTS, "trained checkpoint")
    if not GC10_IMAGES.exists() or not any(GC10_IMAGES.iterdir()):
        pytest.skip("GC10-DET sample not present")

    from domain_gap_eval import class_agnostic_recall
    from ultralytics import YOLO

    model = YOLO(str(WEIGHTS))
    neu_labels = PROJECT_ROOT / "data" / "neu_det" / "labels" / "val"
    in_domain, n_in = class_agnostic_recall(model, NEU_VAL_IMAGES, neu_labels, iou_thresh=0.3, conf=0.25)
    cross_domain, n_cross = class_agnostic_recall(model, GC10_IMAGES, GC10_LABELS, iou_thresh=0.3, conf=0.25)
    drop_points = (in_domain - cross_domain) * 100

    report = (
        f"in-domain recall={in_domain:.3f} ({n_in} gt), cross-domain recall={cross_domain:.3f} ({n_cross} gt), "
        f"drop={drop_points:.1f} points (need <=15). NOTE: class-agnostic localization proxy, "
        "not a true per-class comparison -- GC10-DET mirror used has no classes overlapping NEU-DET's."
    )
    print(report)
    assert drop_points <= 15, report


def test_annotation_efficiency():
    """N/A in v1: this run uses NEU-DET's existing professional labels as-is, no active learning loop."""
    pytest.skip(
        "not applicable in this version -- v1 uses NEU-DET's pre-existing labels directly. "
        "Active-learning / self-training annotation-light pipeline is roadmap item L3, out of scope here."
    )


def test_labeling_consistency():
    """N/A in v1: no multi-annotator relabeling exercise was performed."""
    pytest.skip(
        "not applicable -- this project uses NEU-DET's original single-source annotations, "
        "no multi-annotator relabeling was done, so Cohen's kappa cannot be computed."
    )


def test_deployment_smoke_test():
    """End-to-end: image -> model -> boxes+class+confidence -> annotated frame, <300ms & <2GB on this CPU."""
    _require(FP32_ONNX, "exported FP32 ONNX")
    sample_images = list(NEU_VAL_IMAGES.glob("*.jpg"))
    if not sample_images:
        pytest.skip("no sample image available")

    from ultralytics import YOLO

    process = psutil.Process()
    model = YOLO(str(FP32_ONNX))
    model.predict(source=str(sample_images[0]), verbose=False)  # warm up

    t0 = time.perf_counter()
    results = model.predict(source=str(sample_images[0]), conf=0.25, verbose=False)
    latency_ms = (time.perf_counter() - t0) * 1000
    mem_mb = process.memory_info().rss / (1024 * 1024)

    print(f"smoke test: latency={latency_ms:.1f}ms (need <300), memory={mem_mb:.1f}MB (need <2048), detections={len(results[0].boxes)}")
    assert latency_ms < 300
    assert mem_mb < 2048
