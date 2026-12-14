"""Cross-domain (synthetic_to_real_gap-style) check: NEU-DET-trained model vs GC10-DET sample.

IMPORTANT CAVEAT: the GC10-DET mirror we could actually pull (gg123654/GC10-NET,
see data/licenses/GC10-DET_LICENSE.txt) uses a 7-class taxonomy (crescent_gap,
oil_spot, punching, silk_spot, waist_fold, water_spot, weld_line) that does NOT
overlap with NEU-DET's 6 classes (crazing, inclusion, patches, pitted_surface,
rolled-in_scale, scratches) -- the "inclusion" class we originally planned to
share between the two datasets isn't present in this repackaging. A model
trained only on NEU-DET has no way to predict GC10's class names correctly.

So this script measures a CLASS-AGNOSTIC localization proxy instead: does the
model detect *some* defect near where a real defect is annotated, regardless
of which of its 6 NEU-DET class labels it guesses? We compute this same
class-agnostic recall on NEU-DET's own validation set as the in-domain
reference point, then compare. This is a narrower claim than a true per-class
domain-gap measurement, and is reported as such -- not padded into a false
apples-to-apples accuracy comparison.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def yolo_label_to_xyxy(line: str, img_w: int, img_h: int):
    _, xc, yc, w, h = line.split()
    xc, yc, w, h = float(xc) * img_w, float(yc) * img_h, float(w) * img_w, float(h) * img_h
    return [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]


def class_agnostic_recall(model: YOLO, images_dir: Path, labels_dir: Path, iou_thresh: float, conf: float):
    import cv2

    n_gt, n_matched = 0, 0
    for img_path in sorted(images_dir.glob("*.jpg")):
        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            continue
        img = cv2.imread(str(img_path))
        h, w = img.shape[:2]
        gt_boxes = [yolo_label_to_xyxy(line, w, h) for line in label_path.read_text().strip().splitlines() if line.strip()]
        if not gt_boxes:
            continue

        result = model.predict(source=str(img_path), conf=conf, verbose=False)[0]
        pred_boxes = [b.tolist() for b in result.boxes.xyxy] if len(result.boxes) else []

        for gt in gt_boxes:
            n_gt += 1
            if any(iou(gt, pred) >= iou_thresh for pred in pred_boxes):
                n_matched += 1

    return n_matched / n_gt if n_gt else 0.0, n_gt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", default=str(PROJECT_ROOT / "outputs" / "runs" / "neu_det_baseline" / "weights" / "best.pt"))
    parser.add_argument("--neu-val-images", default=str(PROJECT_ROOT / "data" / "neu_det" / "images" / "val"))
    parser.add_argument("--neu-val-labels", default=str(PROJECT_ROOT / "data" / "neu_det" / "labels" / "val"))
    parser.add_argument("--gc10-images", default=str(PROJECT_ROOT / "data" / "gc10_det_sample" / "images"))
    parser.add_argument("--gc10-labels", default=str(PROJECT_ROOT / "data" / "gc10_det_sample" / "labels"))
    parser.add_argument("--iou-thresh", type=float, default=0.3)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    model = YOLO(args.weights)

    in_domain_recall, n_in = class_agnostic_recall(
        model, Path(args.neu_val_images), Path(args.neu_val_labels), args.iou_thresh, args.conf
    )
    cross_domain_recall, n_cross = class_agnostic_recall(
        model, Path(args.gc10_images), Path(args.gc10_labels), args.iou_thresh, args.conf
    )

    drop = in_domain_recall - cross_domain_recall
    print(f"in-domain (NEU-DET val) class-agnostic recall:  {in_domain_recall:.3f}  ({n_in} gt boxes)")
    print(f"cross-domain (GC10-DET sample) class-agnostic recall: {cross_domain_recall:.3f}  ({n_cross} gt boxes)")
    print(f"recall drop: {drop:.3f}  ({drop * 100:.1f} points)")
    print("NOTE: class-agnostic localization proxy only -- see module docstring for why per-class comparison isn't possible with this GC10-DET mirror.")


if __name__ == "__main__":
    main()
