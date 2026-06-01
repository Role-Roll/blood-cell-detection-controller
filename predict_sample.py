"""
Arduino 없이 checkpoint + samples 이미지로 바로 예측하는 간단 inference 스크립트.

실행 예시:
    uv run python predict_sample.py --checkpoint checkpoints/best_convnext_tiny.pth

    uv run python predict_sample.py \
        --model convnext_tiny \
        --checkpoint checkpoints/best_convnext_tiny.pth \
        --image samples/demo.jpg \
        --threshold 0.25 \
        --nms 0.50 \
        --mode 1 \
        --brightness 10 \
        --blur 3

출력:
    outputs/predict_sample/*.jpg      # bbox가 그려진 결과 이미지
    outputs/predict_sample/predictions.csv
"""

import argparse
import csv
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from model_loader import load_detector


CLASS_NAMES = {
    1: "Normal",
    2: "Sickle",
    3: "WBC",
    4: "Platelets",
}

CLASS_COLORS = {
    1: (80, 220, 80),
    2: (80, 80, 255),
    3: (255, 180, 80),
    4: (255, 80, 220),
}

DEFAULT_CHECKPOINTS = {
    "convnext_tiny": "checkpoints/best_convnext_tiny.pth",
    "resnet50": "checkpoints/best_resnet50.pth",
    "mobilenet_v3_large": "checkpoints/best_mobilenet_v3_large.pth",
    "efficientnet_b0": "checkpoints/best_efficientnet_b0.pth",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass
class DemoControl:
    # Arduino에서 오던 값을 여기서 임의로 고정해서 사용
    threshold: float = 0.25
    nms: float = 0.50
    brightness: int = 0
    blur: int = 0
    mode: int = 0  # 0: 원본 이미지, 1: brightness/blur 적용


def apply_image_controls(image_bgr: np.ndarray, ctrl: DemoControl) -> np.ndarray:
    out = image_bgr.copy()

    if ctrl.mode == 1:
        out = cv2.convertScaleAbs(out, alpha=1.0, beta=ctrl.brightness)

        if ctrl.blur > 0:
            k = int(ctrl.blur)
            if k % 2 == 0:
                k += 1
            k = max(1, min(k, 31))
            out = cv2.GaussianBlur(out, (k, k), 0)

    return out


def image_to_tensor(image_bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb = image_rgb.astype(np.float32) / 255.0
    tensor = torch.from_numpy(image_rgb).permute(2, 0, 1).contiguous()
    return tensor.to(device)


@torch.no_grad()
def run_inference(model, image_bgr: np.ndarray, device: torch.device):
    tensor = image_to_tensor(image_bgr, device)
    output = model([tensor])[0]

    boxes = output["boxes"].detach().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy()

    return boxes, labels, scores


def iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])

    inter_w = np.maximum(0, x2 - x1)
    inter_h = np.maximum(0, y2 - y1)
    inter = inter_w * inter_h

    area_box = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
    area_boxes = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])

    union = area_box + area_boxes - inter + 1e-6
    return inter / union


def nms_numpy(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    if len(boxes) == 0:
        return []

    order = scores.argsort()[::-1]
    keep = []

    while len(order) > 0:
        idx = int(order[0])
        keep.append(idx)

        if len(order) == 1:
            break

        rest = order[1:]
        ious = iou(boxes[idx], boxes[rest])
        order = rest[ious <= iou_threshold]

    return keep


def filter_detections(
    boxes: np.ndarray,
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    nms_threshold: float,
):
    keep = scores >= threshold

    boxes = boxes[keep]
    labels = labels[keep]
    scores = scores[keep]

    if len(boxes) == 0:
        return boxes, labels, scores

    final_keep = []

    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0]
        kept_local = nms_numpy(boxes[cls_idx], scores[cls_idx], nms_threshold)
        final_keep.extend(cls_idx[i] for i in kept_local)

    final_keep = np.array(final_keep, dtype=np.int64)
    return boxes[final_keep], labels[final_keep], scores[final_keep]


def count_classes(labels: np.ndarray) -> dict[str, int]:
    return {
        "Normal": int(np.sum(labels == 1)),
        "Sickle": int(np.sum(labels == 2)),
        "WBC": int(np.sum(labels == 3)),
        "Platelets": int(np.sum(labels == 4)),
        "Review": int(np.sum(labels == 2) > 0),
    }


def draw_detections(image_bgr: np.ndarray, boxes: np.ndarray, labels: np.ndarray, scores: np.ndarray) -> np.ndarray:
    out = image_bgr.copy()

    for box, label, score in zip(boxes, labels, scores):
        cls = int(label)
        color = CLASS_COLORS.get(cls, (0, 255, 0))
        x1, y1, x2, y2 = box.astype(int)

        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        name = CLASS_NAMES.get(cls, str(cls))
        text = f"{name} {score:.2f}"
        cv2.putText(
            out,
            text,
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

    return out


def collect_images(image: str | None, image_dir: str) -> list[Path]:
    if image is not None:
        paths = [Path(image)]
    else:
        root = Path(image_dir)
        paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)

    if not paths:
        raise FileNotFoundError(f"No image files found. image={image}, image_dir={image_dir}")

    for path in paths:
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")

    return paths


def main():
    parser = argparse.ArgumentParser(description="Run blood-cell detector without Arduino.")
    parser.add_argument(
        "--model",
        type=str,
        default="convnext_tiny",
        choices=["convnext_tiny", "resnet50", "mobilenet_v3_large", "efficientnet_b0"],
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint. If omitted, uses checkpoints/best_<model>.pth",
    )
    parser.add_argument("--image", type=str, default=None, help="Single image path. Example: samples/demo.jpg")
    parser.add_argument("--image_dir", type=str, default="samples", help="Directory containing sample images.")
    parser.add_argument("--out_dir", type=str, default="outputs/predict_sample")

    # Arduino에서 들어오던 값들을 CLI 옵션으로 직접 넣음
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--nms", type=float, default=0.50)
    parser.add_argument("--brightness", type=int, default=0)
    parser.add_argument("--blur", type=int, default=0)
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1])

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--show", action="store_true", help="Show OpenCV window after saving results.")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    checkpoint = Path(args.checkpoint or DEFAULT_CHECKPOINTS[args.model])
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint}\n"
            f"Put your .pth file there or pass --checkpoint path/to/file.pth"
        )

    ctrl = DemoControl(
        threshold=args.threshold,
        nms=args.nms,
        brightness=args.brightness,
        blur=args.blur,
        mode=args.mode,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    image_paths = collect_images(args.image, args.image_dir)

    print(f"Device     : {device}")
    print(f"Model      : {args.model}")
    print(f"Checkpoint : {checkpoint}")
    print(f"Images     : {len(image_paths)}")
    print(f"Settings   : threshold={ctrl.threshold}, nms={ctrl.nms}, brightness={ctrl.brightness}, blur={ctrl.blur}, mode={ctrl.mode}")

    model = load_detector(args.model, checkpoint, device)

    rows = []

    for image_path in image_paths:
        original = cv2.imread(str(image_path))
        if original is None:
            print(f"[SKIP] Could not read image: {image_path}")
            continue

        image = apply_image_controls(original, ctrl)

        t0 = time.time()
        boxes, labels, scores = run_inference(model, image, device)
        inference_ms = (time.time() - t0) * 1000.0

        boxes, labels, scores = filter_detections(
            boxes,
            labels,
            scores,
            threshold=ctrl.threshold,
            nms_threshold=ctrl.nms,
        )

        counts = count_classes(labels)
        vis = draw_detections(image, boxes, labels, scores)

        out_image_path = out_dir / f"{image_path.stem}_pred.jpg"
        cv2.imwrite(str(out_image_path), vis)

        print(
            f"[{image_path.name}] "
            f"detections={len(labels)} | "
            f"Normal={counts['Normal']} Sickle={counts['Sickle']} WBC={counts['WBC']} Platelets={counts['Platelets']} "
            f"Review={counts['Review']} | {inference_ms:.1f} ms"
        )

        for box, label, score in zip(boxes, labels, scores):
            x1, y1, x2, y2 = box.tolist()
            cls = int(label)
            rows.append({
                "image": str(image_path),
                "class_id": cls,
                "class_name": CLASS_NAMES.get(cls, str(cls)),
                "score": float(score),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2),
                "threshold": ctrl.threshold,
                "nms": ctrl.nms,
                "brightness": ctrl.brightness,
                "blur": ctrl.blur,
                "mode": ctrl.mode,
                "inference_ms": inference_ms,
                "output_image": str(out_image_path),
            })

        if args.show:
            cv2.imshow("Prediction", vis)
            cv2.waitKey(0)

    csv_path = out_dir / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "image", "class_id", "class_name", "score",
            "x1", "y1", "x2", "y2",
            "threshold", "nms", "brightness", "blur", "mode",
            "inference_ms", "output_image",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    if args.show:
        cv2.destroyAllWindows()

    print(f"Saved annotated images to: {out_dir}")
    print(f"Saved CSV to: {csv_path}")


if __name__ == "__main__":
    main()
