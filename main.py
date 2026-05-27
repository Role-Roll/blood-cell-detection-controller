import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import serial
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

CHECKPOINTS = {
    "convnext_tiny": "checkpoints/best_convnext_tiny.pth",
    "resnet50": "checkpoints/best_resnet50.pth",
    "mobilenet_v3_large": "checkpoints/best_mobilenet_v3_large.pth",
    "efficientnet_b0": "checkpoints/best_efficientnet_b0.pth",
}


@dataclass
class ArduinoControl:
    threshold: float = 0.25
    nms: float = 0.50
    brightness: int = 0
    blur: int = 0
    mode: int = 0


def parse_arduino_line(line: str) -> ArduinoControl | None:
    line = line.strip()

    if not line.startswith("THR="):
        return None

    values = {}

    for part in line.split(","):
        if "=" not in part:
            continue
        key, value = part.split("=", 1)
        values[key.strip()] = value.strip()

    try:
        return ArduinoControl(
            threshold=float(values.get("THR", 0.25)),
            nms=float(values.get("NMS", 0.50)),
            brightness=int(values.get("BRI", 0)),
            blur=int(values.get("BLUR", 0)),
            mode=int(values.get("MODE", 0)),
        )
    except ValueError:
        return None


def apply_image_controls(image_bgr: np.ndarray, ctrl: ArduinoControl) -> np.ndarray:
    out = image_bgr.copy()

    # mode=1이면 brightness / blur까지 적용.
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


def iou(box, boxes):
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


def nms_numpy(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return []

    order = scores.argsort()[::-1]
    keep = []

    while len(order) > 0:
        idx = order[0]
        keep.append(idx)

        if len(order) == 1:
            break

        rest = order[1:]
        ious = iou(boxes[idx], boxes[rest])
        order = rest[ious <= iou_threshold]

    return keep


def filter_detections(boxes, labels, scores, threshold, nms_threshold):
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


def count_classes(labels):
    normal = int(np.sum(labels == 1))
    sickle = int(np.sum(labels == 2))
    wbc = int(np.sum(labels == 3))
    platelet = int(np.sum(labels == 4))

    review = 1 if sickle > 0 else 0
    return normal, sickle, wbc, platelet, review


def send_counts_to_arduino(ser, labels):
    normal, sickle, wbc, platelet, review = count_classes(labels)
    msg = f"N={normal},S={sickle},W={wbc},P={platelet},REVIEW={review}\n"
    ser.write(msg.encode("utf-8"))

def draw_detections_only(image_bgr, boxes, labels, scores):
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

def make_info_panel(image_height, ctrl, model_key, inference_ms, labels, panel_width=260):
    panel = np.zeros((image_height, panel_width, 3), dtype=np.uint8)

    normal, sickle, wbc, platelet, review = count_classes(labels)

    lines = [
        f"MODEL: {model_key}",
        "",
        f"THR   : {ctrl.threshold:.2f}",
        f"NMS   : {ctrl.nms:.2f}",
        f"BRI   : {ctrl.brightness}",
        f"BLUR  : {ctrl.blur}",
        f"MODE  : {ctrl.mode}",
        "",
        f"Normal    : {normal}",
        f"Sickle    : {sickle}",
        f"WBC       : {wbc}",
        f"Platelets : {platelet}",
        f"Review    : {review}",
        "",
        f"Inference : {inference_ms:.1f} ms",
    ]

    y = 40
    for line in lines:
        cv2.putText(
            panel,
            line,
            (20, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        y += 36

    # 색상 범례
    legend_y = y + 20
    legends = [
        ("Normal", CLASS_COLORS[1]),
        ("Sickle", CLASS_COLORS[2]),
        ("WBC", CLASS_COLORS[3]),
        ("Platelets", CLASS_COLORS[4]),
    ]

    for name, color in legends:
        cv2.rectangle(panel, (20, legend_y - 18), (45, legend_y + 2), color, -1)
        cv2.putText(
            panel,
            name,
            (60, legend_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        legend_y += 34

    return panel

def compose_display(image_with_boxes, info_panel):
    if image_with_boxes.shape[0] != info_panel.shape[0]:
        h = min(image_with_boxes.shape[0], info_panel.shape[0])
        image_with_boxes = image_with_boxes[:h]
        info_panel = info_panel[:h]

    return np.hstack([image_with_boxes, info_panel])

def robust_key(ctrl: ArduinoControl):
    """
    Rerun inference only when image transform meaningfully changes.
    This prevents running Faster R-CNN on every serial tick.
    """
    if ctrl.mode == 0:
        return (0, 0, 0)

    bri_bin = int(round(ctrl.brightness / 10) * 10)
    blur_bin = int(round(ctrl.blur / 2) * 2)

    return (1, bri_bin, blur_bin)


def run(port: str, image_path: str, model_key: str, baud: int):
    checkpoint = CHECKPOINTS[model_key]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")
    print(f"Model: {model_key}")
    print(f"Checkpoint: {checkpoint}")

    model = load_detector(model_key, checkpoint, device)

    original = cv2.imread(image_path)
    if original is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")

    latest_ctrl = ArduinoControl()
    latest_key = None

    cached_boxes = np.empty((0, 4), dtype=np.float32)
    cached_labels = np.empty((0,), dtype=np.int64)
    cached_scores = np.empty((0,), dtype=np.float32)
    cached_image = original.copy()
    inference_ms = 0.0

    print(f"Connecting to Arduino on {port} at {baud} baud...")

    cv2.namedWindow("Arduino Blood Cell Detection Demo", cv2.WINDOW_NORMAL)
    
    with serial.Serial(port, baud, timeout=1) as ser:
        time.sleep(2.0)
        print("Connected.")
        print("Q: quit")
        print("R: force rerun inference")

        last_send = 0.0
        force_rerun = True

        while True:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            ctrl = parse_arduino_line(raw) if raw else None

            if ctrl is not None:
                latest_ctrl = ctrl

            current_key = robust_key(latest_ctrl)

            if force_rerun or current_key != latest_key:
                cached_image = apply_image_controls(original, latest_ctrl)

                t0 = time.time()
                cached_boxes, cached_labels, cached_scores = run_inference(model, cached_image, device)
                inference_ms = (time.time() - t0) * 1000.0

                latest_key = current_key
                force_rerun = False

                print(
                    f"Inference | key={latest_key} | "
                    f"raw detections={len(cached_scores)} | {inference_ms:.1f}ms"
                )

            f_boxes, f_labels, f_scores = filter_detections(
                cached_boxes,
                cached_labels,
                cached_scores,
                latest_ctrl.threshold,
                latest_ctrl.nms,
            )

            vis_img = draw_detections_only(
                cached_image,
                f_boxes,
                f_labels,
                f_scores,
            )

            info_panel = make_info_panel(
                image_height=vis_img.shape[0],
                ctrl=latest_ctrl,
                model_key=model_key,
                inference_ms=inference_ms,
                labels=f_labels,
                panel_width=360,
            )

            vis = compose_display(vis_img, info_panel)

            vis_display = resize_for_display(vis, target_width=1400)
            cv2.imshow("Arduino Blood Cell Detection Demo", vis_display)

            now = time.time()
            if now - last_send > 0.2:
                send_counts_to_arduino(ser, f_labels)
                last_send = now

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("r"):
                force_rerun = True

    cv2.destroyAllWindows()
    
def resize_for_display(image, target_width=1200):
    h, w = image.shape[:2]

    if w >= target_width:
        return image

    scale = target_width / w
    new_w = int(w * scale)
    new_h = int(h * scale)

    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_NEAREST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=str, required=True, help="Arduino port, e.g. COM3")
    parser.add_argument("--image", type=str, required=True, help="Path to demo image")
    parser.add_argument(
        "--model",
        type=str,
        default="convnext_tiny",
        choices=["convnext_tiny", "resnet50", "mobilenet_v3_large", "efficientnet_b0"],
    )
    parser.add_argument("--baud", type=int, default=115200)

    args = parser.parse_args()
    run(args.port, args.image, args.model, args.baud)


if __name__ == "__main__":
    main()