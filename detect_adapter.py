import os
import threading
from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("CRACK_MODEL_PATH", BASE_DIR / "models" / "best.pt"))

LOW_CRACK_RATIO = 0.01
MEDIUM_CRACK_RATIO = 0.05
MIN_CRACK_CONFIDENCE = 0.5

_model = None
_model_lock = threading.Lock()


def _load_model():
    global _model

    with _model_lock:
        if _model is not None:
            return _model

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"裂纹检测模型不存在: {MODEL_PATH}")

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("缺少 ultralytics 依赖，请先安装 requirements.txt 中的依赖。") from exc

        _model = YOLO(str(MODEL_PATH))
        return _model


def _level_from_ratio(ratio):
    if ratio <= 0:
        return "未发现明显裂纹"
    if ratio < LOW_CRACK_RATIO:
        return "轻微裂纹"
    if ratio < MEDIUM_CRACK_RATIO:
        return "中度裂纹"
    return "严重裂纹"


def _suggestion_from_level(level):
    if level == "未发现明显裂纹":
        return "未发现明显裂纹，建议继续保持定期巡检。"
    if level == "轻微裂纹":
        return "发现轻微裂纹，建议纳入后续复查并观察变化。"
    if level == "中度裂纹":
        return "发现中度裂纹，建议安排人工复核并评估维修方案。"
    return "发现严重裂纹，建议尽快安排现场复核和处置。"


def _empty_result(image=None, annotated_image=None, error=None):
    return {
        "has_crack": False,
        "confidence": 0.0,
        "level": "未发现明显裂纹" if error is None else "算法未运行",
        "suggestion": _suggestion_from_level("未发现明显裂纹") if error is None else str(error),
        "crack_count": 0,
        "crack_ratio": 0.0,
        "annotated_image": annotated_image if annotated_image is not None else image,
        "error": str(error) if error else None,
    }


def _draw_detections(image, boxes, confs, masks):
    annotated = image.copy()
    overlay = annotated.copy()
    height, width = image.shape[:2]

    crack_color = (0, 0, 255)
    crack_fill = (0, 0, 180)
    alpha = 0.38

    for index, mask in enumerate(masks):
        resized_mask = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST)
        mask_bool = resized_mask.astype(bool)
        overlay[mask_bool] = crack_fill

        contours, _ = cv2.findContours(resized_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(annotated, contours, -1, crack_color, 2)

        if len(boxes) > index:
            x1, y1, x2, y2 = [int(v) for v in boxes[index]]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), crack_color, 2)
            confidence = confs[index] if len(confs) > index else 0
            label = f"crack {confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                crack_color,
                2,
                cv2.LINE_AA,
            )

    return cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0)


def detect_crack_frame(frame):
    if frame is None:
        return _empty_result(error="图像为空，无法检测。")

    try:
        model = _load_model()
        results = model(frame, verbose=False)
        result = results[0]
    except Exception as exc:
        fallback = frame.copy()
        cv2.putText(
            fallback,
            "algorithm unavailable",
            (18, 36),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
        return _empty_result(image=frame, annotated_image=fallback, error=exc)

    boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else np.empty((0, 4))
    confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else np.empty((0,))

    if result.masks is None or result.masks.data is None:
        return _empty_result(image=frame, annotated_image=frame.copy())

    masks = (result.masks.data.cpu().numpy() > 0.5).astype(np.uint8)
    if len(masks) == 0:
        return _empty_result(image=frame, annotated_image=frame.copy())

    valid_indices = [
        index
        for index in range(len(masks))
        if index < len(confs) and confs[index] > MIN_CRACK_CONFIDENCE
    ]

    if not valid_indices:
        return _empty_result(image=frame, annotated_image=frame.copy())

    masks = masks[valid_indices]
    boxes = boxes[valid_indices] if len(boxes) else np.empty((0, 4))
    confs = confs[valid_indices] if len(confs) else np.empty((0,))

    annotated = _draw_detections(frame, boxes, confs, masks)
    height, width = frame.shape[:2]
    crack_pixels = int(
        sum(
            cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).sum()
            for mask in masks
        )
    )
    image_pixels = int(height * width)
    ratio = crack_pixels / image_pixels if image_pixels else 0.0
    confidence = float(confs.max()) if len(confs) else 0.0
    level = _level_from_ratio(ratio)

    return {
        "has_crack": True,
        "confidence": round(confidence, 4),
        "level": level,
        "suggestion": _suggestion_from_level(level),
        "crack_count": int(len(masks)),
        "crack_ratio": round(ratio, 6),
        "annotated_image": annotated,
        "error": None,
    }


def encode_jpeg(image, quality=85):
    success, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not success:
        raise RuntimeError("标注图像编码失败。")
    return encoded.tobytes()


def detect_crack(image_path, output_path=None):
    image = cv2.imread(str(image_path))
    if image is None:
        result = _empty_result(error=f"图像读取失败: {image_path}")
        if output_path:
            raise RuntimeError(result["suggestion"])
        return result

    result = detect_crack_frame(image)
    annotated = result.pop("annotated_image", image)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), annotated)

    return result
