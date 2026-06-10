"""Run YOLO inference on image.png using the ONNX model."""

import json
from pathlib import Path

import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "yolo11n.onnx"
IMAGE_PATH = ROOT / "image.png"
OUTPUT_IMAGE = ROOT / "outputs" / "onnx_result.jpg"
RESULTS_PATH = ROOT / "outputs" / "onnx_results.json"


def format_detections(result) -> list[dict]:
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        return []

    names = result.names
    detections = []
    for box in boxes:
        cls_id = int(box.cls[0])
        detections.append(
            {
                "class": names[cls_id],
                "class_id": cls_id,
                "confidence": round(float(box.conf[0]), 4),
                "bbox": {
                    "x1": round(float(box.xyxy[0][0]), 1),
                    "y1": round(float(box.xyxy[0][1]), 1),
                    "x2": round(float(box.xyxy[0][2]), 1),
                    "y2": round(float(box.xyxy[0][3]), 1),
                },
            }
        )
    return detections


def print_detections(detections: list[dict]) -> None:
    for det in detections:
        bbox = det["bbox"]
        label = det["class"].capitalize()
        print(f"{label}: {det['confidence']:.2f}")
        print(
            f"Bounding Box: "
            f"[{bbox['x1']:.0f}, {bbox['y1']:.0f}, {bbox['x2']:.0f}, {bbox['y2']:.0f}]"
        )
        print()


def main() -> None:
    OUTPUT_IMAGE.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH), task="detect")
    results = model.predict(source=str(IMAGE_PATH), save=False)

    detections = format_detections(results[0])
    annotated = results[0].plot()
    cv2.imwrite(str(OUTPUT_IMAGE), annotated)

    output = {
        "model": MODEL_PATH.name,
        "image": IMAGE_PATH.name,
        "annotated_image": str(OUTPUT_IMAGE),
        "detections": detections,
    }
    RESULTS_PATH.write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(f"Model: {MODEL_PATH.name}")
    print(f"Image: {IMAGE_PATH.name}")
    print(f"Saved annotated image to: {OUTPUT_IMAGE}\n")

    if not detections:
        print("No objects detected.")
        return

    print_detections(detections)


if __name__ == "__main__":
    main()
