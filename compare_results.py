"""Compare PyTorch and ONNX predictions with IoU analysis and visualizations."""

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
IMAGE_PATH = ROOT / "image.png"
PYTORCH_RESULTS = OUTPUT_DIR / "pytorch_results.json"
ONNX_RESULTS = OUTPUT_DIR / "onnx_results.json"
PYTORCH_IMAGE = OUTPUT_DIR / "pytorch_result.jpg"
ONNX_IMAGE = OUTPUT_DIR / "onnx_result.jpg"
COMPARISON_IMAGE = OUTPUT_DIR / "comparison.jpg"
SIDE_BY_SIDE_IMAGE = OUTPUT_DIR / "side_by_side.jpg"
OVERLAY_IMAGE = OUTPUT_DIR / "overlay_comparison.jpg"
IOU_CHART = OUTPUT_DIR / "iou_chart.png"
SUMMARY_CHART = OUTPUT_DIR / "summary_chart.png"
COMPARISON_JSON = OUTPUT_DIR / "iou_comparison.json"

PT_COLOR = (255, 128, 0)
ONNX_COLOR = (0, 200, 0)
MATCH_COLOR = (0, 255, 255)


def bbox_to_xyxy(bbox: dict) -> list[float]:
    return [bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]]


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def match_detections(
    pytorch_dets: list[dict], onnx_dets: list[dict]
) -> tuple[list[dict], set[int], set[int]]:
    matches = []
    used_onnx: set[int] = set()
    matched_pt_indices: set[int] = set()

    for pt_idx, pt_det in enumerate(pytorch_dets):
        pt_box = bbox_to_xyxy(pt_det["bbox"])
        best_iou = 0.0
        best_onnx_idx = None

        for onnx_idx, onnx_det in enumerate(onnx_dets):
            if onnx_idx in used_onnx:
                continue
            if pt_det["class_id"] != onnx_det["class_id"]:
                continue

            iou = compute_iou(pt_box, bbox_to_xyxy(onnx_det["bbox"]))
            if iou > best_iou:
                best_iou = iou
                best_onnx_idx = onnx_idx

        if best_onnx_idx is not None:
            used_onnx.add(best_onnx_idx)
            matched_pt_indices.add(pt_idx)
            onnx_det = onnx_dets[best_onnx_idx]
            matches.append(
                {
                    "class": pt_det["class"],
                    "class_id": pt_det["class_id"],
                    "iou": round(best_iou, 4),
                    "pytorch": {
                        "confidence": pt_det["confidence"],
                        "bbox": pt_det["bbox"],
                    },
                    "onnx": {
                        "confidence": onnx_det["confidence"],
                        "bbox": onnx_det["bbox"],
                    },
                    "confidence_delta": round(
                        abs(pt_det["confidence"] - onnx_det["confidence"]), 4
                    ),
                }
            )

    return matches, matched_pt_indices, used_onnx


def draw_box(
    image: np.ndarray,
    bbox: dict,
    color: tuple[int, int, int],
    label: str,
    thickness: int = 2,
    dashed: bool = False,
) -> None:
    x1, y1, x2, y2 = int(bbox["x1"]), int(bbox["y1"]), int(bbox["x2"]), int(bbox["y2"])

    if dashed:
        for x in range(x1, x2, 12):
            cv2.line(image, (x, y1), (min(x + 6, x2), y1), color, thickness)
            cv2.line(image, (x, y2), (min(x + 6, x2), y2), color, thickness)
        for y in range(y1, y2, 12):
            cv2.line(image, (x1, y), (x1, min(y + 6, y2)), color, thickness)
            cv2.line(image, (x2, y), (x2, min(y + 6, y2)), color, thickness)
    else:
        cv2.rectangle(image, (x1, y1), (x2, y2), color, thickness)

    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(image, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        image, label, (x1 + 2, y1 - 4),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
    )


def create_side_by_side(pt_image: np.ndarray, onnx_image: np.ndarray) -> np.ndarray:
    pt_img = pt_image.copy()
    onnx_img = onnx_image.copy()

    cv2.putText(
        pt_img, "PyTorch", (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA,
    )
    cv2.putText(
        onnx_img, "ONNX", (10, 35),
        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA,
    )

    separator = np.ones((pt_img.shape[0], 4, 3), dtype=np.uint8) * 255
    return np.hstack([pt_img, separator, onnx_img])


def create_overlay(
    image: np.ndarray,
    pytorch_dets: list[dict],
    onnx_dets: list[dict],
    matches: list[dict],
    matched_pt_indices: set[int],
    matched_onnx_indices: set[int],
) -> np.ndarray:
    overlay = image.copy()

    for i, det in enumerate(pytorch_dets):
        if i not in matched_pt_indices:
            draw_box(overlay, det["bbox"], PT_COLOR, f"PT: {det['class']}")

    for i, det in enumerate(onnx_dets):
        if i not in matched_onnx_indices:
            draw_box(overlay, det["bbox"], ONNX_COLOR, f"ONNX: {det['class']}", dashed=True)

    for i, match in enumerate(matches, start=1):
        pt_bbox = match["pytorch"]["bbox"]
        onnx_bbox = match["onnx"]["bbox"]
        label = f"#{i} {match['class']} IoU={match['iou']:.3f}"
        draw_box(overlay, pt_bbox, PT_COLOR, f"PT {label}")
        draw_box(overlay, onnx_bbox, ONNX_COLOR, f"ONNX {label}", dashed=True)

        pt_cx = int((pt_bbox["x1"] + pt_bbox["x2"]) / 2)
        pt_cy = int((pt_bbox["y1"] + pt_bbox["y2"]) / 2)
        onnx_cx = int((onnx_bbox["x1"] + onnx_bbox["x2"]) / 2)
        onnx_cy = int((onnx_bbox["y1"] + onnx_bbox["y2"]) / 2)
        cv2.line(overlay, (pt_cx, pt_cy), (onnx_cx, onnx_cy), MATCH_COLOR, 1, cv2.LINE_AA)

    cv2.putText(overlay, "Solid = PyTorch", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, PT_COLOR, 2, cv2.LINE_AA)
    cv2.putText(overlay, "Dashed = ONNX", (10, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, ONNX_COLOR, 2, cv2.LINE_AA)
    cv2.putText(overlay, "Lines = matched pairs", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, MATCH_COLOR, 2, cv2.LINE_AA)

    return overlay


def create_iou_chart(matches: list[dict], mean_iou: float) -> None:
    labels = [f"#{i} {m['class']}" for i, m in enumerate(matches, start=1)]
    ious = [m["iou"] for m in matches]
    conf_deltas = [m["confidence_delta"] for m in matches]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("PyTorch vs ONNX Detection Comparison", fontsize=14, fontweight="bold")

    colors = ["#2ecc71" if iou >= 0.95 else "#f39c12" if iou >= 0.85 else "#e74c3c" for iou in ious]
    bars = ax1.bar(labels, ious, color=colors, edgecolor="black", linewidth=0.5)
    ax1.axhline(y=mean_iou, color="#3498db", linestyle="--", linewidth=2, label=f"Mean IoU = {mean_iou:.4f}")
    ax1.axhline(y=0.95, color="#95a5a6", linestyle=":", linewidth=1, label="0.95 threshold")
    ax1.set_ylim(0, 1.05)
    ax1.set_ylabel("IoU")
    ax1.set_title("Bounding Box IoU per Detection")
    ax1.legend(loc="lower right")
    ax1.tick_params(axis="x", rotation=15)

    for bar, iou in zip(bars, ious):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{iou:.4f}", ha="center", va="bottom", fontsize=9)

    ax2.bar(labels, conf_deltas, color="#9b59b6", edgecolor="black", linewidth=0.5)
    ax2.set_ylabel("|confidence delta|")
    ax2.set_title("Confidence Difference (PyTorch vs ONNX)")
    ax2.tick_params(axis="x", rotation=15)

    for i, delta in enumerate(conf_deltas):
        ax2.text(i, delta + 0.002, f"{delta:.4f}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(IOU_CHART, dpi=150, bbox_inches="tight")
    plt.close()


def create_summary_chart(
    pytorch_count: int,
    onnx_count: int,
    match_count: int,
    mean_iou: float,
    min_iou: float,
) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))

    metrics = ["PyTorch\ndetections", "ONNX\ndetections", "Matched\npairs", "Mean IoU", "Min IoU"]
    values = [pytorch_count, onnx_count, match_count, mean_iou, min_iou]
    colors = ["#3498db", "#2ecc71", "#9b59b6", "#e67e22", "#1abc9c"]

    bars = ax.bar(metrics, values[:3] + [0, 0], color=colors[:3], edgecolor="black")
    ax2_data = ax.twinx()
    iou_bars = ax2_data.bar(
        [metrics[3], metrics[4]], [mean_iou, min_iou],
        color=colors[3:], edgecolor="black", width=0.5,
    )
    ax2_data.set_ylim(0, 1.05)
    ax2_data.set_ylabel("IoU score")

    ax.set_ylabel("Count")
    ax.set_title("Model Comparison Summary")
    ax.set_ylim(0, max(pytorch_count, onnx_count) + 1)

    for bar, val in zip(bars, values[:3]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                str(int(val)), ha="center", va="bottom", fontweight="bold")

    for bar, val in zip(iou_bars, values[3:]):
        ax2_data.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                      f"{val:.4f}", ha="center", va="bottom", fontweight="bold")

    plt.tight_layout()
    plt.savefig(SUMMARY_CHART, dpi=150, bbox_inches="tight")
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    pt_data = json.loads(PYTORCH_RESULTS.read_text(encoding="utf-8"))
    onnx_data = json.loads(ONNX_RESULTS.read_text(encoding="utf-8"))
    pt_dets = pt_data["detections"]
    onnx_dets = onnx_data["detections"]

    matches, matched_pt_idx, matched_onnx_idx = match_detections(pt_dets, onnx_dets)

    ious = [m["iou"] for m in matches]
    mean_iou = round(sum(ious) / len(ious), 4) if ious else 0.0
    min_iou = round(min(ious), 4) if ious else 0.0

    pt_image = cv2.imread(str(PYTORCH_IMAGE))
    onnx_image = cv2.imread(str(ONNX_IMAGE))
    original = cv2.imread(str(IMAGE_PATH))

    comparison = create_side_by_side(pt_image, onnx_image)
    side_by_side = create_side_by_side(pt_image, onnx_image)
    overlay = create_overlay(
        original, pt_dets, onnx_dets, matches, matched_pt_idx, matched_onnx_idx
    )

    cv2.imwrite(str(COMPARISON_IMAGE), comparison)
    cv2.imwrite(str(SIDE_BY_SIDE_IMAGE), side_by_side)
    cv2.imwrite(str(OVERLAY_IMAGE), overlay)
    create_iou_chart(matches, mean_iou)
    create_summary_chart(len(pt_dets), len(onnx_dets), len(matches), mean_iou, min_iou)

    comparison_data = {
        "image": IMAGE_PATH.name,
        "pytorch_model": pt_data["model"],
        "onnx_model": onnx_data["model"],
        "pytorch_detection_count": len(pt_dets),
        "onnx_detection_count": len(onnx_dets),
        "matched_pairs": len(matches),
        "mean_iou": mean_iou,
        "min_iou": min_iou,
        "matches": matches,
        "outputs": {
            "comparison": str(COMPARISON_IMAGE),
            "side_by_side": str(SIDE_BY_SIDE_IMAGE),
            "overlay_comparison": str(OVERLAY_IMAGE),
            "iou_chart": str(IOU_CHART),
            "summary_chart": str(SUMMARY_CHART),
        },
    }
    COMPARISON_JSON.write_text(json.dumps(comparison_data, indent=2), encoding="utf-8")

    print(f"Comparison image saved to: {COMPARISON_IMAGE}")
    print(f"Side-by-side saved to:     {SIDE_BY_SIDE_IMAGE}")
    print(f"Overlay saved to:          {OVERLAY_IMAGE}")
    print(f"IoU chart saved to:        {IOU_CHART}")
    print(f"Summary chart saved to:    {SUMMARY_CHART}")
    print(f"Matched pairs: {len(matches)}")
    print(f"Mean IoU: {mean_iou:.4f}\n")

    for i, match in enumerate(matches, start=1):
        print(
            f"  [{i}] {match['class']}: IoU={match['iou']:.4f} "
            f"(PT={match['pytorch']['confidence']:.4f}, "
            f"ONNX={match['onnx']['confidence']:.4f})"
        )


if __name__ == "__main__":
    main()
