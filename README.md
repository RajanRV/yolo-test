# YOLO Assessment — PyTorch to ONNX

This project runs YOLO11n object detection with a PyTorch model, exports it to ONNX, runs ONNX inference, and compares the results.

## Project Structure

```
yolo-assessment/
│
├── README.md
├── requirements.txt
├── predict_pytorch.py
├── export_onnx.py
├── predict_onnx.py
├── compare_results.py      (optional)
├── outputs/
│   ├── pytorch_result.jpg
│   ├── onnx_result.jpg
│   ├── comparison.jpg
│   ├── side_by_side.jpg
│   ├── overlay_comparison.jpg
│   ├── iou_chart.png
│   └── summary_chart.png
├── models/
│   ├── yolo11n.pt
│   └── yolo11n.onnx
└── image.png
```

## Environment Setup

```bash
python -m venv venv
source venv/bin/activate   # Linux / macOS
# venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

## Run PyTorch Inference

```bash
python predict_pytorch.py
```

## Export ONNX

```bash
python export_onnx.py
```

## Run ONNX Inference

```bash
python predict_onnx.py
```

## Compare Results (Optional)

```bash
python compare_results.py
```

## Output Evidence

### PyTorch

`outputs/pytorch_result.jpg` — Annotated image with detections.

![PyTorch Result](outputs/pytorch_result.jpg)

### ONNX

`outputs/onnx_result.jpg` — Annotated image with detections.

![ONNX Result](outputs/onnx_result.jpg)

### Comparison

`outputs/comparison.jpg` — Side-by-side PyTorch vs ONNX predictions.

![Comparison](outputs/comparison.jpg)

`outputs/side_by_side.jpg` — Annotated PyTorch and ONNX results placed next to each other.

![Side by Side](outputs/side_by_side.jpg)

`outputs/overlay_comparison.jpg` — Both model bounding boxes overlaid on the original image (solid = PyTorch, dashed = ONNX).

![Overlay Comparison](outputs/overlay_comparison.jpg)

`outputs/iou_chart.png` — Bar chart of IoU scores and confidence differences per detection.

![IoU Chart](outputs/iou_chart.png)

`outputs/summary_chart.png` — Summary of detection counts, matched pairs, mean IoU, and min IoU.

![Summary Chart](outputs/summary_chart.png)

### Console Logs

**PyTorch inference example:**

```
Model: yolo11n.pt
Image: image.png
Saved annotated image to: outputs/pytorch_result.jpg

Giraffe: 0.95
Bounding Box: [434, 90, 757, 433]

Giraffe: 0.95
Bounding Box: [95, 88, 272, 444]

Car: 0.89
Bounding Box: [275, 285, 474, 441]

Car: 0.85
Bounding Box: [458, 309, 539, 432]

Person: 0.31
Bounding Box: [315, 305, 346, 331]
```

**ONNX inference example:**

```
Model: yolo11n.onnx
Image: image.png
Saved annotated image to: outputs/onnx_result.jpg

Giraffe: 0.95
Bounding Box: [434, 90, 757, 433]

Giraffe: 0.95
Bounding Box: [94, 88, 272, 444]

Car: 0.90
Bounding Box: [275, 285, 474, 440]

Car: 0.85
Bounding Box: [458, 309, 539, 432]

Person: 0.31
Bounding Box: [315, 305, 346, 331]
```

**Comparison (IoU) example:**

```
Comparison image saved to: outputs/comparison.jpg
Side-by-side saved to:     outputs/side_by_side.jpg
Overlay saved to:          outputs/overlay_comparison.jpg
IoU chart saved to:        outputs/iou_chart.png
Summary chart saved to:    outputs/summary_chart.png
Matched pairs: 5
Mean IoU: 0.9960

  [1] giraffe: IoU=0.9985 (PT=0.9491, ONNX=0.9515)
  [2] giraffe: IoU=0.9969 (PT=0.9451, ONNX=0.9483)
  [3] car: IoU=0.9949 (PT=0.8884, ONNX=0.9019)
  [4] car: IoU=0.9967 (PT=0.8480, ONNX=0.8473)
  [5] person: IoU=0.9929 (PT=0.3070, ONNX=0.3133)
```
