"""Export the PyTorch YOLO model to ONNX format."""

from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "yolo11n.pt"
ONNX_PATH = ROOT / "models" / "yolo11n.onnx"


def main() -> None:
    ONNX_PATH.parent.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(MODEL_PATH))
    export_path = Path(model.export(format="onnx", imgsz=640))

    if export_path.resolve() != ONNX_PATH.resolve():
        export_path.replace(ONNX_PATH)

    print(f"\nONNX model exported to: {ONNX_PATH}")


if __name__ == "__main__":
    main()
