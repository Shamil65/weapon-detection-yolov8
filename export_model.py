"""Export a trusted YOLOv8 Detect checkpoint and its browser metadata."""
import argparse
import json
from pathlib import Path

import onnx
from ultralytics import YOLO


def export(weights, size=640):
    model = YOLO(str(weights))
    if model.task != "detect":
        raise ValueError("Нужна модель YOLOv8 Detect.")
    target = Path(model.export(format="onnx", imgsz=size, opset=17, dynamic=False,
                               simplify=False, nms=False, device="cpu"))
    # The browser uses the JSON below. Exporter notes may include a local dataset path.
    graph = onnx.load(target)
    graph.ClearField("metadata_props")
    onnx.save(graph, target)
    metadata = {"size": size, "classes": [model.names[i] for i in range(len(model.names))]}
    target.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False), encoding="utf-8")
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    print(export(args.weights))
