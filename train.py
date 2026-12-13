"""Train YOLOv8n on a local YOLO detection dataset and export the best epoch."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from ultralytics import YOLO

from export_model import export


def local_config(source, destination):
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    root = (source.parent / cfg.get("path", ".")).resolve()
    cfg["path"] = str(root)
    cfg.pop("download", None)
    for split in ("train", "val", "test"):
        if not cfg.get(split):
            continue
        value = cfg[split]
        entries = value if isinstance(value, list) else [value]
        paths = []
        for entry in entries:
            path = root / entry
            # Some Roboflow exports use ../train/images inside the dataset root.
            if not path.exists() and entry.startswith("../"):
                path = root / entry[3:]
            if not path.exists():
                raise FileNotFoundError(f"{split}: {path}")
            paths.append(str(path.resolve()))
        cfg[split] = paths if isinstance(value, list) else paths[0]
    destination.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Локальный data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None, help="cpu или номер GPU")
    parser.add_argument("--initial", default="yolov8n.pt")
    parser.add_argument("--freeze", type=int, default=0, help="Число начальных замороженных слоёв")
    parser.add_argument("--export-imgsz", type=int, default=None)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    args = parser.parse_args()
    export_size = args.export_imgsz or args.imgsz
    if any(size < 32 or size % 32 for size in (args.imgsz, export_size)):
        parser.error("Размеры изображения должны быть положительными и кратными 32")
    model = YOLO(args.initial)
    with TemporaryDirectory() as directory:
        config = Path(directory) / "data.yaml"
        local_config(args.data.resolve(), config)
        model.train(data=str(config), epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                    device=args.device, workers=0, seed=0, freeze=args.freeze,
                    project=str(args.project.resolve()),
                    name="coursework", exist_ok=False)
    onnx = export(model.trainer.best, export_size)
    print(f'Запуск сайта: python serve.py --model "{onnx}"')


if __name__ == "__main__":
    main()
