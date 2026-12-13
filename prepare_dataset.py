"""Merge pinned Roboflow exports into a single-class YOLO dataset."""
import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile

import yaml
from PIL import Image, UnidentifiedImageError

FIREARMS = {"gun", "pistol", "handgun", "rifle", "shotgun", "long_gun"}


def image_hash(image):
    small = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR).tobytes()
    return sum(
        (small[y * 9 + x] > small[y * 9 + x + 1]) << (8 * y + x)
        for y in range(8)
        for x in range(8)
    )


class ImageIndex:
    def __init__(self):
        self.buckets = defaultdict(set)

    def add(self, signature):
        # If at most three bits differ, at least one of the four blocks matches.
        keys = [(i, (signature >> (16 * i)) & 0xFFFF) for i in range(4)]
        candidates = set().union(*(self.buckets[key] for key in keys))
        if any((signature ^ prior).bit_count() <= 3 for prior in candidates):
            return False
        for key in keys:
            self.buckets[key].add(signature)
        return True


def yolo_rows(folder, split):
    config = yaml.safe_load((folder / "data.yaml").read_text(encoding="utf-8"))
    names = config["names"]
    source_split = "valid" if split == "val" else split
    for photo in sorted((folder / source_split / "images").glob("*.jpg")):
        path = folder / source_split / "labels" / (photo.stem + ".txt")
        if not path.is_file():
            continue
        boxes = []
        for line in path.read_text(encoding="utf-8").splitlines():
            cls, x, y, w, h = line.split()
            if names[int(cls)].lower() in FIREARMS:
                x, y, w, h = map(float, (x, y, w, h))
                boxes.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2))
        yield photo, boxes


def coco_rows(archive, split):
    payload = json.loads(archive.read("_annotations.coco.json"))
    categories = {row["id"] for row in payload["categories"] if row["name"].lower() in FIREARMS}
    boxes_by_photo = defaultdict(list)
    sizes = {row["id"]: (row["width"], row["height"]) for row in payload["images"]}
    for row in payload["annotations"]:
        if row["category_id"] not in categories:
            continue
        photo_id = row["image_id"]
        w, h = sizes[photo_id]
        x, y, rw, rh = row["bbox"]
        boxes_by_photo[photo_id].append((x / w, y / h, (x + rw) / w, (y + rh) / h))
    for row in payload["images"]:
        filename = row["file_name"]
        test = hashlib.sha256(filename.encode()).digest()[0] < 85
        if split != "train" and test != (split == "test"):
            continue
        yield filename, boxes_by_photo[row["id"]]


def normalize(boxes):
    result = []
    for x1, y1, x2, y2 in boxes:
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, 1), min(y2, 1)
        if not 0 <= x1 < x2 <= 1 or not 0 <= y1 < y2 <= 1:
            return None
        values = ((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
        result.append("0 " + " ".join(f"{value:.6f}" for value in values))
    return result


def write_split(records, get_bytes, destination, split, label, index, excluded, limit):
    records = list(records)
    random.Random(42).shuffle(records)
    images = destination / "images" / split
    labels = destination / "labels" / split
    images.mkdir(parents=True, exist_ok=True)
    labels.mkdir(parents=True, exist_ok=True)
    count = positive = 0
    for filename, boxes in records:
        if limit and count >= limit:
            break
        rows = normalize(boxes)
        if rows is None:
            continue
        data = get_bytes(filename)
        try:
            with Image.open(io.BytesIO(data)) as original:
                signature = image_hash(original)
                original.verify()
        except (UnidentifiedImageError, OSError):
            continue
        if any((signature ^ demo).bit_count() <= 8 for demo in excluded):
            continue
        if not index.add(signature):
            continue
        key = label + "-" + hashlib.sha256(data).hexdigest()[:20]
        (images / (key + ".jpg")).write_bytes(data)
        (labels / (key + ".txt")).write_text("\n".join(rows), encoding="utf-8")
        count += 1
        positive += bool(rows)
    print(f"{split} / {label}: {count} images, {positive} positive", flush=True)
    return count, positive


def merge(handguns, firearms, destination, demo_files, train_limit, evaluation_limit):
    destination.mkdir(parents=True, exist_ok=False)
    excluded = set()
    for path in demo_files:
        with Image.open(path) as image:
            excluded.add(image_hash(image))
    index = ImageIndex()
    with ExitStack() as stack:
        train = stack.enter_context(ZipFile(firearms / "train.zip"))
        valid = stack.enter_context(ZipFile(firearms / "valid.zip"))
        for split in ("test", "val", "train"):
            limit = train_limit if split == "train" else evaluation_limit
            a = write_split(yolo_rows(handguns, split), Path.read_bytes, destination,
                            split, "handguns", index, excluded, limit)
            archive = train if split == "train" else valid
            b = write_split(coco_rows(archive, split), archive.read, destination,
                            split, "weapons", index, excluded, limit)
            if not min(a[1], b[1]):
                raise RuntimeError(f"No valid positive images from one source in {split!r}")
    (destination / "data.yaml").write_text(
        "train: images/train\nval: images/val\ntest: images/test\nnames: [Gun]\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("handguns", type=Path, help="Extracted Roboflow YOLO export")
    parser.add_argument("firearms", type=Path, help="Roboflow COCO train.zip and valid.zip")
    parser.add_argument("destination", type=Path)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--train-per-source", type=int, default=0, help="0 keeps all usable images")
    parser.add_argument("--eval-per-source", type=int, default=0, help="0 keeps all usable images")
    args = parser.parse_args()
    if min(args.train_per_source, args.eval_per_source) < 0:
        parser.error("Split limits cannot be negative")
    merge(args.handguns, args.firearms, args.destination, args.exclude,
          args.train_per_source, args.eval_per_source)
