"""Validate YOLO labels and split labeled railway images into train/val/test.

Expected input: raw/images/* and raw/labels/<same name>.txt
An empty label file marks an image with no hazard.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

IMAGE_TYPES = {".jpg", ".jpeg", ".png"}


def check_label(path, class_count):
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, *box = line.split()
            box = [float(v) for v in box]
            valid = (0 <= int(class_id) < class_count and len(box) == 4
                     and all(0 <= v <= 1 for v in box) and box[2] > 0 and box[3] > 0)
        except ValueError:
            valid = False
        if not valid:
            raise SystemExit(f"Invalid label at {path}:{number}: {line}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--output", type=Path, default=Path("dataset"))
    p.add_argument("--classes", type=Path, default=Path("classes.txt"))
    p.add_argument("--test", type=float, default=0.2)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; remove it to split again")

    names = [n.strip() for n in args.classes.read_text().splitlines() if n.strip()]
    pairs = []
    for image in sorted((args.raw / "images").glob("*")):
        if image.suffix.lower() not in IMAGE_TYPES:
            continue
        label = args.raw / "labels" / f"{image.stem}.txt"
        if not label.exists():
            raise SystemExit(f"Missing label file for {image.name}")
        check_label(label, len(names))
        pairs.append((image, label))
    if len(pairs) < 10:
        raise SystemExit(f"Need at least 10 labeled images, found {len(pairs)}")

    random.Random(args.seed).shuffle(pairs)
    test_count = max(1, round(len(pairs) * args.test))
    val_count = max(1, round(len(pairs) * args.val))
    splits = {
        "test": pairs[:test_count],
        "val": pairs[test_count:test_count + val_count],
        "train": pairs[test_count + val_count:],
    }
    if not splits["train"]:
        raise SystemExit("No training images left; reduce --test or --val")
    for split, items in splits.items():
        for kind in ("images", "labels"):
            (args.output / kind / split).mkdir(parents=True)
        for image, label in items:
            shutil.copy2(image, args.output / "images" / split / image.name)
            shutil.copy2(label, args.output / "labels" / split / label.name)
        print(f"{split}: {len(items)} images")

    # JSON strings are valid YAML, so paths and names are quoted safely.
    lines = [f"path: {json.dumps(args.output.resolve().as_posix())}",
             "train: images/train", "val: images/val", "test: images/test", "names:"]
    lines += [f"  {i}: {json.dumps(name)}" for i, name in enumerate(names)]
    (args.output / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
