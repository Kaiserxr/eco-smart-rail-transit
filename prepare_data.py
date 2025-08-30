"""Validate YOLO labels and split labeled railway images into train/val/test.

Expected input: raw/images/* and raw/labels/<same name>.txt
An empty label file marks an image with no hazard.

Near-identical photos of one scene always go to the same split. Otherwise the
test set would contain scenes the model has already seen.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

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


def find_scenes(images, max_difference):
    """Group images whose 256-bit gradient fingerprints are close, directly or in a chain."""
    prints, names = [], []
    for path in images:
        picture = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if picture is None:
            raise SystemExit(f"Cannot read {path}")
        small = cv2.resize(picture, (17, 16), interpolation=cv2.INTER_AREA).astype(int)
        prints.append((small[:, 1:] > small[:, :-1]).ravel())
        names.append(path.name.split(".rf.")[0])  # Roboflow copies share this prefix
    prints, names = np.array(prints), np.array(names)

    scenes = np.full(len(images), -1)
    for start in range(len(images)):
        if scenes[start] >= 0:
            continue
        scenes[start], queue = start, [start]
        while queue:
            current = queue.pop()
            near = (prints != prints[current]).sum(axis=1) <= max_difference
            new = np.flatnonzero((near | (names == names[current])) & (scenes < 0))
            scenes[new] = start
            queue.extend(new.tolist())
    return np.unique(scenes, return_inverse=True)[1]


def assign_scenes(scenes, contents, fractions, seed, attempts=5000):
    """Pick the random scene assignment that best matches the target fractions.

    contents has one row per image: a 1, then whether each class is present.
    """
    totals = np.zeros((scenes.max() + 1, contents.shape[1]))
    np.add.at(totals, scenes, contents)
    overall = np.maximum(totals.sum(axis=0), 1)
    rng = np.random.default_rng(seed)
    best, best_error = None, np.inf
    for _ in range(attempts):
        choice = rng.choice(len(fractions), size=len(totals), p=fractions)
        shares = np.array([totals[choice == i].sum(axis=0) / overall for i in range(len(fractions))])
        error = np.abs(shares - np.array(fractions)[:, None])[:, overall > 1].max()
        if error < best_error:
            best, best_error = choice, error
    return best[scenes]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, default=Path("raw"))
    p.add_argument("--output", type=Path, default=Path("dataset"))
    p.add_argument("--classes", type=Path, default=Path("classes.txt"))
    p.add_argument("--test", type=float, default=0.2)
    p.add_argument("--val", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--scene-difference", type=int, default=80,
                   help="fingerprint bits (of 256) that may differ within one scene")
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

    present = np.array([[1] + [any(line.split()[:1] == [str(i)] for line in
                                   label.read_text().splitlines()) for i in range(len(names))]
                        for _, label in pairs], dtype=int)
    scenes = find_scenes([image for image, _ in pairs], args.scene_difference)
    order = ["train", "val", "test"]
    chosen = assign_scenes(scenes, present, [1 - args.val - args.test, args.val, args.test], args.seed)
    splits = {split: [pair for pair, c in zip(pairs, chosen) if c == i]
              for i, split in enumerate(order)}
    if not all(splits.values()):
        raise SystemExit(f"Only {scenes.max() + 1} separate scenes found; too few to split")
    for split, items in splits.items():
        for kind in ("images", "labels"):
            (args.output / kind / split).mkdir(parents=True)
        for image, label in items:
            shutil.copy2(image, args.output / "images" / split / image.name)
            shutil.copy2(label, args.output / "labels" / split / label.name)
        mask = chosen == order.index(split)
        counts = dict(zip(names, present[mask, 1:].sum(axis=0).tolist()))
        print(f"{split}: {len(items)} images from {len(set(scenes[mask]))} scenes, images per class {counts}")

    # JSON strings are valid YAML, so paths and names are quoted safely.
    lines = [f"path: {json.dumps(args.output.resolve().as_posix())}",
             "train: images/train", "val: images/val", "test: images/test", "names:"]
    lines += [f"  {i}: {json.dumps(name)}" for i, name in enumerate(names)]
    (args.output / "data.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
