"""Convert a Roboflow YOLO export into the raw/ layout used by prepare_data.py.

Example: --map Person=person Animal=animal Trash=obstacle Rock=obstacle --skip Car
Boxes of other classes are dropped. Images containing a --skip class are left out.
"""
import argparse
import shutil
from pathlib import Path

from ultralytics.utils import YAML


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", type=Path)
    p.add_argument("--output", type=Path, default=Path("raw"))
    p.add_argument("--classes", type=Path, default=Path("classes.txt"))
    p.add_argument("--map", nargs="+", required=True, metavar="FROM=TO")
    p.add_argument("--skip", nargs="*", default=[])
    args = p.parse_args()
    if args.output.exists():
        raise SystemExit(f"{args.output} already exists; remove it to import again")

    source = YAML.load(args.export / "data.yaml")["names"]
    source = list(source.values()) if isinstance(source, dict) else source
    target = [n.strip() for n in args.classes.read_text().splitlines() if n.strip()]
    mapping = dict(pair.split("=", 1) for pair in args.map)
    unknown = (set(mapping) | set(args.skip)) - set(source) | set(mapping.values()) - set(target)
    if unknown:
        raise SystemExit(f"Unknown classes: {sorted(unknown)}")

    for kind in ("images", "labels"):
        (args.output / kind).mkdir(parents=True)
    kept = skipped = 0
    for image in sorted(args.export.glob("*/images/*")):
        label = image.parent.parent / "labels" / f"{image.stem}.txt"
        rows = [line.split() for line in label.read_text().splitlines() if line.strip()]
        if any(source[int(row[0])] in args.skip for row in rows):
            skipped += 1
            continue
        lines = [" ".join([str(target.index(mapping[source[int(row[0])]])), *row[1:]])
                 for row in rows if source[int(row[0])] in mapping]
        destination = args.output / "images" / image.name
        if destination.exists():
            raise SystemExit(f"Two images share the name {image.name}")
        shutil.copy2(image, destination)
        (args.output / "labels" / label.name).write_text("".join(f"{l}\n" for l in lines))
        kept += 1
    print(f"Imported {kept} images, skipped {skipped}")


if __name__ == "__main__":
    main()
