"""Measure precision, recall and mAP on the held-out test images."""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights")
    p.add_argument("--data", default="dataset/data.yaml")
    args = p.parse_args()

    metrics = YOLO(args.weights).val(data=args.data, split="test")
    print(f"Precision: {metrics.box.mp:.3f}")
    print(f"Recall:    {metrics.box.mr:.3f}")
    print(f"mAP50:     {metrics.box.map50:.3f}")
    print(f"mAP50-95:  {metrics.box.map:.3f}")


if __name__ == "__main__":
    main()
