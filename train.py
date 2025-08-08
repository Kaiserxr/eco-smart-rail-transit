"""Train a YOLO railway hazard detector, locally or on a cloud GPU."""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="dataset/data.yaml")
    p.add_argument("--base", default="yolov8s.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None, help="0 for the first GPU, or cpu")
    args = p.parse_args()

    model = YOLO(args.base)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                device=args.device, patience=20, seed=42, name="rail_safety")
    print("Best weights:", model.trainer.best)


if __name__ == "__main__":
    main()
