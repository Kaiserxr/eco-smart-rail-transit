"""Detect railway hazards in an image, video or camera feed."""
import argparse

import cv2
from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights")
    p.add_argument("source", help="file, folder, or camera number")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--show", action="store_true")
    args = p.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    model = YOLO(args.weights)
    for index, result in enumerate(model.predict(source, conf=args.conf, stream=True,
                                                 save=True, verbose=False)):
        hazards = [f"{model.names[int(b.cls)]} ({float(b.conf):.2f})" for b in result.boxes]
        if hazards:
            print(f"WARNING frame {index}: {', '.join(hazards)}")
        if args.show:
            cv2.imshow("Rail safety (q to quit)", result.plot())
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    if args.show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
