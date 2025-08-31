# ECO SMART RAIL TRANSIT: AI-Based Railway Safety Monitoring System

Detects people, animals and obstacles on railway tracks in images, video or a live camera feed, and prints a warning for each frame that contains a hazard. The detector is a YOLO model trained on labeled railway images.

This is a research prototype. Do not rely on it for real railway safety.

## Setup

```
pip install -r requirements.txt
```

No images or trained weights are included. Put labeled images in this layout, with an empty label file for an image that has no hazard:

```
raw/images/<name>.jpg
raw/labels/<name>.txt      YOLO format
```

The classes are listed in `classes.txt`. A Roboflow YOLO export can be converted to this layout, using the class names from your export:

```
python import_roboflow.py path/to/export --map Person=person Rock=obstacle --skip Car
```

## Usage

Check the labels and split the images:

```
python prepare_data.py
```

Train the detector:

```
python train.py
```

Training prints the path of the best weights. Measure them on the test images:

```
python evaluate.py path/to/best.pt
```

Look for hazards in a file, a folder or a camera (`0` is the first camera):

```
python detect.py path/to/best.pt video.mp4
python detect.py path/to/best.pt 0 --show
```

## How it is evaluated

- By default the images are split into about 70% training, 10% validation and 20% test.
- Near-identical photos of one scene always go to the same split, so the test set does not repeat scenes from training.
- Evaluation reports precision, recall, mAP50 and mAP50-95.

## Files

| File | Purpose |
|---|---|
| `import_roboflow.py` | Converts a Roboflow export |
| `prepare_data.py` | Checks labels and splits images |
| `train.py` | Trains the detector |
| `evaluate.py` | Measures it on the test images |
| `detect.py` | Warns about hazards |
