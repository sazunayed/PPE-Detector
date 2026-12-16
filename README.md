# PPE Detector

Real-time PPE compliance detection with YOLOv8 and OpenCV.

## Install

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Model

By default, `config.yaml` points to `models/best.pt`.

If that file is missing, train on the included PPE dataset first.

For PPE detection, train on the included dataset:

```bash
python scripts/train.py
```

Then copy the best weights into `models/` and update `config.yaml`:

```yaml
model:
  weights_path: "models/best.pt"
```

If you need to find an existing checkpoint:

```bash
python scripts/find_weights.py
```

## Run

Webcam:

```bash
python app.py --source 0
```

Video file:

```bash
python app.py --source data/sample_videos/site_footage.mp4
```

Live dashboard:

```bash
python web/server.py
```

Open http://localhost:5000 in your browser.

## Main Files

- `app.py` - command-line entry point
- `src/detector.py` - YOLO inference wrapper
- `src/annotator.py` - draws boxes and labels
- `src/violation_logger.py` - writes violations to CSV
- `web/server.py` - optional FastAPI dashboard
- `config.yaml` - model, video, and logging settings
