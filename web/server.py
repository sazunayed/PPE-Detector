import sys
import os
import time

import cv2
import uvicorn
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.requests import Request

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.detector import Detector
from src.video_stream import VideoStream
from src.annotator import annotate_frame
from src.violation_logger import ViolationLogger
from src.utils import load_config

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# web server er live monitoring flow

app = FastAPI(title="PPE Detector Dashboard")
app.mount("/static", StaticFiles(directory=os.path.join(BASE_DIR, "static")), name="static")
templates = Jinja2Templates(directory=os.path.join(BASE_DIR, "templates"))

cfg = load_config(os.path.join(BASE_DIR, "..", "config.yaml"))
detector = Detector(
    weights_path=cfg["model"]["weights_path"],
    conf=cfg["model"]["confidence_threshold"],
    iou=cfg["model"]["iou_threshold"],
)
PROJECT_ROOT = os.path.dirname(BASE_DIR)

# Priority for choosing the video source (highest wins):
#   1. PPE_VIDEO_SOURCE env var  -> quick one-off override, no file editing
#      e.g.  PPE_VIDEO_SOURCE=0 python web/server.py     (force live camera 0)
#            PPE_VIDEO_SOURCE=data/sample_videos/ppE.mp4 python web/server.py
#   2. video.source in config.yaml -> the persistent default
#   3. 0 -> fallback if neither is set
env_source = os.environ.get("PPE_VIDEO_SOURCE")
source = env_source if env_source is not None else cfg["video"].get("source", 0)

stream = VideoStream(
    source,
    width=cfg["video"]["frame_width"],
    height=cfg["video"]["frame_height"],
    base_dir=PROJECT_ROOT,
    loop=cfg["video"].get("loop", False),
)

# Make it obvious in the console which one is actually running.
_is_camera = isinstance(stream.source, int)
_source_label = f"live camera (index {stream.source})" if _is_camera else f"video file ({stream.source})"
print(f"[PPE Detector] Video source: {_source_label}" + (" [looping]" if (not _is_camera and stream.loop) else ""))

logger = ViolationLogger(
    output_csv=cfg["logging"]["output_csv"],
    cooldown_seconds=cfg["logging"]["cooldown_seconds"],
)
violation_classes = cfg["violation_classes"]

_stats = {
    "people": 0,
    "violations": 0,
    "updated": time.time(),
    "source_type": "camera" if _is_camera else "video_file",
    "source": stream.source,
}


def gen_frames():
    for frame in stream.frames():
        detections = detector.predict(frame)
        annotated, violation_count, verdicts = annotate_frame(frame, detections, violation_classes)
        logger.log(verdicts)

        _stats["people"] = len(verdicts)
        _stats["violations"] = violation_count
        _stats["updated"] = time.time()

        ok, buffer = cv2.imencode(".jpg", annotated)
        if not ok:
            continue
        frame_bytes = buffer.tobytes()
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n"
        )


@app.get("/")
def index(request: Request):
    return templates.TemplateResponse(request, "index.html", {})


@app.get("/video_feed")
def video_feed():
    return StreamingResponse(gen_frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/stats")
def stats():
    return JSONResponse(_stats)


if __name__ == "__main__":
    uvicorn.run(
        "web.server:app",
        host=cfg["dashboard"]["host"],
        port=cfg["dashboard"]["port"],
        reload=False,
    )
