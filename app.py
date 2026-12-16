import argparse
import os

import cv2

from src.detector import Detector
from src.video_stream import VideoStream
from src.annotator import annotate_frame
from src.violation_logger import ViolationLogger
from src.utils import load_config

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# PPE detector app er main entry point ei khane


def parse_args():
    # app er command-line options parse kora hocche ekhane
    parser = argparse.ArgumentParser(description="Real-time PPE compliance detector")
    parser.add_argument(
        "--source",
        default=None,
        help=(
            "Webcam index or path to video file. If omitted, uses video.source "
            "from config.yaml (defaults to the bundled sample video)."
        ),
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--no-display", action="store_true", help="Run headless (no GUI window)")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    detector = Detector(
        weights_path=cfg["model"]["weights_path"],
        conf=cfg["model"]["confidence_threshold"],
        iou=cfg["model"]["iou_threshold"],
    )

    source = args.source if args.source is not None else cfg["video"].get("source", 0)
    stream = VideoStream(
        source,
        width=cfg["video"]["frame_width"],
        height=cfg["video"]["frame_height"],
        base_dir=PROJECT_ROOT,
        loop=cfg["video"].get("loop", False),
    )

    logger = ViolationLogger(
        output_csv=cfg["logging"]["output_csv"],
        cooldown_seconds=cfg["logging"]["cooldown_seconds"],
    )

    violation_classes = cfg["violation_classes"]
    skip_frames = cfg["video"].get("skip_frames", 0)

    frame_idx = 0
    try:
        for frame in stream.frames():
            frame_idx += 1
            if skip_frames and frame_idx % (skip_frames + 1) != 0:
                continue

            detections = detector.predict(frame)
            annotated, violation_count, verdicts = annotate_frame(frame, detections, violation_classes)
            logger.log(verdicts)

            if not args.no_display:
                cv2.imshow("PPE Detector", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        stream.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
