import os

from ultralytics import YOLO

KNOWN_PRETRAINED = {
    "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
}

# YOLO model load kore detection kora hocche


class Detector:
    def __init__(self, weights_path: str, conf: float = 0.45, iou: float = 0.45):
        weights_name = os.path.basename(weights_path)
        if weights_name not in KNOWN_PRETRAINED and not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"\nCould not find weights file: {weights_path}\n"
                f"(resolved to: {os.path.abspath(weights_path)})\n\n"
                "This usually means either:\n"
                "  1. You haven't trained a custom model yet, or\n"
                "  2. Training finished but the weights weren't copied into models/, or\n"
                "  3. config.yaml still points at the wrong filename.\n\n"
                "To find any trained weights that DO exist on your system, run:\n"
                "  python scripts/find_weights.py\n\n"
                "To train from scratch:\n"
                "  python scripts/train.py\n"
            )

        self.model = YOLO(weights_path)
        self.conf = conf
        self.iou = iou
        self.class_names = self.model.names

    def predict(self, frame):
        results = self.model.predict(
            frame, conf=self.conf, iou=self.iou, verbose=False
        )[0]

        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            cls_id = int(box.cls[0])
            confidence = float(box.conf[0])
            label = self.class_names.get(cls_id, str(cls_id))
            detections.append(
                {
                    "box": (int(x1), int(y1), int(x2), int(y2)),
                    "label": label,
                    "confidence": confidence,
                }
            )
        return detections
