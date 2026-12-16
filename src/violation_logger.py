import csv
import os
import time

from src.utils import ensure_dir, box_center


# detected PPE violations CSV file e record kora hocche ei khane

class ViolationLogger:
    def __init__(self, output_csv: str, cooldown_seconds: float = 5.0):
        self.output_csv = output_csv
        self.cooldown_seconds = cooldown_seconds
        self._last_logged = {}

        ensure_dir(os.path.dirname(output_csv) or ".")
        if not os.path.exists(output_csv):
            with open(output_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestamp", "violation_label", "box_x1", "box_y1", "box_x2", "box_y2"])

    def _bucket_key(self, box, grid_size=50):
        cx, cy = box_center(box)
        return (int(cx // grid_size), int(cy // grid_size))

    def log(self, verdicts):
        now = time.time()
        for v in verdicts:
            if v["compliant"]:
                continue

            key = self._bucket_key(v["box"])
            last = self._last_logged.get(key, 0)
            if now - last < self.cooldown_seconds:
                continue

            self._last_logged[key] = now
            x1, y1, x2, y2 = v["box"]
            with open(self.output_csv, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    v["label"],
                    x1, y1, x2, y2,
                ])
