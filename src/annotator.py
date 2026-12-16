import cv2

from src.utils import COLOR_COMPLIANT, COLOR_VIOLATION, COLOR_NEUTRAL

# frame e detections draw kora hocche


def draw_detection(frame, box, label, confidence, color):
    x1, y1, x2, y2 = box
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{label} {confidence:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(
        frame, text, (x1 + 2, y1 - 5),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA
    )


def draw_hud(frame, total_detections, violation_count):
    lines = [f"Detections: {total_detections}", f"Violations: {violation_count}"]
    y = 25
    for line in lines:
        cv2.putText(
            frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
            (255, 255, 255), 2, cv2.LINE_AA
        )
        y += 28


def evaluate_compliance(detections, violation_classes):
    verdicts = []
    for det in detections:
        verdicts.append(
            {
                "box": det["box"],
                "label": det["label"],
                "confidence": det["confidence"],
                "compliant": det["label"] not in violation_classes,
            }
        )
    return verdicts


def annotate_frame(frame, detections, violation_classes):
    verdicts = evaluate_compliance(detections, violation_classes)

    violation_count = 0
    for v in verdicts:
        if v["label"] in violation_classes:
            color = COLOR_VIOLATION
            violation_count += 1
        else:
            color = COLOR_COMPLIANT
        draw_detection(frame, v["box"], v["label"], v["confidence"], color)

    draw_hud(frame, len(verdicts), violation_count)
    return frame, violation_count, verdicts
