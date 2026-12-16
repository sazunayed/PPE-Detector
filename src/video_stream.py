import os

import cv2

# camera ba file source handle kora hocche


class VideoStream:
    """Thin wrapper around cv2.VideoCapture.

    `source` may be:
      - an int (or numeric string) webcam index, e.g. 0
      - a path to a video file
      - an RTSP/HTTP(S) stream URL

    If `source` is a file path that doesn't exist relative to the current
    working directory, it is also tried relative to `base_dir` (typically
    the project root), so the app works whether it's launched from the repo
    root or from a subdirectory like web/.
    """

    def __init__(self, source, width=1280, height=720, base_dir=None, loop=False):
        self.loop = loop
        self._is_file = False
        resolved_source = source

        if isinstance(source, str) and source.strip().lstrip("-").isdigit():
            resolved_source = int(source)
        elif isinstance(source, str) and not source.lower().startswith(
            ("rtsp://", "http://", "https://")
        ):
            # Treat as a file path.
            candidate = source
            if not os.path.exists(candidate) and base_dir:
                candidate = os.path.join(base_dir, source)
            resolved_source = candidate
            self._is_file = os.path.exists(candidate)
            if not self._is_file:
                raise RuntimeError(
                    f"Could not find video file: {source}\n"
                    f"(also checked: {candidate})\n"
                    "Check that the path in config.yaml under video.source is correct, "
                    "or use an integer camera index instead."
                )

        self.source = resolved_source
        self.cap = cv2.VideoCapture(resolved_source)
        if not self.cap.isOpened():
            if isinstance(resolved_source, int):
                raise RuntimeError(
                    f"Could not open video source: {resolved_source}. "
                    "If this is a camera index, check that a webcam is connected "
                    "(on Linux: `ls /dev/video*` and `v4l2-ctl --list-devices`, make "
                    "sure your user is in the `video` group, and try a different index "
                    "if 0 doesn't exist). To test without a webcam, set `video.source` "
                    "in config.yaml to a path to a video file instead (the project "
                    "ships with data/sample_videos/ppE.mp4 for exactly this)."
                )
            raise RuntimeError(f"Could not open video source: {resolved_source}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    def frames(self):
        while True:
            ok, frame = self.cap.read()
            if not ok:
                if self._is_file and self.loop:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = self.cap.read()
                    if not ok:
                        break
                else:
                    break
            yield frame

    def release(self):
        self.cap.release()
