from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class VideoValidationResult:
    is_valid: bool
    message: str
    duration_sec: float
    fps: float
    width: int
    height: int
    motion_score: float


def validate_badminton_video(video_path: str | Path, max_duration_sec: float = 120.0) -> VideoValidationResult:
    path = Path(video_path)
    if not path.exists() or path.stat().st_size == 0:
        return VideoValidationResult(False, "Uploaded video file is empty or missing.", 0.0, 0.0, 0, 0, 0.0)

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return VideoValidationResult(False, "Could not open video file. Try a standard MP4, MOV, or AVI clip.", 0.0, 0.0, 0, 0, 0.0)

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = round(frame_count / fps, 2) if fps > 0 and frame_count > 0 else 0.0

        if frame_count < 5:
            return VideoValidationResult(False, "Video has too few frames to analyze.", duration, fps, width, height, 0.0)

        if duration > max_duration_sec:
            return VideoValidationResult(
                False,
                f"Clip is {duration:.1f}s long. Please upload a shorter clip (under {int(max_duration_sec)}s).",
                duration,
                fps,
                width,
                height,
                0.0,
            )

        sample_indices = np.linspace(0, frame_count - 1, num=min(12, frame_count), dtype=int)
        prev_gray = None
        diffs: list[float] = []
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (320, 180))
            if prev_gray is not None:
                diffs.append(float(np.mean(np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32)))))
            prev_gray = gray

        motion_score = round(float(np.mean(diffs)), 2) if diffs else 0.0
        if motion_score < 0.5:
            return VideoValidationResult(
                False,
                "Very little movement detected in the clip. Upload an active rally, stroke, or footwork clip.",
                duration,
                fps,
                width,
                height,
                motion_score,
            )

        return VideoValidationResult(
            True,
            f"Valid practice clip ({duration:.1f}s, {width}x{height}, motion score {motion_score}).",
            duration,
            fps,
            width,
            height,
            motion_score,
        )
    finally:
        cap.release()