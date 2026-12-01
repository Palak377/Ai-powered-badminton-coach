from dataclasses import dataclass
from pathlib import Path
import urllib.request
import cv2
import mediapipe as mp
import numpy as np


@dataclass
class FramePoseMetrics:
    timestamp_sec: float
    annotated_rgb: np.ndarray
    pose_detected: bool
    right_elbow_deg: float | None
    left_elbow_deg: float | None
    right_knee_deg: float | None
    left_knee_deg: float | None
    primary_angle_deg: float | None
    primary_label: str


POSE_CONNECTIONS_33 = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24), (23, 25), (25, 27),
    (24, 26), (26, 28), (27, 29), (29, 31), (28, 30), (30, 32),
]

LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
)


class BadmintonPoseAnalyzer:
    def __init__(self, min_detection_confidence: float = 0.5, min_tracking_confidence: float = 0.5):
        self._use_solutions = hasattr(mp, "solutions") and hasattr(mp.solutions, "pose")
        self._pose = None
        self._landmarker = None
        self._mp_pose = None
        self._mp_drawing = None

        if self._use_solutions:
            self._mp_pose = mp.solutions.pose
            self._mp_drawing = mp.solutions.drawing_utils
            self._pose = self._mp_pose.Pose(
                static_image_mode=True,
                model_complexity=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
        else:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision

            cache_dir = Path(__file__).resolve().parent.parent / ".cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            model_path = cache_dir / "pose_landmarker_lite.task"
            if not model_path.exists():
                urllib.request.urlretrieve(LANDMARKER_MODEL_URL, model_path)

            base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
            options = vision.PoseLandmarkerOptions(
                base_options=base_options,
                running_mode=vision.RunningMode.IMAGE,
                min_pose_detection_confidence=min_detection_confidence,
                min_pose_presence_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = vision.PoseLandmarker.create_from_options(options)

    @staticmethod
    def calculate_angle_deg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        va = np.array(a, dtype=np.float64) - np.array(b, dtype=np.float64)
        vc = np.array(c, dtype=np.float64) - np.array(b, dtype=np.float64)
        norm_a = np.linalg.norm(va)
        norm_c = np.linalg.norm(vc)
        if norm_a < 1e-6 or norm_c < 1e-6:
            return 0.0
        cos_theta = float(np.clip(np.dot(va, vc) / (norm_a * norm_c), -1.0, 1.0))
        return round(float(np.degrees(np.arccos(cos_theta))), 1)

    @staticmethod
    def _pt_from_norm(lm, width: int, height: int) -> tuple[float, float] | None:
        vis = getattr(lm, "visibility", None)
        if vis is not None and float(vis) < 0.4:
            return None
        return (float(lm.x) * width, float(lm.y) * height)

    @staticmethod
    def _draw_custom_skeleton(annotated: np.ndarray, pts: dict[int, tuple[float, float]]) -> None:
        for start_idx, end_idx in POSE_CONNECTIONS_33:
            if start_idx in pts and end_idx in pts:
                p1 = (int(pts[start_idx][0]), int(pts[start_idx][1]))
                p2 = (int(pts[end_idx][0]), int(pts[end_idx][1]))
                cv2.line(annotated, p1, p2, (2, 132, 199), 2)
        for px, py in pts.values():
            cv2.circle(annotated, (int(px), int(py)), 4, (15, 118, 110), -1)

    def analyze_frame(
        self,
        rgb_frame: np.ndarray,
        timestamp_sec: float = 0.0,
        focus_area: str = "Overhead Clear / Smash",
    ) -> FramePoseMetrics:
        h, w, _ = rgb_frame.shape
        annotated = rgb_frame.copy()
        raw_landmarks = None

        if self._use_solutions and self._pose is not None:
            results = self._pose.process(rgb_frame)
            if results.pose_landmarks:
                self._mp_drawing.draw_landmarks(
                    annotated,
                    results.pose_landmarks,
                    self._mp_pose.POSE_CONNECTIONS,
                )
                raw_landmarks = results.pose_landmarks.landmark
        elif self._landmarker is not None:
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
            detection = self._landmarker.detect(mp_image)
            if detection.pose_landmarks:
                raw_landmarks = detection.pose_landmarks[0]

        if not raw_landmarks:
            return FramePoseMetrics(
                timestamp_sec=timestamp_sec,
                annotated_rgb=annotated,
                pose_detected=False,
                right_elbow_deg=None,
                left_elbow_deg=None,
                right_knee_deg=None,
                left_knee_deg=None,
                primary_angle_deg=None,
                primary_label="No Pose Detected",
            )

        pts: dict[int, tuple[float, float]] = {}
        for idx, lm in enumerate(raw_landmarks):
            pt = self._pt_from_norm(lm, w, h)
            if pt is not None:
                pts[idx] = pt

        if not self._use_solutions:
            self._draw_custom_skeleton(annotated, pts)

        r_sh, r_el, r_wr = pts.get(12), pts.get(14), pts.get(16)
        l_sh, l_el, l_wr = pts.get(11), pts.get(13), pts.get(15)
        r_hp, r_kn, r_an = pts.get(24), pts.get(26), pts.get(28)
        l_hp, l_kn, l_an = pts.get(23), pts.get(25), pts.get(27)

        right_elbow = self.calculate_angle_deg(r_sh, r_el, r_wr) if (r_sh and r_el and r_wr) else None
        left_elbow = self.calculate_angle_deg(l_sh, l_el, l_wr) if (l_sh and l_el and l_wr) else None
        right_knee = self.calculate_angle_deg(r_hp, r_kn, r_an) if (r_hp and r_kn and r_an) else None
        left_knee = self.calculate_angle_deg(l_hp, l_kn, l_an) if (l_hp and l_kn and l_an) else None

        if "Lunge" in focus_area or "Footwork" in focus_area:
            knees = [v for v in (right_knee, left_knee) if v is not None]
            primary_angle = min(knees) if knees else None
            primary_label = "Knee Flexion Angle"
        else:
            elbows = [v for v in (right_elbow, left_elbow) if v is not None]
            primary_angle = max(elbows) if elbows else None
            primary_label = "Elbow Extension Angle"

        if primary_angle is not None:
            cv2.putText(
                annotated,
                f"{primary_label}: {primary_angle} deg",
                (16, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (15, 118, 110),
                2,
            )

        return FramePoseMetrics(
            timestamp_sec=timestamp_sec,
            annotated_rgb=annotated,
            pose_detected=True,
            right_elbow_deg=right_elbow,
            left_elbow_deg=left_elbow,
            right_knee_deg=right_knee,
            left_knee_deg=left_knee,
            primary_angle_deg=primary_angle,
            primary_label=primary_label,
        )

    def analyze_frames(self, frames: list, focus_area: str = "Overhead Clear / Smash") -> list[FramePoseMetrics]:
        return [self.analyze_frame(f.rgb, f.timestamp_sec, focus_area=focus_area) for f in frames]

    def close(self) -> None:
        if self._pose is not None:
            self._pose.close()
        if self._landmarker is not None:
            self._landmarker.close()