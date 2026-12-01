from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np


@dataclass
class ExtractedFrame:
    index: int
    timestamp_sec: float
    rgb: np.ndarray
    motion_energy: float


def extract_frames_and_keyframe(
    video_path: str | Path,
    num_frames: int = 6,
    save_dir: str | Path | None = None,
) -> tuple[list[ExtractedFrame], ExtractedFrame | None]:
    path = Path(video_path)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return [], None

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total_frames <= 0:
            return [], None

        indices = np.linspace(0, total_frames - 1, num=min(num_frames, total_frames), dtype=int)
        extracted: list[ExtractedFrame] = []
        prev_small = None

        for seq_idx, frame_idx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            small = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (160, 90)).astype(np.float32)
            energy = float(np.mean(np.abs(small - prev_small))) if prev_small is not None else 0.0
            prev_small = small

            extracted.append(
                ExtractedFrame(
                    index=seq_idx,
                    timestamp_sec=round(float(frame_idx) / fps, 2),
                    rgb=rgb,
                    motion_energy=round(energy, 2),
                )
            )

        if not extracted:
            return [], None

        keyframe = max(extracted, key=lambda f: f.motion_energy)
        if keyframe.motion_energy == 0.0:
            keyframe = extracted[len(extracted) // 2]

        if save_dir is not None:
            out_dir = Path(save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            for item in extracted:
                bgr_out = cv2.cvtColor(item.rgb, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(out_dir / f"frame_{item.index:02d}_{item.timestamp_sec}s.jpg"), bgr_out)

        return extracted, keyframe
    finally:
        cap.release()