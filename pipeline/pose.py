"""Pose extraction using MediaPipe Pose Landmarker (heavy model, video mode).

The heavy Pose Landmarker model file is stored at:
    models/pose_landmarker_heavy.task
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core import base_options

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "pose_landmarker_heavy.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_heavy/float16/latest/"
    "pose_landmarker_heavy.task"
)

TARGET_LANDMARKS = {
    "left_shoulder": vision.PoseLandmark.LEFT_SHOULDER,
    "right_shoulder": vision.PoseLandmark.RIGHT_SHOULDER,
    "left_hip": vision.PoseLandmark.LEFT_HIP,
    "right_hip": vision.PoseLandmark.RIGHT_HIP,
    "left_knee": vision.PoseLandmark.LEFT_KNEE,
    "right_knee": vision.PoseLandmark.RIGHT_KNEE,
    "left_ankle": vision.PoseLandmark.LEFT_ANKLE,
    "right_ankle": vision.PoseLandmark.RIGHT_ANKLE,
    "left_heel": vision.PoseLandmark.LEFT_HEEL,
    "right_heel": vision.PoseLandmark.RIGHT_HEEL,
    "left_foot_index": vision.PoseLandmark.LEFT_FOOT_INDEX,
    "right_foot_index": vision.PoseLandmark.RIGHT_FOOT_INDEX,
}


def download_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Download the heavy Pose Landmarker model file if not already present."""
    dest = Path(model_path)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(MODEL_URL, dest)
    return dest


def _build_landmarker(model_path: Path) -> vision.PoseLandmarker:
    """Create a MediaPipe PoseLandmarker configured in VIDEO running mode."""
    options = vision.PoseLandmarkerOptions(
        base_options=base_options.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO,
    )
    return vision.PoseLandmarker.create_from_options(options)


def _compute_timestamp_ms(
    cap: cv2.VideoCapture, frame_idx: int, fps: float, prev_ms: int
) -> int:
    """Compute a strictly monotonic frame timestamp in milliseconds."""
    pos_ms = int(round(cap.get(cv2.CAP_PROP_POS_MSEC)))
    if frame_idx > 0 and pos_ms <= prev_ms:
        pos_ms = int(round(frame_idx * 1000.0 / fps)) if fps > 0 else prev_ms + 1
    if pos_ms <= prev_ms:
        pos_ms = prev_ms + 1
    return pos_ms


def _extract_frame_landmarks(
    result: vision.PoseLandmarkerResult, width: int, height: int
) -> dict[str, dict[str, Any]]:
    """Convert normalized pose landmarks into pixel coordinates and visibility."""
    landmarks: dict[str, dict[str, Any]] = {}
    pose = result.pose_landmarks[0] if result.pose_landmarks else None
    for name, idx in TARGET_LANDMARKS.items():
        if pose is None:
            landmarks[name] = {
                "x": None,
                "y": None,
                "visibility": 0.0,
                "measurement_type": "estimated",
            }
            continue
        lm = pose[int(idx)]
        landmarks[name] = {
            "x": float(lm.x * width),
            "y": float(lm.y * height),
            "visibility": float(lm.visibility),
            "measurement_type": "estimated",
        }
    return landmarks


def extract_pose(
    video_path: str | Path, model_path: str | Path = DEFAULT_MODEL_PATH
) -> list[dict[str, Any]]:
    """Run MediaPipe Pose Landmarker (heavy, video mode) on every frame of a video."""
    model_file = Path(model_path)
    if not model_file.exists():
        raise FileNotFoundError(
            f"Pose Landmarker model not found at {model_file}. "
            "Run download_model() first."
        )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames: list[dict[str, Any]] = []
    prev_ms = -1
    frame_idx = 0

    try:
        with _build_landmarker(model_file) as landmarker:
            while True:
                ok, bgr_frame = cap.read()
                if not ok:
                    break
                timestamp_ms = _compute_timestamp_ms(cap, frame_idx, fps, prev_ms)
                prev_ms = timestamp_ms
                rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                frames.append(
                    {
                        "frame": frame_idx,
                        "timestamp_s": timestamp_ms / 1000.0,
                        "landmarks": _extract_frame_landmarks(result, width, height),
                    }
                )
                frame_idx += 1
    finally:
        cap.release()

    return frames


if __name__ == "__main__":
    saved_path = download_model()
    print(f"Model ready at: {saved_path}")
