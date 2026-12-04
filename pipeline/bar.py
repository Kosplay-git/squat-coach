"""Bar end tracking using OpenCV CSRT, rolling NCC confidence, and sanity checks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CRITERIA_PATH = PROJECT_ROOT / "skill" / "criteria.yaml"
PATCH_SCALE_FRACTION = 0.03
MIN_PATCH_HALF_SIZE = 16
MIN_OVERLAP_PIXELS = 8


def load_bar_tracking_min_confidence(
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> float:
    """Read bar_tracking_min_confidence from skill/criteria.yaml at runtime."""
    with Path(criteria_path).open("r", encoding="utf-8") as f:
        criteria = yaml.safe_load(f)
    return float(
        criteria["global_parameters"]["bar_tracking_min_confidence"]["value"]
    )


def load_bar_params(criteria_path: str | Path = DEFAULT_CRITERIA_PATH) -> dict[str, float]:
    """Read bar tracking parameters from skill/criteria.yaml at runtime."""
    with Path(criteria_path).open("r", encoding="utf-8") as f:
        criteria = yaml.safe_load(f)
    gp = criteria["global_parameters"]
    return {
        "min_confidence": float(gp["bar_tracking_min_confidence"]["value"]),
        "min_visibility": float(gp["min_landmark_visibility"]["value"]),
        "max_bar_jump": float(gp["max_bar_jump"]["value"]),
    }


def _compute_patch_half_size(
    width: int, height: int, x: float, y: float
) -> int:
    """Compute a valid centered patch half-size inside the frame around (x, y)."""
    xi, yi = int(round(x)), int(round(y))
    if xi < 0 or xi >= width or yi < 0 or yi >= height:
        raise ValueError(
            f"Initial bar point ({x}, {y}) is outside frame bounds ({width}x{height})."
        )
    target_half = max(
        MIN_PATCH_HALF_SIZE, int(round(PATCH_SCALE_FRACTION * min(width, height)))
    )
    max_half = min(xi, width - 1 - xi, yi, height - 1 - yi)
    half = min(target_half, max_half)
    if half < MIN_OVERLAP_PIXELS // 2:
        raise ValueError(
            f"Initial bar point ({x}, {y}) is too close to the frame edge ({width}x{height})."
        )
    return half


def _extract_aligned_patches(
    gray_ref: np.ndarray,
    ref_xy: tuple[int, int],
    gray_curr: np.ndarray,
    curr_xy: tuple[int, int],
    half: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract equal-sized grayscale patches around ref_xy and curr_xy within bounds."""
    height, width = gray_curr.shape[:2]
    rx, ry = ref_xy
    cx, cy = curr_xy
    if cx < 0 or cx >= width or cy < 0 or cy >= height:
        return None

    left = min(half, cx, rx)
    right = min(half, width - 1 - cx, width - 1 - rx)
    top = min(half, cy, ry)
    bottom = min(half, height - 1 - cy, height - 1 - ry)

    if left + right + 1 < MIN_OVERLAP_PIXELS or top + bottom + 1 < MIN_OVERLAP_PIXELS:
        return None

    ref_patch = gray_ref[ry - top : ry + bottom + 1, rx - left : rx + right + 1]
    curr_patch = gray_curr[cy - top : cy + bottom + 1, cx - left : cx + right + 1]
    return ref_patch, curr_patch


def compute_ncc_confidence(
    gray_ref: np.ndarray,
    ref_xy: tuple[int, int],
    gray_curr: np.ndarray,
    curr_xy: tuple[int, int],
    half: int,
) -> float:
    """Compute clamped [0, 1] zero-mean normalised cross correlation between patches."""
    patches = _extract_aligned_patches(gray_ref, ref_xy, gray_curr, curr_xy, half)
    if patches is None:
        return 0.0
    ref_patch, curr_patch = patches
    result = cv2.matchTemplate(curr_patch, ref_patch, cv2.TM_CCOEFF_NORMED)
    ncc = float(result[0, 0])
    if not np.isfinite(ncc):
        return 0.0
    return max(0.0, min(1.0, ncc))


def _create_tracker() -> cv2.Tracker:
    """Instantiate the OpenCV CSRT tracker."""
    return cv2.TrackerCSRT_create()


def _observed_hip_y(
    pose_by_frame: dict[int, dict[str, Any]],
    frame_idx: int,
    hip_key: str,
    min_visibility: float,
) -> float | None:
    """Return observed near-side hip y for frame_idx, or None if unobserved."""
    pose_frame = pose_by_frame.get(frame_idx)
    if pose_frame is None:
        return None
    hip = pose_frame["landmarks"].get(hip_key)
    if hip is None or hip["y"] is None or float(hip["visibility"]) < min_visibility:
        return None
    return float(hip["y"])


def _exceeds_bar_jump(
    prev_xy: tuple[float, float] | None,
    curr_xy: tuple[float, float],
    max_jump_px: float | None,
) -> bool:
    """Return True when bar displacement between consecutive frames exceeds max_jump_px."""
    if prev_xy is None or max_jump_px is None:
        return False
    dist = math.hypot(curr_xy[0] - prev_xy[0], curr_xy[1] - prev_xy[1])
    return dist > max_jump_px


def apply_bar_below_hip_check(
    bar_frames: list[dict[str, Any]],
    pose_frames: list[dict[str, Any]],
    near_side: str,
    min_visibility: float,
) -> list[dict[str, Any]]:
    """Mark any frame where bar y exceeds near-side hip y as not tracked."""
    hip_key = f"{near_side}_hip"
    pose_by_frame = {int(f["frame"]): f for f in pose_frames}
    updated: list[dict[str, Any]] = []
    for bar_entry in bar_frames:
        entry = dict(bar_entry)
        hip_y = _observed_hip_y(pose_by_frame, int(entry["frame"]), hip_key, min_visibility)
        bar_below_hip = (
            entry["y"] is not None
            and hip_y is not None
            and float(entry["y"]) > hip_y
        )
        entry["near_side_hip_y"] = hip_y
        entry["bar_below_hip"] = bar_below_hip
        if bar_below_hip:
            entry["tracked"] = False
        updated.append(entry)
    return updated


def track_bar(
    video_path: str | Path,
    x: float,
    y: float,
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
    pose_frames: list[dict[str, Any]] | None = None,
    near_side: str | None = None,
    femur_length: float | None = None,
) -> list[dict[str, Any]]:
    """Track the bar end from frame 0 (x, y) using rolling NCC, hip, and jump checks."""
    params = load_bar_params(criteria_path)
    min_confidence = params["min_confidence"]
    min_visibility = params["min_visibility"]
    max_jump_px = (
        params["max_bar_jump"] * femur_length if femur_length is not None else None
    )
    pose_by_frame = (
        {int(f["frame"]): f for f in pose_frames}
        if pose_frames is not None and near_side is not None
        else {}
    )
    hip_key = f"{near_side}_hip" if near_side is not None else ""

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    try:
        ok, frame0 = cap.read()
        if not ok or frame0 is None:
            raise ValueError(f"Could not read frame 0 from video: {video_path}")

        height, width = frame0.shape[:2]
        half = _compute_patch_half_size(width, height, x, y)
        rx, ry = int(round(x)), int(round(y))
        patch_side = 2 * half + 1
        bbox = (rx - half, ry - half, patch_side, patch_side)

        tracker = _create_tracker()
        tracker.init(frame0, bbox)
        ref_gray = cv2.cvtColor(frame0, cv2.COLOR_BGR2GRAY)
        ref_xy = (rx, ry)

        hip_y0 = (
            _observed_hip_y(pose_by_frame, 0, hip_key, min_visibility)
            if pose_by_frame
            else None
        )
        below_hip0 = hip_y0 is not None and float(y) > hip_y0
        low_conf0 = 1.0 < min_confidence
        tracked0 = not (low_conf0 or below_hip0)
        prev_xy: tuple[float, float] | None = (float(x), float(y))

        results: list[dict[str, Any]] = [
            {
                "frame": 0,
                "x": float(x),
                "y": float(y),
                "confidence": 1.0,
                "tracked": tracked0,
                "low_confidence": low_conf0,
                "bar_below_hip": below_hip0,
                "bar_jump_exceeded": False,
                "near_side_hip_y": hip_y0,
                "measurement_type": "measured",
            }
        ]

        frame_idx = 1
        while True:
            ok_read, bgr_frame = cap.read()
            if not ok_read or bgr_frame is None:
                break

            hip_y = (
                _observed_hip_y(pose_by_frame, frame_idx, hip_key, min_visibility)
                if pose_by_frame
                else None
            )
            ok_track, box = tracker.update(bgr_frame)
            if not ok_track:
                results.append(
                    {
                        "frame": frame_idx,
                        "x": None,
                        "y": None,
                        "confidence": 0.0,
                        "tracked": False,
                        "low_confidence": True,
                        "bar_below_hip": False,
                        "bar_jump_exceeded": False,
                        "near_side_hip_y": hip_y,
                        "measurement_type": "measured",
                    }
                )
                prev_xy = None
                frame_idx += 1
                continue

            bx, by, bw, bh = box
            cx = float(bx + bw / 2.0)
            cy = float(by + bh / 2.0)
            gray_curr = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)
            curr_xy_int = (int(round(cx)), int(round(cy)))
            confidence = compute_ncc_confidence(
                ref_gray,
                ref_xy,
                gray_curr,
                curr_xy_int,
                half,
            )

            low_confidence = confidence < min_confidence
            bar_below_hip = hip_y is not None and cy > hip_y
            bar_jump_exceeded = _exceeds_bar_jump(prev_xy, (cx, cy), max_jump_px)
            tracked = not (low_confidence or bar_below_hip or bar_jump_exceeded)

            if tracked:
                ref_gray = gray_curr
                ref_xy = curr_xy_int
            prev_xy = (cx, cy)

            results.append(
                {
                    "frame": frame_idx,
                    "x": cx,
                    "y": cy,
                    "confidence": confidence,
                    "tracked": tracked,
                    "low_confidence": low_confidence,
                    "bar_below_hip": bar_below_hip,
                    "bar_jump_exceeded": bar_jump_exceeded,
                    "near_side_hip_y": hip_y,
                    "measurement_type": "measured",
                }
            )
            frame_idx += 1

        return results
    finally:
        cap.release()
