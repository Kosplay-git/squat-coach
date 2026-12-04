"""Rep segmentation and biomechanical reference metrics from pose landmarks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CRITERIA_PATH = PROJECT_ROOT / "skill" / "criteria.yaml"
LANDMARK_KEY_MAP = {"toe": "foot_index"}


def load_criteria_params(criteria_path: str | Path = DEFAULT_CRITERIA_PATH) -> dict[str, Any]:
    """Load global parameters from skill/criteria.yaml at runtime."""
    with Path(criteria_path).open("r", encoding="utf-8") as f:
        criteria = yaml.safe_load(f)
    gp = criteria["global_parameters"]
    return {
        "min_landmark_visibility": float(gp["min_landmark_visibility"]["value"]),
        "standing_hip_band": float(gp["standing_hip_band"]["value"]),
        "min_rep_hip_travel": float(gp["min_rep_hip_travel"]["value"]),
        "early_ascent_fraction": float(gp["early_ascent_fraction"]["value"]),
        "smoothing_window": float(gp["smoothing_window"]["value"]),
        "required_landmarks": list(gp["required_landmarks"]),
    }


def _landmark_name(side: str, part: str) -> str:
    """Map a side and criteria landmark name to the pose.py landmark key."""
    suffix = LANDMARK_KEY_MAP.get(part, part)
    return f"{side}_{suffix}"


def select_near_side(
    frames: list[dict[str, Any]], required_landmarks: list[str]
) -> str:
    """Return the side ('left' or 'right') with higher mean visibility across required landmarks."""
    if not frames:
        raise ValueError("Cannot select near side from empty frames.")
    scores: dict[str, float] = {}
    for side in ("left", "right"):
        vis_values = [
            float(frame["landmarks"][_landmark_name(side, part)]["visibility"])
            for frame in frames
            for part in required_landmarks
        ]
        scores[side] = float(np.mean(vis_values))
    return "left" if scores["left"] >= scores["right"] else "right"


def detect_facing_direction(
    frames: list[dict[str, Any]], near_side: str, min_visibility: float
) -> str:
    """Determine facing direction ('left' or 'right') from near-side toe x vs heel x."""
    toe_key = _landmark_name(near_side, "toe")
    heel_key = _landmark_name(near_side, "heel")
    diffs = [
        float(f["landmarks"][toe_key]["x"]) - float(f["landmarks"][heel_key]["x"])
        for f in frames
        if f["landmarks"][toe_key]["x"] is not None
        and f["landmarks"][heel_key]["x"] is not None
        and float(f["landmarks"][toe_key]["visibility"]) >= min_visibility
        and float(f["landmarks"][heel_key]["visibility"]) >= min_visibility
    ]
    if not diffs:
        diffs = [
            float(f["landmarks"][toe_key]["x"]) - float(f["landmarks"][heel_key]["x"])
            for f in frames
            if f["landmarks"][toe_key]["x"] is not None
            and f["landmarks"][heel_key]["x"] is not None
        ]
    if not diffs:
        raise ValueError("Cannot determine facing direction without valid toe and heel landmarks.")
    return "right" if float(np.median(diffs)) >= 0.0 else "left"


def _extract_raw_hip_y(
    frames: list[dict[str, Any]], near_side: str, min_visibility: float
) -> np.ndarray:
    """Extract per-frame near-side hip y values, masking unobserved frames as NaN."""
    hip_key = _landmark_name(near_side, "hip")
    raw = np.array(
        [
            float(f["landmarks"][hip_key]["y"])
            if f["landmarks"][hip_key]["y"] is not None
            and float(f["landmarks"][hip_key]["visibility"]) >= min_visibility
            else np.nan
            for f in frames
        ],
        dtype=float,
    )
    if np.all(np.isnan(raw)):
        raw = np.array(
            [
                float(f["landmarks"][hip_key]["y"])
                if f["landmarks"][hip_key]["y"] is not None
                else np.nan
                for f in frames
            ],
            dtype=float,
        )
    if np.all(np.isnan(raw)):
        raise ValueError("No valid hip y coordinates found in frames.")
    return raw


def smooth_hip_y(
    frames: list[dict[str, Any]],
    near_side: str,
    smoothing_window_s: float,
    min_visibility: float,
) -> np.ndarray:
    """Smooth near-side hip y using a centered window of smoothing_window seconds."""
    raw = _extract_raw_hip_y(frames, near_side, min_visibility)
    n = len(frames)
    if n < 2:
        return raw.copy()
    timestamps = np.array([float(f["timestamp_s"]) for f in frames], dtype=float)
    dt = float(np.median(np.diff(timestamps)))
    win_frames = max(1, int(round(smoothing_window_s / dt))) if dt > 0 else 1
    if win_frames % 2 == 0:
        win_frames += 1
    half = win_frames // 2

    smoothed = np.empty(n, dtype=float)
    for i in range(n):
        window = raw[max(0, i - half) : min(n, i + half + 1)]
        valid = window[~np.isnan(window)]
        smoothed[i] = float(np.mean(valid)) if len(valid) > 0 else np.nan

    if np.any(np.isnan(smoothed)):
        valid_idx = np.flatnonzero(~np.isnan(smoothed))
        all_idx = np.arange(n)
        smoothed = np.interp(all_idx, valid_idx, smoothed[valid_idx])
    return smoothed


def _pair_distances(
    frames: list[dict[str, Any]],
    key_a: str,
    key_b: str,
    min_visibility: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Euclidean pixel distances and visibility validity mask between two landmarks."""
    n = len(frames)
    dists = np.full(n, np.nan, dtype=float)
    valid = np.zeros(n, dtype=bool)
    for i, f in enumerate(frames):
        a = f["landmarks"][key_a]
        b = f["landmarks"][key_b]
        if a["x"] is None or a["y"] is None or b["x"] is None or b["y"] is None:
            continue
        dists[i] = math.hypot(float(a["x"]) - float(b["x"]), float(a["y"]) - float(b["y"]))
        if float(a["visibility"]) >= min_visibility and float(b["visibility"]) >= min_visibility:
            valid[i] = True
    if not np.any(valid):
        valid = ~np.isnan(dists)
    return dists, valid


def compute_standing_and_lengths(
    frames: list[dict[str, Any]],
    near_side: str,
    smoothed_hip: np.ndarray,
    standing_hip_band: float,
    min_visibility: float,
) -> tuple[np.ndarray, float, float]:
    """Compute standing frame mask, femur_length, and foot_length iteratively."""
    femur_dists, femur_valid = _pair_distances(
        frames,
        _landmark_name(near_side, "hip"),
        _landmark_name(near_side, "knee"),
        min_visibility,
    )
    if not np.any(femur_valid):
        raise ValueError("No valid hip-to-knee frames to estimate femur_length.")

    femur_length = float(np.median(femur_dists[femur_valid]))
    highest_hip_y = float(np.min(smoothed_hip))
    standing_mask = np.zeros(len(frames), dtype=bool)

    for _ in range(5):
        new_mask = smoothed_hip <= highest_hip_y + standing_hip_band * femur_length
        masked_femurs = femur_dists[new_mask & femur_valid]
        if len(masked_femurs) > 0:
            femur_length = float(np.median(masked_femurs))
        if np.array_equal(new_mask, standing_mask):
            break
        standing_mask = new_mask

    foot_dists, foot_valid = _pair_distances(
        frames,
        _landmark_name(near_side, "heel"),
        _landmark_name(near_side, "toe"),
        min_visibility,
    )
    standing_feet = foot_dists[standing_mask & foot_valid]
    if len(standing_feet) > 0:
        foot_length = float(np.median(standing_feet))
    elif np.any(foot_valid):
        foot_length = float(np.median(foot_dists[foot_valid]))
    else:
        raise ValueError("No valid heel-to-toe frames to estimate foot_length.")

    return standing_mask, femur_length, foot_length


def _find_prominent_bottoms(
    smoothed_hip: np.ndarray, min_prominence: float
) -> list[tuple[int, float]]:
    """Find local maxima of smoothed hip y with prominence at least min_prominence."""
    n = len(smoothed_hip)
    candidates: list[int] = []
    i = 1
    while i < n - 1:
        if smoothed_hip[i] > smoothed_hip[i - 1]:
            j = i
            while j < n - 1 and smoothed_hip[j] == smoothed_hip[j + 1]:
                j += 1
            if j < n - 1 and smoothed_hip[j] > smoothed_hip[j + 1]:
                candidates.append((i + j) // 2)
            i = j + 1
        else:
            i += 1

    kept: list[tuple[int, float]] = []
    for p in candidates:
        left_min = float(smoothed_hip[p])
        for k in range(p - 1, -1, -1):
            if smoothed_hip[k] > smoothed_hip[p]:
                break
            if smoothed_hip[k] < left_min:
                left_min = float(smoothed_hip[k])

        right_min = float(smoothed_hip[p])
        for k in range(p + 1, n):
            if smoothed_hip[k] >= smoothed_hip[p]:
                break
            if smoothed_hip[k] < right_min:
                right_min = float(smoothed_hip[k])

        prominence = float(smoothed_hip[p]) - max(left_min, right_min)
        if prominence >= min_prominence:
            kept.append((p, prominence))
    return kept


def _frame_ref(frame_data: dict[str, Any]) -> dict[str, Any]:
    """Build a frame number and timestamp dictionary for a single frame."""
    return {
        "frame": int(frame_data["frame"]),
        "timestamp_s": float(frame_data["timestamp_s"]),
    }


def _detect_reps(
    frames: list[dict[str, Any]],
    smoothed_hip: np.ndarray,
    standing_mask: np.ndarray,
    femur_length: float,
    min_rep_hip_travel: float,
    early_ascent_fraction: float,
) -> list[dict[str, Any]]:
    """Segment reps and return key phase frames and timestamps for each rep."""
    min_prominence = min_rep_hip_travel * femur_length
    peaks = _find_prominent_bottoms(smoothed_hip, min_prominence)
    bottom_indices = [p for p, _ in peaks]
    n = len(frames)
    reps: list[dict[str, Any]] = []

    for rep_num, (bottom_idx, prominence) in enumerate(peaks, start=1):
        left_bound = bottom_indices[rep_num - 2] if rep_num > 1 else 0
        right_bound = bottom_indices[rep_num] if rep_num < len(bottom_indices) else n - 1

        stand_left = [k for k in range(left_bound, bottom_idx + 1) if standing_mask[k]]
        start_idx = (
            stand_left[-1]
            if stand_left
            else left_bound + int(np.argmin(smoothed_hip[left_bound : bottom_idx + 1]))
        )
        while start_idx > left_bound and smoothed_hip[start_idx - 1] < smoothed_hip[start_idx]:
            start_idx -= 1

        stand_right = [k for k in range(bottom_idx, right_bound + 1) if standing_mask[k]]
        lockout_idx = (
            stand_right[0]
            if stand_right
            else bottom_idx + int(np.argmin(smoothed_hip[bottom_idx : right_bound + 1]))
        )
        while lockout_idx < right_bound and smoothed_hip[lockout_idx + 1] < smoothed_hip[lockout_idx]:
            lockout_idx += 1

        top_y = min(float(smoothed_hip[start_idx]), float(smoothed_hip[lockout_idx]))
        hip_travel = float(smoothed_hip[bottom_idx]) - top_y
        target_y = float(smoothed_hip[bottom_idx]) - early_ascent_fraction * hip_travel
        early_ascent_idx = next(
            (k for k in range(bottom_idx, lockout_idx + 1) if smoothed_hip[k] <= target_y),
            lockout_idx,
        )

        reps.append(
            {
                "rep": rep_num,
                "start_of_descent": _frame_ref(frames[start_idx]),
                "bottom_frame": _frame_ref(frames[bottom_idx]),
                "end_of_early_ascent": _frame_ref(frames[early_ascent_idx]),
                "lockout": _frame_ref(frames[lockout_idx]),
                "prominence": {
                    "value": prominence,
                    "unit": "pixels",
                    "measurement_type": "estimated",
                },
                "hip_travel": {
                    "value": hip_travel,
                    "unit": "pixels",
                    "measurement_type": "estimated",
                },
            }
        )
    return reps


def analyze_reps(
    frames: list[dict[str, Any]],
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> dict[str, Any]:
    """Compute near side, facing direction, standing frames, reference lengths, and reps."""
    params = load_criteria_params(criteria_path)
    near_side = select_near_side(frames, params["required_landmarks"])
    facing_direction = detect_facing_direction(
        frames, near_side, params["min_landmark_visibility"]
    )
    smoothed_hip = smooth_hip_y(
        frames,
        near_side,
        params["smoothing_window"],
        params["min_landmark_visibility"],
    )
    standing_mask, femur_length, foot_length = compute_standing_and_lengths(
        frames,
        near_side,
        smoothed_hip,
        params["standing_hip_band"],
        params["min_landmark_visibility"],
    )
    standing_frames = [int(frames[i]["frame"]) for i in range(len(frames)) if standing_mask[i]]
    reps = _detect_reps(
        frames,
        smoothed_hip,
        standing_mask,
        femur_length,
        params["min_rep_hip_travel"],
        params["early_ascent_fraction"],
    )
    return {
        "near_side": near_side,
        "facing_direction": facing_direction,
        "standing_frames": standing_frames,
        "femur_length": {
            "value": femur_length,
            "unit": "pixels",
            "measurement_type": "estimated",
        },
        "foot_length": {
            "value": foot_length,
            "unit": "pixels",
            "measurement_type": "estimated",
        },
        "smoothed_hip_y": {
            "values": [float(v) for v in smoothed_hip],
            "unit": "pixels",
            "measurement_type": "estimated",
        },
        "reps": reps,
    }
