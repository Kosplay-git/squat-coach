"""Biomechanical precondition checks and per-rep measurements from pose and bar data."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pipeline.reps import DEFAULT_CRITERIA_PATH, _landmark_name


def load_criteria(criteria_path: str | Path = DEFAULT_CRITERIA_PATH) -> dict[str, Any]:
    """Load the full skill/criteria.yaml dictionary at runtime."""
    with Path(criteria_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _criterion_by_id(criteria_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index criteria entries by their criterion id (e.g., C1..C15)."""
    return {item["id"]: item for item in criteria_data["criteria"]}


def _precondition_by_id(criteria_data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Index video_preconditions entries by their id."""
    return {item["id"]: item for item in criteria_data["video_preconditions"]}


def combine_point_types(
    input_names: list[str],
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
    point_types_cfg: dict[str, Any] | None = None,
) -> tuple[list[dict[str, str]], str]:
    """Build inputs list and combined type from conventions.point_types in criteria.yaml."""
    cfg = (
        point_types_cfg
        if point_types_cfg is not None
        else load_criteria(criteria_path)["conventions"]["point_types"]
    )
    points_cfg = cfg["points"]
    observed_label = str(cfg["observed_label"])
    estimated_label = str(cfg["estimated_label"])
    inputs = [{"name": name, "type": str(points_cfg[name]["type"])} for name in input_names]
    final_type = (
        observed_label
        if inputs and all(item["type"] == observed_label for item in inputs)
        else estimated_label
    )
    return inputs, final_type


def _is_observed(landmark: dict[str, Any], min_visibility: float) -> bool:
    """Return True when a landmark has pixel coordinates and meets min_visibility."""
    return (
        landmark.get("x") is not None
        and landmark.get("y") is not None
        and float(landmark.get("visibility", 0.0)) >= min_visibility
    )


def _median_frame_dt(frames: list[dict[str, Any]]) -> float:
    """Compute the median timestamp step in seconds across consecutive frames."""
    if len(frames) < 2:
        return 0.0
    timestamps = np.array([float(f["timestamp_s"]) for f in frames], dtype=float)
    diffs = np.diff(timestamps)
    positive = diffs[diffs > 0]
    return float(np.median(positive)) if len(positive) > 0 else 0.0


def smooth_near_landmarks(
    frames: list[dict[str, Any]],
    near_side: str,
    landmark_parts: list[str],
    smoothing_window_s: float,
    min_visibility: float,
) -> dict[str, list[dict[str, Any]]]:
    """Smooth observed near-side landmark coordinates with a centered time window."""
    n = len(frames)
    dt = _median_frame_dt(frames)
    win_frames = max(1, int(round(smoothing_window_s / dt))) if dt > 0 else 1
    if win_frames % 2 == 0:
        win_frames += 1
    half = win_frames // 2

    smoothed: dict[str, list[dict[str, Any]]] = {}
    for part in landmark_parts:
        key = _landmark_name(near_side, part)
        raw_entries = [f["landmarks"][key] for f in frames]
        obs_flags = [_is_observed(lm, min_visibility) for lm in raw_entries]
        xs = np.array(
            [float(lm["x"]) if ok else np.nan for lm, ok in zip(raw_entries, obs_flags)],
            dtype=float,
        )
        ys = np.array(
            [float(lm["y"]) if ok else np.nan for lm, ok in zip(raw_entries, obs_flags)],
            dtype=float,
        )
        part_series: list[dict[str, Any]] = []
        for i in range(n):
            if not obs_flags[i]:
                part_series.append({"x": None, "y": None, "observed": False})
                continue
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            win_x = xs[lo:hi]
            win_y = ys[lo:hi]
            valid_x = win_x[~np.isnan(win_x)]
            valid_y = win_y[~np.isnan(win_y)]
            part_series.append(
                {
                    "x": float(np.mean(valid_x)),
                    "y": float(np.mean(valid_y)),
                    "observed": True,
                }
            )
        smoothed[part] = part_series
    return smoothed


def _check_side_view(
    frames: list[dict[str, Any]],
    femur_length: float,
    min_visibility: float,
    precond_spec: dict[str, Any],
) -> dict[str, Any]:
    """Check whether left and right hip landmarks stay horizontally close."""
    thresh_spec = precond_spec["threshold"]
    threshold = float(thresh_spec["value"])
    deltas = []
    for f in frames:
        lh = f["landmarks"]["left_hip"]
        rh = f["landmarks"]["right_hip"]
        if _is_observed(lh, min_visibility) and _is_observed(rh, min_visibility):
            deltas.append(abs(float(lh["x"]) - float(rh["x"])) / femur_length)

    if not deltas:
        return {
            "id": "side_view",
            "passed": False,
            "value": None,
            "unit": thresh_spec.get("unit"),
            "threshold": {
                "value": threshold,
                "unit": thresh_spec.get("unit"),
                "origin": thresh_spec.get("origin"),
            },
            "reason": precond_spec["if_failed"],
        }

    median_dx = float(np.median(deltas))
    passed = median_dx <= threshold
    return {
        "id": "side_view",
        "passed": passed,
        "value": median_dx,
        "unit": thresh_spec.get("unit"),
        "threshold": {
            "value": threshold,
            "unit": thresh_spec.get("unit"),
            "origin": thresh_spec.get("origin"),
        },
        "reason": None if passed else precond_spec["if_failed"],
    }


def _check_full_body(
    frames: list[dict[str, Any]],
    near_side: str,
    required_landmarks: list[str],
    min_visibility: float,
    min_valid_frame_ratio: float,
    ratio_origin: str,
    precond_spec: dict[str, Any],
) -> dict[str, Any]:
    """Check whether every required near-side landmark meets min_valid_frame_ratio."""
    total = len(frames)
    per_landmark: dict[str, float] = {}
    for part in required_landmarks:
        key = _landmark_name(near_side, part)
        obs = sum(1 for f in frames if _is_observed(f["landmarks"][key], min_visibility))
        per_landmark[part] = (obs / total) if total > 0 else 0.0

    min_ratio = min(per_landmark.values()) if per_landmark else 0.0
    passed = total > 0 and min_ratio >= min_valid_frame_ratio
    return {
        "id": "full_body_in_frame",
        "passed": passed,
        "value": min_ratio,
        "unit": "frame_ratio",
        "threshold": {
            "value": min_valid_frame_ratio,
            "unit": "frame_ratio",
            "origin": ratio_origin,
        },
        "per_landmark_ratio": per_landmark,
        "reason": None if passed else precond_spec["if_failed"],
    }


def _check_single_lifter(
    frames: list[dict[str, Any]],
    min_valid_frame_ratio: float,
    ratio_origin: str,
    precond_spec: dict[str, Any],
) -> dict[str, Any]:
    """Check that exactly one lifter pose is detected across the video."""
    total = len(frames)
    detected = sum(
        1
        for f in frames
        if any(lm.get("x") is not None for lm in f["landmarks"].values())
    )
    detected_ratio = (detected / total) if total > 0 else 0.0
    max_poses = max((int(f.get("num_poses", 1)) for f in frames), default=0)
    passed = total > 0 and detected_ratio >= min_valid_frame_ratio and max_poses == 1
    return {
        "id": "single_lifter",
        "passed": passed,
        "value": max_poses if max_poses > 1 else detected_ratio,
        "unit": "poses" if max_poses > 1 else "frame_ratio",
        "threshold": {
            "value": min_valid_frame_ratio,
            "unit": "frame_ratio",
            "origin": ratio_origin,
        },
        "reason": None if passed else precond_spec["if_failed"],
    }


def _check_bar_tracked(
    reps: list[dict[str, Any]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    min_valid_frame_ratio: float,
    min_bar_confidence: float,
    bar_conf_origin: str,
    precond_spec: dict[str, Any],
) -> dict[str, Any]:
    """Summarize bar tracking availability and per-rep tracked frame ratios."""
    if bar_by_frame is None:
        return {
            "id": "bar_tracked",
            "passed": False,
            "provided": False,
            "per_rep": [],
            "threshold": {
                "value": min_bar_confidence,
                "unit": "confidence",
                "origin": bar_conf_origin,
            },
            "reason": "No bar coordinates were provided.",
        }

    per_rep: list[dict[str, Any]] = []
    all_passed = True
    for rep in reps:
        start_f = int(rep["start_of_descent"]["frame"])
        bot_f = int(rep["bottom_frame"]["frame"])
        end_f = int(rep["lockout"]["frame"])
        rep_frames = [f for f in range(start_f, end_f + 1) if f in bar_by_frame]
        tracked_count = sum(1 for f in rep_frames if bar_by_frame[f].get("tracked"))
        ratio = (tracked_count / len(rep_frames)) if rep_frames else 0.0
        bot_tracked = bool(bar_by_frame.get(bot_f, {}).get("tracked", False))
        rep_passed = ratio >= min_valid_frame_ratio and bot_tracked
        if not rep_passed:
            all_passed = False
        per_rep.append(
            {
                "rep": int(rep["rep"]),
                "passed": rep_passed,
                "tracked_ratio": ratio,
                "bottom_tracked": bot_tracked,
                "reason": None if rep_passed else precond_spec["if_failed"],
            }
        )

    return {
        "id": "bar_tracked",
        "passed": all_passed,
        "provided": True,
        "per_rep": per_rep,
        "threshold": {
            "value": min_bar_confidence,
            "unit": "confidence",
            "origin": bar_conf_origin,
        },
        "reason": None if all_passed else precond_spec["if_failed"],
    }


def _check_bar_position(
    bar_position: str, precond_spec: dict[str, Any]
) -> dict[str, Any]:
    """Record the bar_position_low precondition outcome from the user answer."""
    if bar_position == "high":
        return {
            "id": "bar_position_low",
            "status": "FAIL",
            "passed": False,
            "answer": bar_position,
            "reason": precond_spec["if_high_bar"],
        }
    if bar_position == "not_sure":
        return {
            "id": "bar_position_low",
            "status": "ASSUMED",
            "passed": None,
            "answer": bar_position,
            "note": precond_spec["if_not_sure"],
            "reason": None,
        }
    return {
        "id": "bar_position_low",
        "status": "PASS",
        "passed": True,
        "answer": bar_position,
        "reason": None,
    }


def check_video_preconditions(
    frames: list[dict[str, Any]],
    rep_analysis: dict[str, Any],
    bar_frames: list[dict[str, Any]] | None,
    bar_position: str,
    criteria_data: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate all video_preconditions defined in skill/criteria.yaml."""
    gp = criteria_data["global_parameters"]
    preconds = _precondition_by_id(criteria_data)
    min_vis = float(gp["min_landmark_visibility"]["value"])
    min_ratio = float(gp["min_valid_frame_ratio"]["value"])
    ratio_origin = gp["min_valid_frame_ratio"]["origin"]
    min_bar_conf = float(gp["bar_tracking_min_confidence"]["value"])
    bar_conf_origin = gp["bar_tracking_min_confidence"]["origin"]
    required_landmarks = list(gp["required_landmarks"])

    near_side = rep_analysis["near_side"]
    femur_length = float(rep_analysis["femur_length"]["value"])
    bar_by_frame = (
        {int(b["frame"]): b for b in bar_frames} if bar_frames is not None else None
    )

    side_view_res = _check_side_view(
        frames, femur_length, min_vis, preconds["side_view"]
    )
    full_body_res = _check_full_body(
        frames,
        near_side,
        required_landmarks,
        min_vis,
        min_ratio,
        ratio_origin,
        preconds["full_body_in_frame"],
    )
    single_lifter_res = _check_single_lifter(
        frames, min_ratio, ratio_origin, preconds["single_lifter"]
    )
    bar_tracked_res = _check_bar_tracked(
        rep_analysis["reps"],
        bar_by_frame,
        min_ratio,
        min_bar_conf,
        bar_conf_origin,
        preconds["bar_tracked"],
    )
    bar_pos_res = _check_bar_position(bar_position, preconds["bar_position_low"])

    whole_video_checks = [side_view_res, full_body_res, single_lifter_res]
    failed_whole = [c["reason"] for c in whole_video_checks if not c["passed"]]

    return {
        "whole_video_passed": len(failed_whole) == 0,
        "whole_video_failure_reasons": failed_whole,
        "checks": [
            side_view_res,
            full_body_res,
            single_lifter_res,
            bar_tracked_res,
            bar_pos_res,
        ],
    }


def _signed_horizontal(x_a: float, x_b: float, facing_direction: str) -> float:
    """Return signed horizontal offset (x_a - x_b) where positive means facing forward."""
    return (x_a - x_b) if facing_direction == "right" else (x_b - x_a)


def _torso_angle_at_index(
    idx: int,
    frame_num: int,
    smoothed: dict[str, list[dict[str, Any]]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    facing_direction: str,
    point_types_cfg: dict[str, Any],
) -> tuple[float | None, str | None, list[dict[str, str]], str | None, str | None]:
    """Compute back_angle in degrees using with_bar or without_bar torso_line."""
    hip = smoothed["hip"][idx]
    if not hip["observed"]:
        return None, None, [], None, "Hip landmark not observed."

    if bar_by_frame is not None:
        bar_entry = bar_by_frame.get(frame_num)
        if (
            bar_entry is None
            or not bar_entry.get("tracked")
            or bar_entry.get("x") is None
            or bar_entry.get("y") is None
        ):
            return None, "with_bar", [], None, "Bar not tracked at this frame."
        dx_fwd = _signed_horizontal(float(bar_entry["x"]), hip["x"], facing_direction)
        dy_up = hip["y"] - float(bar_entry["y"])
        angle = math.degrees(math.atan2(dy_up, dx_fwd))
        inputs, val_type = combine_point_types(
            ["bar_centre", "hip", "torso_line_with_bar"],
            point_types_cfg=point_types_cfg,
        )
        return angle, "with_bar", inputs, val_type, None

    shoulder = smoothed["shoulder"][idx]
    if not shoulder["observed"]:
        return None, None, [], None, "No bar given and shoulder landmark not observed."
    dx_fwd = _signed_horizontal(shoulder["x"], hip["x"], facing_direction)
    dy_up = hip["y"] - shoulder["y"]
    angle = math.degrees(math.atan2(dy_up, dx_fwd))
    inputs, val_type = combine_point_types(
        ["shoulder", "hip", "torso_line_without_bar"],
        point_types_cfg=point_types_cfg,
    )
    return angle, "without_bar", inputs, val_type, None


def _measure_c1_depth(
    bot_idx: int,
    bot_ref: dict[str, Any],
    smoothed: dict[str, list[dict[str, Any]]],
    femur_length: float,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C1 hip crease depth relative to estimated patella top at bottom_frame."""
    hip = smoothed["hip"][bot_idx]
    knee = smoothed["knee"][bot_idx]
    if not hip["observed"] or not knee["observed"]:
        return {
            "criterion_id": "C1",
            "value": None,
            "unit": criterion_spec["parameters"]["uncertainty_band"]["unit"],
            "inputs": [],
            "type": None,
            "frame": int(bot_ref["frame"]),
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Hip or knee landmark not observed at bottom_frame.",
        }

    patella_offset = float(criterion_spec["parameters"]["patella_offset"]["value"])
    patella_top_y = knee["y"] - patella_offset * femur_length
    value = (hip["y"] - patella_top_y) / femur_length
    inputs, val_type = combine_point_types(
        ["hip", "knee", "femur_length"], point_types_cfg=point_types_cfg
    )
    return {
        "criterion_id": "C1",
        "value": value,
        "unit": criterion_spec["parameters"]["uncertainty_band"]["unit"],
        "inputs": inputs,
        "type": val_type,
        "frame": int(bot_ref["frame"]),
        "timestamp": float(bot_ref["timestamp_s"]),
        "torso_line": None,
        "missing_reason": None,
    }


def _measure_c2_bar_over_midfoot(
    bot_idx: int,
    bot_ref: dict[str, Any],
    smoothed: dict[str, list[dict[str, Any]]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    bar_rep_passed: bool,
    foot_length: float,
    facing_direction: str,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C2 signed horizontal bar distance from midfoot at bottom_frame."""
    unit = criterion_spec["parameters"]["tolerance"]["unit"]
    bot_frame = int(bot_ref["frame"])
    if bar_by_frame is None:
        return {
            "criterion_id": "C2",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": bot_frame,
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "No bar coordinates were provided.",
        }

    bar_entry = bar_by_frame.get(bot_frame)
    heel = smoothed["heel"][bot_idx]
    toe = smoothed["toe"][bot_idx]
    if not bar_rep_passed or bar_entry is None or not bar_entry.get("tracked") or bar_entry.get("x") is None:
        return {
            "criterion_id": "C2",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": bot_frame,
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Bar not tracked for this rep.",
        }
    if not heel["observed"] or not toe["observed"]:
        return {
            "criterion_id": "C2",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": bot_frame,
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Heel or toe landmark not observed at bottom_frame.",
        }

    midfoot_x = 0.5 * (heel["x"] + toe["x"])
    dx = _signed_horizontal(float(bar_entry["x"]), midfoot_x, facing_direction)
    value = dx / foot_length
    inputs, val_type = combine_point_types(
        ["bar_centre", "heel", "toe", "foot_length"], point_types_cfg=point_types_cfg
    )
    return {
        "criterion_id": "C2",
        "value": value,
        "unit": unit,
        "inputs": inputs,
        "type": val_type,
        "frame": bot_frame,
        "timestamp": float(bot_ref["timestamp_s"]),
        "torso_line": None,
        "forward_of_midfoot": value > 0.0,
        "missing_reason": None,
    }


def _measure_c3_bar_path(
    rep_indices: list[int],
    frames: list[dict[str, Any]],
    bot_ref: dict[str, Any],
    smoothed: dict[str, list[dict[str, Any]]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    min_valid_frame_ratio: float,
    foot_length: float,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C3 horizontal bar range and max midfoot offset across the rep."""
    unit = criterion_spec["parameters"]["tolerance"]["unit"]
    bot_frame = int(bot_ref["frame"])
    if bar_by_frame is None:
        return {
            "criterion_id": "C3",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": bot_frame,
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "No bar coordinates were provided.",
        }

    tracked_entries: list[tuple[int, dict[str, Any]]] = []
    for idx in rep_indices:
        f_num = int(frames[idx]["frame"])
        bar_entry = bar_by_frame.get(f_num)
        if bar_entry is not None and bar_entry.get("tracked") and bar_entry.get("x") is not None:
            tracked_entries.append((idx, bar_entry))

    tracked_ratio = (len(tracked_entries) / len(rep_indices)) if rep_indices else 0.0
    if not tracked_entries or tracked_ratio < min_valid_frame_ratio:
        return {
            "criterion_id": "C3",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": bot_frame,
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Bar not tracked for min_valid_frame_ratio of the rep.",
        }

    xs = [float(b["x"]) for _, b in tracked_entries]
    value = (max(xs) - min(xs)) / foot_length
    midfoot_offsets = []
    for idx, b in tracked_entries:
        heel = smoothed["heel"][idx]
        toe = smoothed["toe"][idx]
        if heel["observed"] and toe["observed"]:
            midfoot_x = 0.5 * (heel["x"] + toe["x"])
            midfoot_offsets.append(abs(float(b["x"]) - midfoot_x) / foot_length)
    max_midfoot = max(midfoot_offsets) if midfoot_offsets else None

    inputs, val_type = combine_point_types(
        ["bar_centre", "foot_length"], point_types_cfg=point_types_cfg
    )
    return {
        "criterion_id": "C3",
        "value": value,
        "unit": unit,
        "inputs": inputs,
        "type": val_type,
        "frame": bot_frame,
        "timestamp": float(bot_ref["timestamp_s"]),
        "torso_line": None,
        "max_distance_from_midfoot": max_midfoot,
        "missing_reason": None,
    }


def _measure_c4_back_angle(
    bot_idx: int,
    bot_ref: dict[str, Any],
    smoothed: dict[str, list[dict[str, Any]]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    facing_direction: str,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C4 back_angle at bottom_frame using with_bar or without_bar torso_line."""
    unit = criterion_spec["parameters"]["target"]["unit"]
    bot_frame = int(bot_ref["frame"])
    angle, torso_line, inputs, val_type, reason = _torso_angle_at_index(
        bot_idx, bot_frame, smoothed, bar_by_frame, facing_direction, point_types_cfg
    )
    return {
        "criterion_id": "C4",
        "value": angle,
        "unit": unit,
        "inputs": inputs,
        "type": val_type,
        "frame": bot_frame,
        "timestamp": float(bot_ref["timestamp_s"]),
        "torso_line": torso_line,
        "missing_reason": reason,
    }


def _measure_c5_hip_drive(
    bot_idx: int,
    bot_ref: dict[str, Any],
    eea_idx: int,
    eea_ref: dict[str, Any],
    smoothed: dict[str, list[dict[str, Any]]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    facing_direction: str,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C5 change in back_angle from bottom_frame to end_of_early_ascent."""
    unit = criterion_spec["parameters"]["tolerance"]["unit"]
    bot_frame = int(bot_ref["frame"])
    eea_frame = int(eea_ref["frame"])
    ang_bot, line_bot, inputs_bot, type_bot, reason_bot = _torso_angle_at_index(
        bot_idx, bot_frame, smoothed, bar_by_frame, facing_direction, point_types_cfg
    )
    ang_eea, line_eea, _, _, reason_eea = _torso_angle_at_index(
        eea_idx, eea_frame, smoothed, bar_by_frame, facing_direction, point_types_cfg
    )
    if ang_bot is None or ang_eea is None:
        return {
            "criterion_id": "C5",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": eea_frame,
            "timestamp": float(eea_ref["timestamp_s"]),
            "torso_line": line_bot or line_eea,
            "missing_reason": reason_bot or reason_eea,
        }

    return {
        "criterion_id": "C5",
        "value": ang_eea - ang_bot,
        "unit": unit,
        "inputs": inputs_bot,
        "type": type_bot,
        "frame": eea_frame,
        "timestamp": float(eea_ref["timestamp_s"]),
        "torso_line": line_bot,
        "missing_reason": None,
    }


def _measure_c6_hips_up(
    bot_idx: int,
    eea_idx: int,
    eea_ref: dict[str, Any],
    smoothed: dict[str, list[dict[str, Any]]],
    foot_length: float,
    facing_direction: str,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C6 forward horizontal hip displacement during early_ascent."""
    unit = criterion_spec["parameters"]["tolerance"]["unit"]
    hip_bot = smoothed["hip"][bot_idx]
    hip_eea = smoothed["hip"][eea_idx]
    if not hip_bot["observed"] or not hip_eea["observed"]:
        return {
            "criterion_id": "C6",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": int(eea_ref["frame"]),
            "timestamp": float(eea_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Hip landmark not observed in early_ascent.",
        }

    dx = _signed_horizontal(hip_eea["x"], hip_bot["x"], facing_direction)
    inputs, val_type = combine_point_types(
        ["hip", "foot_length"], point_types_cfg=point_types_cfg
    )
    return {
        "criterion_id": "C6",
        "value": dx / foot_length,
        "unit": unit,
        "inputs": inputs,
        "type": val_type,
        "frame": int(eea_ref["frame"]),
        "timestamp": float(eea_ref["timestamp_s"]),
        "torso_line": None,
        "missing_reason": None,
    }


def _measure_c7_knees_toes(
    bot_idx: int,
    bot_ref: dict[str, Any],
    smoothed: dict[str, list[dict[str, Any]]],
    foot_length: float,
    facing_direction: str,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C7 horizontal distance from knee to toe landmark at bottom_frame."""
    unit = criterion_spec["parameters"]["max_forward"]["unit"]
    knee = smoothed["knee"][bot_idx]
    toe = smoothed["toe"][bot_idx]
    if not knee["observed"] or not toe["observed"]:
        return {
            "criterion_id": "C7",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": int(bot_ref["frame"]),
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Knee or toe landmark not observed at bottom_frame.",
        }

    dx = _signed_horizontal(knee["x"], toe["x"], facing_direction)
    inputs, val_type = combine_point_types(
        ["knee", "toe", "foot_length"], point_types_cfg=point_types_cfg
    )
    return {
        "criterion_id": "C7",
        "value": dx / foot_length,
        "unit": unit,
        "inputs": inputs,
        "type": val_type,
        "frame": int(bot_ref["frame"]),
        "timestamp": float(bot_ref["timestamp_s"]),
        "torso_line": None,
        "missing_reason": None,
    }


def _measure_c8_feet_flat(
    rep_indices: list[int],
    frames: list[dict[str, Any]],
    bot_ref: dict[str, Any],
    standing_heel_y: float | None,
    smoothed: dict[str, list[dict[str, Any]]],
    min_valid_frame_ratio: float,
    foot_length: float,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C8 maximum rise of the heel landmark above its standing position."""
    unit = criterion_spec["parameters"]["tolerance"]["unit"]
    if standing_heel_y is None:
        return {
            "criterion_id": "C8",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": int(bot_ref["frame"]),
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Heel landmark not observed during standing frames.",
        }

    obs_indices = [idx for idx in rep_indices if smoothed["heel"][idx]["observed"]]
    obs_ratio = (len(obs_indices) / len(rep_indices)) if rep_indices else 0.0
    if not obs_indices or obs_ratio < min_valid_frame_ratio:
        return {
            "criterion_id": "C8",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": int(bot_ref["frame"]),
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Heel landmark not observed for enough frames in the rep.",
        }

    best_idx = max(obs_indices, key=lambda idx: standing_heel_y - smoothed["heel"][idx]["y"])
    rise_px = standing_heel_y - smoothed["heel"][best_idx]["y"]
    inputs, val_type = combine_point_types(
        ["heel", "foot_length"], point_types_cfg=point_types_cfg
    )
    return {
        "criterion_id": "C8",
        "value": rise_px / foot_length,
        "unit": unit,
        "inputs": inputs,
        "type": val_type,
        "frame": int(frames[best_idx]["frame"]),
        "timestamp": float(frames[best_idx]["timestamp_s"]),
        "torso_line": None,
        "missing_reason": None,
    }


def _measure_c9_dwell(
    rep_indices: list[int],
    bot_idx: int,
    bot_ref: dict[str, Any],
    frames: list[dict[str, Any]],
    smoothed_hip_y: list[float],
    smoothed: dict[str, list[dict[str, Any]]],
    femur_length: float,
    dt: float,
    criterion_spec: dict[str, Any],
    point_types_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Compute C9 dwell time where hip stays within dwell_band of its lowest point."""
    unit = criterion_spec["parameters"]["max_dwell"]["unit"]
    if not smoothed["hip"][bot_idx]["observed"]:
        return {
            "criterion_id": "C9",
            "value": None,
            "unit": unit,
            "inputs": [],
            "type": None,
            "frame": int(bot_ref["frame"]),
            "timestamp": float(bot_ref["timestamp_s"]),
            "torso_line": None,
            "missing_reason": "Hip landmark not observed at bottom_frame.",
        }

    dwell_band = float(criterion_spec["parameters"]["dwell_band"]["value"])
    band_px = dwell_band * femur_length
    start_idx = rep_indices[0]
    end_idx = rep_indices[-1]
    lowest_y = max(smoothed_hip_y[idx] for idx in rep_indices)

    left_idx = bot_idx
    while left_idx > start_idx and (lowest_y - smoothed_hip_y[left_idx - 1]) <= band_px:
        left_idx -= 1
    right_idx = bot_idx
    while right_idx < end_idx and (lowest_y - smoothed_hip_y[right_idx + 1]) <= band_px:
        right_idx += 1

    dwell_s = (
        float(frames[right_idx]["timestamp_s"])
        - float(frames[left_idx]["timestamp_s"])
        + dt
    )
    inputs, val_type = combine_point_types(
        ["hip", "femur_length"], point_types_cfg=point_types_cfg
    )
    return {
        "criterion_id": "C9",
        "value": dwell_s,
        "unit": unit,
        "inputs": inputs,
        "type": val_type,
        "frame": int(bot_ref["frame"]),
        "timestamp": float(bot_ref["timestamp_s"]),
        "torso_line": None,
        "missing_reason": None,
    }


def compute_measurements(
    frames: list[dict[str, Any]],
    rep_analysis: dict[str, Any],
    bar_frames: list[dict[str, Any]] | None = None,
    bar_position: str = "not_sure",
    video_path: str | Path = "",
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> dict[str, Any]:
    """Check preconditions and compute all measurable criteria per rep from pose and bar data."""
    criteria_data = load_criteria(criteria_path)
    gp = criteria_data["global_parameters"]
    point_types_cfg = criteria_data["conventions"]["point_types"]
    criteria_map = _criterion_by_id(criteria_data)

    min_vis = float(gp["min_landmark_visibility"]["value"])
    min_ratio = float(gp["min_valid_frame_ratio"]["value"])
    smoothing_window_s = float(gp["smoothing_window"]["value"])
    landmark_parts = list(gp["required_landmarks"]) + list(gp["optional_landmarks"])

    preconditions = check_video_preconditions(
        frames, rep_analysis, bar_frames, bar_position, criteria_data
    )
    near_side = rep_analysis["near_side"]
    facing_direction = rep_analysis["facing_direction"]
    femur_length = float(rep_analysis["femur_length"]["value"])
    foot_length = float(rep_analysis["foot_length"]["value"])
    femur_type = str(point_types_cfg["points"]["femur_length"]["type"])
    foot_type = str(point_types_cfg["points"]["foot_length"]["type"])

    smoothed = smooth_near_landmarks(
        frames, near_side, landmark_parts, smoothing_window_s, min_vis
    )
    frame_to_idx = {int(f["frame"]): i for i, f in enumerate(frames)}
    bar_by_frame = (
        {int(b["frame"]): b for b in bar_frames} if bar_frames is not None else None
    )
    dt = _median_frame_dt(frames)
    smoothed_hip_y = rep_analysis["smoothed_hip_y"]["values"]

    standing_heels = [
        smoothed["heel"][frame_to_idx[f_num]]["y"]
        for f_num in rep_analysis["standing_frames"]
        if f_num in frame_to_idx and smoothed["heel"][frame_to_idx[f_num]]["observed"]
    ]
    standing_heel_y = float(np.median(standing_heels)) if standing_heels else None

    bar_check = next(c for c in preconditions["checks"] if c["id"] == "bar_tracked")
    bar_rep_map = {r["rep"]: r["passed"] for r in bar_check.get("per_rep", [])}

    rep_measurements: list[dict[str, Any]] = []
    for rep in rep_analysis["reps"]:
        rep_num = int(rep["rep"])
        sod_idx = frame_to_idx[int(rep["start_of_descent"]["frame"])]
        bot_ref = rep["bottom_frame"]
        bot_idx = frame_to_idx[int(bot_ref["frame"])]
        eea_ref = rep["end_of_early_ascent"]
        eea_idx = frame_to_idx[int(eea_ref["frame"])]
        lck_idx = frame_to_idx[int(rep["lockout"]["frame"])]
        rep_indices = list(range(sod_idx, lck_idx + 1))
        bar_rep_passed = bar_rep_map.get(rep_num, False)

        measures_by_id = {
            "C1": _measure_c1_depth(
                bot_idx, bot_ref, smoothed, femur_length, criteria_map["C1"], point_types_cfg
            ),
            "C2": _measure_c2_bar_over_midfoot(
                bot_idx,
                bot_ref,
                smoothed,
                bar_by_frame,
                bar_rep_passed,
                foot_length,
                facing_direction,
                criteria_map["C2"],
                point_types_cfg,
            ),
            "C3": _measure_c3_bar_path(
                rep_indices,
                frames,
                bot_ref,
                smoothed,
                bar_by_frame,
                min_ratio,
                foot_length,
                criteria_map["C3"],
                point_types_cfg,
            ),
            "C4": _measure_c4_back_angle(
                bot_idx,
                bot_ref,
                smoothed,
                bar_by_frame,
                facing_direction,
                criteria_map["C4"],
                point_types_cfg,
            ),
            "C5": _measure_c5_hip_drive(
                bot_idx,
                bot_ref,
                eea_idx,
                eea_ref,
                smoothed,
                bar_by_frame,
                facing_direction,
                criteria_map["C5"],
                point_types_cfg,
            ),
            "C6": _measure_c6_hips_up(
                bot_idx,
                eea_idx,
                eea_ref,
                smoothed,
                foot_length,
                facing_direction,
                criteria_map["C6"],
                point_types_cfg,
            ),
            "C7": _measure_c7_knees_toes(
                bot_idx,
                bot_ref,
                smoothed,
                foot_length,
                facing_direction,
                criteria_map["C7"],
                point_types_cfg,
            ),
            "C8": _measure_c8_feet_flat(
                rep_indices,
                frames,
                bot_ref,
                standing_heel_y,
                smoothed,
                min_ratio,
                foot_length,
                criteria_map["C8"],
                point_types_cfg,
            ),
            "C9": _measure_c9_dwell(
                rep_indices,
                bot_idx,
                bot_ref,
                frames,
                smoothed_hip_y,
                smoothed,
                femur_length,
                dt,
                criteria_map["C9"],
                point_types_cfg,
            ),
        }

        rep_measurements.append(
            {
                "rep": rep_num,
                "start_of_descent": rep["start_of_descent"],
                "bottom_frame": bot_ref,
                "end_of_early_ascent": eea_ref,
                "lockout": rep["lockout"],
                "measurements": measures_by_id,
            }
        )

    return {
        "skill_version": str(criteria_data["skill"]["version"]),
        "video": str(video_path),
        "precondition_results": preconditions,
        "near_side": near_side,
        "facing_direction": facing_direction,
        "femur_length": {
            "value": femur_length,
            "unit": rep_analysis["femur_length"]["unit"],
            "type": femur_type,
        },
        "foot_length": {
            "value": foot_length,
            "unit": rep_analysis["foot_length"]["unit"],
            "type": foot_type,
        },
        "bar_position": bar_position,
        "reps": rep_measurements,
    }
