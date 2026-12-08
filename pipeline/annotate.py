"""Render annotated squat assessment videos from measurements.json, pose.csv, and bar.csv."""

from __future__ import annotations

import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CRITERIA_PATH = PROJECT_ROOT / "skill" / "criteria.yaml"
LANDMARK_KEY_MAP = {"toe": "foot_index"}

# Display settings (not biomechanical thresholds)
MIN_OUTPUT_WIDTH = 1080
HOLD_DURATION_SECONDS = 1.5
LANDMARK_RADIUS_RATIO = 0.0065
HOLLOW_THICKNESS_RATIO = 0.0022
OUTLINE_THICKNESS_RATIO = 0.0018
SKELETON_THICKNESS_RATIO = 0.0028
MIDFOOT_THICKNESS_RATIO = 0.0015
BAR_TRAIL_THICKNESS_RATIO = 0.0028
TORSO_DASH_LEN_RATIO = 0.014
TORSO_GAP_LEN_RATIO = 0.009
BANNER_FONT_RATIO = 0.00072
FOOTER_FONT_RATIO = 0.00050
PANEL_FONT_RATIO = 0.00044
TEXT_THICKNESS_RATIO = 0.0016

COLOR_OBSERVED = (80, 220, 80)
COLOR_ESTIMATED = (0, 175, 255)
COLOR_BAR = (0, 240, 255)
COLOR_SKELETON = (240, 240, 240)
COLOR_MIDFOOT = (255, 210, 90)
COLOR_DARK_OUTLINE = (20, 20, 20)
COLOR_BANNER_BG = (18, 18, 22)
COLOR_WHITE = (255, 255, 255)
COLOR_MUTED = (195, 195, 200)
COLOR_MEETS = (90, 225, 110)
COLOR_FAILS = (85, 95, 255)
COLOR_CANNOT = (185, 185, 190)

FOOTER_NOTE = "C10 to C15 cannot be assessed from a side view."
VERDICT_LABELS = {
    "meets_standard": "Meets",
    "does_not_meet_standard": "Does not meet",
    "cannot_assess": "Cannot assess",
}


def load_annotation_config(criteria_path: str | Path = DEFAULT_CRITERIA_PATH) -> dict[str, Any]:
    """Load point_types and min_landmark_visibility from skill/criteria.yaml at runtime."""
    with Path(criteria_path).open("r", encoding="utf-8") as f:
        criteria = yaml.safe_load(f)
    pt = criteria["conventions"]["point_types"]
    return {
        "observed_label": str(pt["observed_label"]),
        "estimated_label": str(pt["estimated_label"]),
        "point_types": {k: str(v["type"]) for k, v in pt["points"].items()},
        "min_landmark_visibility": float(
            criteria["global_parameters"]["min_landmark_visibility"]["value"]
        ),
    }


def load_measurements(json_path: str | Path) -> dict[str, Any]:
    """Load precomputed assessment measurements and verdicts from measurements.json."""
    with Path(json_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def _parse_optional_float(raw: str | None) -> float | None:
    """Parse a CSV string to float or return None if empty."""
    if raw is None or raw.strip() == "":
        return None
    return float(raw)


def _pose_csv_prefix(near_side: str, part: str) -> str:
    """Map a near-side criteria part name to its pose.csv column prefix."""
    return f"{near_side}_{LANDMARK_KEY_MAP.get(part, part)}"


def load_pose_csv(csv_path: str | Path, near_side: str) -> dict[int, dict[str, Any]]:
    """Load raw near-side pose landmarks per frame from pose.csv."""
    parts = ("shoulder", "hip", "knee", "ankle", "heel", "toe")
    pose_by_frame: dict[int, dict[str, Any]] = {}
    with Path(csv_path).open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frame_idx = int(row["frame"])
            landmarks: dict[str, dict[str, Any]] = {}
            for part in parts:
                prefix = _pose_csv_prefix(near_side, part)
                landmarks[part] = {
                    "x": _parse_optional_float(row.get(f"{prefix}_x")),
                    "y": _parse_optional_float(row.get(f"{prefix}_y")),
                    "visibility": float(row.get(f"{prefix}_visibility") or 0.0),
                }
            pose_by_frame[frame_idx] = {
                "frame": frame_idx,
                "timestamp_s": float(row["timestamp_s"]),
                "landmarks": landmarks,
            }
    return pose_by_frame


def load_bar_csv(csv_path: str | Path) -> dict[int, dict[str, Any]] | None:
    """Load raw tracked bar positions per frame from bar.csv if the file exists."""
    path = Path(csv_path)
    if not path.exists():
        return None
    bar_by_frame: dict[int, dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            frame_idx = int(row["frame"])
            bar_by_frame[frame_idx] = {
                "frame": frame_idx,
                "x": _parse_optional_float(row.get("bar_x")),
                "y": _parse_optional_float(row.get("bar_y")),
                "confidence": float(row.get("confidence") or 0.0),
                "tracked": str(row.get("tracked", "")).strip().lower() == "true",
            }
    return bar_by_frame


def build_frame_phase_map(
    reps: list[dict[str, Any]], total_frames: int
) -> dict[int, tuple[int | None, str]]:
    """Map every frame index to (rep_number or None, phase name) from measurements.json."""
    phase_map: dict[int, tuple[int | None, str]] = {
        f: (None, "standing") for f in range(total_frames)
    }
    for rep in reps:
        rep_num = int(rep["rep"])
        sod = int(rep["start_of_descent"]["frame"])
        bot = int(rep["bottom_frame"]["frame"])
        lck = int(rep["lockout"]["frame"])
        for f in range(max(0, sod), min(total_frames, bot)):
            phase_map[f] = (rep_num, "descent")
        if 0 <= bot < total_frames:
            phase_map[bot] = (rep_num, "bottom")
        for f in range(max(0, bot + 1), min(total_frames, lck)):
            phase_map[f] = (rep_num, "ascent")
    return phase_map


def _is_usable_point(point: dict[str, Any] | None, min_visibility: float) -> bool:
    """Return True when a landmark has coordinates and meets min_landmark_visibility."""
    return (
        point is not None
        and point.get("x") is not None
        and point.get("y") is not None
        and float(point.get("visibility", 0.0)) >= min_visibility
    )


def _is_bar_tracked(bar_entry: dict[str, Any] | None) -> bool:
    """Return True when a bar entry is tracked with valid pixel coordinates."""
    return (
        bar_entry is not None
        and bool(bar_entry.get("tracked"))
        and bar_entry.get("x") is not None
        and bar_entry.get("y") is not None
    )


def _scale_px(frame_width: int, ratio: float, minimum: int = 1) -> int:
    """Scale a pixel dimension proportionally to frame width with a lower bound."""
    return max(minimum, int(round(frame_width * ratio)))


def _draw_dashed_line(
    image: np.ndarray,
    pt1: tuple[float, float],
    pt2: tuple[float, float],
    color: tuple[int, int, int],
    thickness: int,
    dash_len: int,
    gap_len: int,
) -> None:
    """Draw a dashed line segment between two floating-point pixel coordinates."""
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    length = math.hypot(dx, dy)
    if length < 1.0:
        return
    ux, uy = dx / length, dy / length
    step = max(2, dash_len + gap_len)
    pos = 0.0
    while pos < length:
        end_pos = min(length, pos + dash_len)
        p_start = (int(round(pt1[0] + ux * pos)), int(round(pt1[1] + uy * pos)))
        p_end = (int(round(pt1[0] + ux * end_pos)), int(round(pt1[1] + uy * end_pos)))
        cv2.line(image, p_start, p_end, color, thickness, cv2.LINE_AA)
        pos += step


def _draw_point_marker(
    image: np.ndarray,
    x: float,
    y: float,
    is_observed: bool,
    frame_width: int,
    fill_color: tuple[int, int, int],
) -> None:
    """Draw a solid circle for observed points or a hollow circle for estimated points."""
    center = (int(round(x)), int(round(y)))
    radius = _scale_px(frame_width, LANDMARK_RADIUS_RATIO, minimum=4)
    outline_t = _scale_px(frame_width, OUTLINE_THICKNESS_RATIO, minimum=1)
    if is_observed:
        cv2.circle(image, center, radius + outline_t, COLOR_DARK_OUTLINE, -1, cv2.LINE_AA)
        cv2.circle(image, center, radius, fill_color, -1, cv2.LINE_AA)
    else:
        ring_t = _scale_px(frame_width, HOLLOW_THICKNESS_RATIO, minimum=2)
        cv2.circle(image, center, radius + 1, COLOR_DARK_OUTLINE, ring_t + 2, cv2.LINE_AA)
        cv2.circle(image, center, radius + 1, fill_color, ring_t, cv2.LINE_AA)


def _draw_bar_trail(
    image: np.ndarray,
    bar_by_frame: dict[int, dict[str, Any]],
    current_frame: int,
    frame_width: int,
) -> None:
    """Draw tracked bar positions up to current_frame as polylines, gapping untracked frames."""
    thickness = _scale_px(frame_width, BAR_TRAIL_THICKNESS_RATIO, minimum=2)
    segment: list[list[int]] = []
    for f in range(current_frame + 1):
        entry = bar_by_frame.get(f)
        if _is_bar_tracked(entry):
            segment.append([int(round(entry["x"])), int(round(entry["y"]))])
        else:
            if len(segment) >= 2:
                pts = np.array(segment, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(image, [pts], False, COLOR_BAR, thickness, cv2.LINE_AA)
            segment = []
    if len(segment) >= 2:
        pts = np.array(segment, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(image, [pts], False, COLOR_BAR, thickness, cv2.LINE_AA)


def _draw_skeleton_and_guides(
    image: np.ndarray,
    frame_idx: int,
    pose_entry: dict[str, Any] | None,
    bar_by_frame: dict[int, dict[str, Any]] | None,
    config: dict[str, Any],
    top_limit_y: int,
) -> None:
    """Draw near-side landmarks, limb lines, midfoot line, dashed torso line, and bar trail."""
    height, width = image.shape[:2]
    min_vis = config["min_landmark_visibility"]
    point_types = config["point_types"]
    obs_label = config["observed_label"]

    if bar_by_frame is not None:
        _draw_bar_trail(image, bar_by_frame, frame_idx, width)

    if pose_entry is None:
        return
    landmarks = pose_entry["landmarks"]
    usable = {p: _is_usable_point(landmarks[p], min_vis) for p in landmarks}

    if usable["heel"] and usable["toe"]:
        mid_x = 0.5 * (landmarks["heel"]["x"] + landmarks["toe"]["x"])
        mid_y = 0.5 * (landmarks["heel"]["y"] + landmarks["toe"]["y"])
        mid_xi = int(round(mid_x))
        mid_yi = max(top_limit_y, min(height - 1, int(round(mid_y))))
        mid_t = _scale_px(width, MIDFOOT_THICKNESS_RATIO, minimum=1)
        cv2.line(image, (mid_xi, mid_yi), (mid_xi, top_limit_y), COLOR_MIDFOOT, mid_t, cv2.LINE_AA)

    limb_t = _scale_px(width, SKELETON_THICKNESS_RATIO, minimum=2)
    for start_p, end_p in (("hip", "knee"), ("knee", "ankle"), ("heel", "toe")):
        if usable[start_p] and usable[end_p]:
            p1 = (int(round(landmarks[start_p]["x"])), int(round(landmarks[start_p]["y"])))
            p2 = (int(round(landmarks[end_p]["x"])), int(round(landmarks[end_p]["y"])))
            cv2.line(image, p1, p2, COLOR_SKELETON, limb_t, cv2.LINE_AA)

    bar_entry = bar_by_frame.get(frame_idx) if bar_by_frame is not None else None
    dash_len = _scale_px(width, TORSO_DASH_LEN_RATIO, minimum=6)
    gap_len = _scale_px(width, TORSO_GAP_LEN_RATIO, minimum=4)
    if usable["hip"]:
        hip_pt = (landmarks["hip"]["x"], landmarks["hip"]["y"])
        if bar_by_frame is not None:
            if _is_bar_tracked(bar_entry):
                bar_pt = (float(bar_entry["x"]), float(bar_entry["y"]))
                _draw_dashed_line(image, bar_pt, hip_pt, COLOR_ESTIMATED, limb_t, dash_len, gap_len)
        elif usable["shoulder"]:
            sh_pt = (landmarks["shoulder"]["x"], landmarks["shoulder"]["y"])
            _draw_dashed_line(image, sh_pt, hip_pt, COLOR_ESTIMATED, limb_t, dash_len, gap_len)

    for part in ("hip", "knee", "ankle", "heel", "toe", "shoulder"):
        if not usable[part]:
            continue
        is_obs = point_types.get(part) == obs_label
        color = COLOR_OBSERVED if is_obs else COLOR_ESTIMATED
        _draw_point_marker(image, landmarks[part]["x"], landmarks[part]["y"], is_obs, width, color)

    if _is_bar_tracked(bar_entry):
        bar_obs = point_types.get("bar_centre") == obs_label
        _draw_point_marker(image, float(bar_entry["x"]), float(bar_entry["y"]), bar_obs, width, COLOR_BAR)


def _blend_rect(
    image: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    """Alpha-blend a filled rectangle onto image in place."""
    h, w = image.shape[:2]
    cx1, cy1 = max(0, x1), max(0, y1)
    cx2, cy2 = min(w, x2), min(h, y2)
    if cx2 <= cx1 or cy2 <= cy1:
        return
    roi = image[cy1:cy2, cx1:cx2]
    overlay = np.full_like(roi, color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0.0, dst=roi)


def _fit_font_scale(
    text: str,
    target_scale: float,
    thickness: int,
    max_width: int,
) -> float:
    """Shrink font scale if needed so text fits inside max_width."""
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, target_scale, thickness)
    if tw <= max_width or tw == 0:
        return target_scale
    return target_scale * (max_width / tw)


def _draw_top_banner(
    image: np.ndarray,
    rep_num: int | None,
    phase: str,
    frame_idx: int,
    timestamp_s: float,
) -> int:
    """Draw the top status banner and return its bottom y pixel coordinate."""
    _, width = image.shape[:2]
    pad_x = _scale_px(width, 0.02, minimum=10)
    pad_y = _scale_px(width, 0.015, minimum=8)
    thickness = _scale_px(width, TEXT_THICKNESS_RATIO, minimum=1)
    rep_label = f"Rep {rep_num}" if rep_num is not None else "Rep -"
    text = f"{rep_label}  |  {phase}  |  Frame {frame_idx}  |  {timestamp_s:.2f}s"
    scale = _fit_font_scale(text, width * BANNER_FONT_RATIO, thickness, width - 2 * pad_x)
    (_, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    banner_h = th + baseline + 2 * pad_y
    _blend_rect(image, 0, 0, width, banner_h, COLOR_BANNER_BG, 0.75)
    cv2.putText(
        image,
        text,
        (pad_x, pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        COLOR_WHITE,
        thickness,
        cv2.LINE_AA,
    )
    return banner_h


def _draw_footer(image: np.ndarray, skill_version: str) -> None:
    """Draw the bottom footer with skill version and side-view assessment note."""
    height, width = image.shape[:2]
    pad_x = _scale_px(width, 0.02, minimum=10)
    pad_y = _scale_px(width, 0.013, minimum=7)
    thickness = _scale_px(width, TEXT_THICKNESS_RATIO, minimum=1)
    text = f"Skill v{skill_version}  |  {FOOTER_NOTE}"
    scale = _fit_font_scale(text, width * FOOTER_FONT_RATIO, thickness, width - 2 * pad_x)
    (_, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    footer_h = th + baseline + 2 * pad_y
    y_top = height - footer_h
    _blend_rect(image, 0, y_top, width, height, COLOR_BANNER_BG, 0.75)
    cv2.putText(
        image,
        text,
        (pad_x, y_top + pad_y + th),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        COLOR_MUTED,
        thickness,
        cv2.LINE_AA,
    )


def _format_criterion_row(record: dict[str, Any]) -> dict[str, str]:
    """Format one criterion entry strictly from measurements.json fields."""
    cid = str(record["criterion_id"])
    cname = str(record["criterion_name"])
    verdict = str(record["verdict"])
    verdict_label = VERDICT_LABELS.get(verdict, verdict)
    borderline = "*" if record.get("borderline") else ""
    val = record.get("value")
    unit = record.get("unit")
    if val is not None:
        val_text = f"{float(val):.2f} {unit}" if unit else f"{float(val):.2f}"
    else:
        val_text = "-"
    est_text = "est." if record.get("type") == "estimated" else ""
    return {
        "name": f"{cid} {cname}",
        "value": val_text,
        "verdict": f"{verdict_label}{borderline}",
        "est": est_text,
        "raw_verdict": verdict,
    }


def _verdict_color(verdict: str) -> tuple[int, int, int]:
    """Choose display color for a criterion verdict."""
    if verdict == "meets_standard":
        return COLOR_MEETS
    if verdict == "does_not_meet_standard":
        return COLOR_FAILS
    return COLOR_CANNOT


def _draw_bottom_panel(
    image: np.ndarray,
    rep_record: dict[str, Any],
    top_banner_y: int,
) -> None:
    """Draw the C1 to C9 criteria panel on a rep's bottom frame."""
    height, width = image.shape[:2]
    target_ids = {f"C{i}" for i in range(1, 10)}
    rows = [
        _format_criterion_row(c)
        for c in rep_record["criteria"]
        if str(c["criterion_id"]) in target_ids
    ]
    bot = rep_record["bottom_frame"]
    header = f"Rep {rep_record['rep']} Bottom  (Frame {bot['frame']}, {float(bot['timestamp_s']):.2f}s)"

    margin_x = _scale_px(width, 0.02, minimum=8)
    pad_x = _scale_px(width, 0.015, minimum=8)
    pad_y = _scale_px(width, 0.012, minimum=6)
    col_gap = _scale_px(width, 0.018, minimum=8)
    thickness = max(1, _scale_px(width, TEXT_THICKNESS_RATIO * 0.85, minimum=1))
    scale = width * PANEL_FONT_RATIO

    usable_w = width - 2 * margin_x - 2 * pad_x
    col_keys = ("name", "value", "verdict", "est")
    max_col_w = [
        max(
            cv2.getTextSize(r[k], cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
            for r in rows
        )
        for k in col_keys
    ]
    total_w = sum(max_col_w) + col_gap * (len(col_keys) - 1)
    header_w = cv2.getTextSize(header, cv2.FONT_HERSHEY_SIMPLEX, scale * 1.08, thickness)[0][0]
    needed_w = max(total_w, header_w)
    if needed_w > usable_w and needed_w > 0:
        ratio = usable_w / needed_w
        scale *= ratio
        max_col_w = [int(math.ceil(w * ratio)) for w in max_col_w]

    (_, line_h), baseline = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    row_step = line_h + baseline + _scale_px(width, 0.008, minimum=4)
    header_step = int(round(row_step * 1.25))
    panel_h = 2 * pad_y + header_step + len(rows) * row_step
    y1 = top_banner_y + _scale_px(width, 0.012, minimum=6)
    y2 = min(height - 10, y1 + panel_h)
    _blend_rect(image, margin_x, y1, width - margin_x, y2, COLOR_BANNER_BG, 0.82)

    cur_y = y1 + pad_y + line_h
    cv2.putText(
        image,
        header,
        (margin_x + pad_x, cur_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale * 1.08,
        COLOR_BAR,
        thickness,
        cv2.LINE_AA,
    )
    cur_y += header_step

    x_name = margin_x + pad_x
    x_val = x_name + max_col_w[0] + col_gap
    x_verdict = x_val + max_col_w[1] + col_gap
    x_est = x_verdict + max_col_w[2] + col_gap

    for r in rows:
        cv2.putText(image, r["name"], (x_name, cur_y), cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_WHITE, thickness, cv2.LINE_AA)
        cv2.putText(image, r["value"], (x_val, cur_y), cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_WHITE, thickness, cv2.LINE_AA)
        cv2.putText(
            image,
            r["verdict"],
            (x_verdict, cur_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            _verdict_color(r["raw_verdict"]),
            thickness,
            cv2.LINE_AA,
        )
        if r["est"]:
            cv2.putText(image, r["est"], (x_est, cur_y), cv2.FONT_HERSHEY_SIMPLEX, scale, COLOR_ESTIMATED, thickness, cv2.LINE_AA)
        cur_y += row_step


def _start_ffmpeg_writer(
    output_path: Path, width: int, height: int, fps: float
) -> subprocess.Popen[bytes]:
    """Start an ffmpeg subprocess encoding raw BGR frames to H.264 MP4 without audio."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:.6f}",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    return subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _extract_first_rep_bottom_points(
    reps: list[dict[str, Any]],
    pose_by_frame: dict[int, dict[str, Any]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    min_visibility: float,
) -> dict[str, Any] | None:
    """Collect the drawn raw pixel positions at the first rep's bottom frame."""
    if not reps:
        return None
    first_rep = reps[0]
    bot_frame = int(first_rep["bottom_frame"]["frame"])
    pose_entry = pose_by_frame.get(bot_frame)
    landmarks = pose_entry["landmarks"] if pose_entry is not None else {}

    def _pt(name: str) -> tuple[float, float] | None:
        lm = landmarks.get(name)
        if _is_usable_point(lm, min_visibility):
            return (float(lm["x"]), float(lm["y"]))
        return None

    hip_xy = _pt("hip")
    knee_xy = _pt("knee")
    heel_xy = _pt("heel")
    toe_xy = _pt("toe")
    midfoot_x = (
        0.5 * (heel_xy[0] + toe_xy[0])
        if heel_xy is not None and toe_xy is not None
        else None
    )

    bar_xy: tuple[float, float] | None = None
    bar_status = "no_bar_given"
    if bar_by_frame is not None:
        b = bar_by_frame.get(bot_frame)
        if _is_bar_tracked(b):
            bar_xy = (float(b["x"]), float(b["y"]))
            bar_status = "tracked"
        else:
            bar_status = "not_tracked"

    return {
        "rep": int(first_rep["rep"]),
        "frame": bot_frame,
        "coordinate_type": "raw",
        "bar": bar_xy,
        "bar_status": bar_status,
        "hip": hip_xy,
        "knee": knee_xy,
        "midfoot_x": midfoot_x,
    }


def _scale_drawing_coords(
    pose_by_frame: dict[int, dict[str, Any]],
    bar_by_frame: dict[int, dict[str, Any]] | None,
    scale: float,
) -> tuple[dict[int, dict[str, Any]], dict[int, dict[str, Any]] | None]:
    """Return copies of pose and bar dictionaries with pixel coordinates scaled by scale."""
    if scale == 1.0:
        return pose_by_frame, bar_by_frame
    scaled_pose: dict[int, dict[str, Any]] = {}
    for f_idx, entry in pose_by_frame.items():
        new_lms = {
            part: {
                **lm,
                "x": (float(lm["x"]) * scale) if lm["x"] is not None else None,
                "y": (float(lm["y"]) * scale) if lm["y"] is not None else None,
            }
            for part, lm in entry["landmarks"].items()
        }
        scaled_pose[f_idx] = {**entry, "landmarks": new_lms}

    scaled_bar: dict[int, dict[str, Any]] | None = None
    if bar_by_frame is not None:
        scaled_bar = {
            f_idx: {
                **b,
                "x": (float(b["x"]) * scale) if b["x"] is not None else None,
                "y": (float(b["y"]) * scale) if b["y"] is not None else None,
            }
            for f_idx, b in bar_by_frame.items()
        }
    return scaled_pose, scaled_bar


def annotate_video(
    video_path: str | Path,
    measurements_path: str | Path,
    pose_csv_path: str | Path,
    output_path: str | Path,
    bar_csv_path: str | Path | None = None,
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> dict[str, Any]:
    """Render annotated.mp4 from precomputed measurements, pose.csv, and optional bar.csv."""
    video_file = Path(video_path)
    out_file = Path(output_path)
    config = load_annotation_config(criteria_path)
    measurements = load_measurements(measurements_path)
    near_side = str(measurements["near_side"])
    skill_version = str(measurements["skill_version"])
    reps = list(measurements.get("reps", []))

    pose_by_frame = load_pose_csv(pose_csv_path, near_side)
    bar_by_frame = load_bar_csv(bar_csv_path) if bar_csv_path is not None else None
    bottom_rep_map = {int(r["bottom_frame"]["frame"]): r for r in reps}

    cap = cv2.VideoCapture(str(video_file))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_file}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    fps = fps if fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < MIN_OUTPUT_WIDTH:
        scale_factor = float(MIN_OUTPUT_WIDTH) / float(width)
        draw_width = MIN_OUTPUT_WIDTH
        draw_height = max(2, int(round((height * scale_factor) / 2.0)) * 2)
    else:
        scale_factor = 1.0
        draw_width = width
        draw_height = height
    draw_pose, draw_bar = _scale_drawing_coords(pose_by_frame, bar_by_frame, scale_factor)

    total_est = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), len(pose_by_frame))
    phase_map = build_frame_phase_map(reps, total_est + 100)
    hold_frames = max(1, int(round(HOLD_DURATION_SECONDS * fps)))

    proc = _start_ffmpeg_writer(out_file, draw_width, draw_height, fps)
    if proc.stdin is None:
        cap.release()
        raise RuntimeError("Failed to open ffmpeg stdin pipe.")

    input_count = 0
    output_count = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if scale_factor != 1.0:
                frame = cv2.resize(
                    frame, (draw_width, draw_height), interpolation=cv2.INTER_LINEAR
                )
            pose_entry = draw_pose.get(input_count)
            timestamp_s = (
                float(pose_entry["timestamp_s"])
                if pose_entry is not None
                else input_count / fps
            )
            rep_num, phase = phase_map.get(input_count, (None, "standing"))
            top_y = _draw_top_banner(frame, rep_num, phase, input_count, timestamp_s)
            _draw_skeleton_and_guides(
                frame, input_count, pose_entry, draw_bar, config, top_y
            )
            _draw_footer(frame, skill_version)

            if input_count in bottom_rep_map:
                _draw_bottom_panel(frame, bottom_rep_map[input_count], top_y)
                repeat = hold_frames
            else:
                repeat = 1

            raw_bytes = frame.tobytes()
            for _ in range(repeat):
                proc.stdin.write(raw_bytes)
                output_count += 1
            input_count += 1

        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        ret = proc.wait()
        if ret != 0:
            err_msg = stderr_bytes.decode("utf-8", errors="replace")
            raise RuntimeError(f"ffmpeg failed with exit code {ret}:\n{err_msg}")
    finally:
        cap.release()
        if proc.poll() is None:
            proc.kill()

    return {
        "output_path": str(out_file),
        "input_frame_count": input_count,
        "output_frame_count": output_count,
        "fps": fps,
        "duration_s": output_count / fps if fps > 0 else 0.0,
        "first_rep_bottom": _extract_first_rep_bottom_points(
            reps, pose_by_frame, bar_by_frame, config["min_landmark_visibility"]
        ),
    }
