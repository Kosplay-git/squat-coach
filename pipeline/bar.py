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
SNAP_MIN_RADIUS_FRACTION = 0.004
HOUGH_CANNY_HIGH = 100
HOUGH_ACCUM_THRESHOLD = 28
SNAP_MIN_CONTRAST = 15.0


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
        "bar_snap_radius": float(gp["bar_snap_radius"]["value"]),
        "bar_auto_search_radius": float(gp["bar_auto_search_radius"]["value"]),
    }


def _circle_brightness_contrast(
    gray_roi: np.ndarray, cx: float, cy: float, radius: float
) -> float:
    """Return mean intensity inside a candidate circle minus its surrounding ring."""
    height, width = gray_roi.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    dist2 = (xx - cx) ** 2 + (yy - cy) ** 2
    inner_mask = dist2 <= radius**2
    outer_pad = max(6.0, 0.5 * radius)
    outer_mask = (dist2 > (radius + 2.0) ** 2) & (dist2 <= (radius + outer_pad) ** 2)
    if not inner_mask.any() or not outer_mask.any():
        return 0.0
    return float(gray_roi[inner_mask].mean() - gray_roi[outer_mask].mean())


def snap_bar_start(
    frame0: np.ndarray,
    x: float,
    y: float,
    snap_radius_fraction: float,
    search_radius_px: float | None = None,
) -> tuple[float, float, bool]:
    """Search within search_radius_px (or snap_radius_fraction * width) of (x, y) for a bright circular bar end."""
    height, width = frame0.shape[:2]
    if x < 0 or x >= width or y < 0 or y >= height:
        raise ValueError(
            f"Initial bar point ({x}, {y}) is outside frame bounds ({width}x{height})."
        )
    snap_px = snap_radius_fraction * width
    effective_search_px = snap_px if search_radius_px is None else float(search_radius_px)
    if snap_px <= 0 or effective_search_px <= 0:
        return float(x), float(y), False

    pad = int(math.ceil(max(effective_search_px, snap_px) * 2.0))
    x1 = max(0, int(round(x - pad)))
    y1 = max(0, int(round(y - pad)))
    x2 = min(width, int(round(x + pad)) + 1)
    y2 = min(height, int(round(y + pad)) + 1)

    gray_roi = cv2.cvtColor(frame0[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray_roi, (5, 5), 1.5)
    min_radius = max(3, int(round(SNAP_MIN_RADIUS_FRACTION * width)))
    max_radius = max(min_radius + 2, int(round(snap_px)))

    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.0,
        minDist=max(8, min_radius * 2),
        param1=HOUGH_CANNY_HIGH,
        param2=HOUGH_ACCUM_THRESHOLD,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return float(x), float(y), False

    for cx, cy, radius in circles[0]:
        gx = x1 + float(cx)
        gy = y1 + float(cy)
        if math.hypot(gx - x, gy - y) > effective_search_px:
            continue
        contrast = _circle_brightness_contrast(
            gray_roi, float(cx), float(cy), float(radius)
        )
        if contrast >= SNAP_MIN_CONTRAST:
            return gx, gy, True

    return float(x), float(y), False


def suggest_bar_start(
    frame0: np.ndarray,
    shoulder_xy: tuple[float | None, float | None],
    femur_length: float,
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> tuple[tuple[float, float] | None, float]:
    """Suggest a bar end point on frame 0 around the near-side shoulder landmark."""
    params = load_bar_params(criteria_path)
    search_radius_px = params["bar_auto_search_radius"] * float(femur_length)
    sx, sy = shoulder_xy
    height, width = frame0.shape[:2]
    if sx is None or sy is None or sx < 0 or sx >= width or sy < 0 or sy >= height:
        return None, search_radius_px
    cand_x, cand_y, found = snap_bar_start(
        frame0,
        float(sx),
        float(sy),
        params["bar_snap_radius"],
        search_radius_px=search_radius_px,
    )
    if not found:
        return None, search_radius_px
    return (cand_x, cand_y), search_radius_px


def save_bar_suggestion_image(
    frame0: np.ndarray,
    shoulder_xy: tuple[float, float],
    suggested_xy: tuple[float, float],
    output_path: str | Path,
    search_radius_px: float | None = None,
) -> Path:
    """Save frame 0 with the suggested bar point and shoulder search area marked."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = frame0.copy()

    sx, sy = int(round(shoulder_xy[0])), int(round(shoulder_xy[1]))
    bx, by = int(round(suggested_xy[0])), int(round(suggested_xy[1]))
    if search_radius_px is not None and search_radius_px > 0:
        cv2.circle(
            annotated,
            (sx, sy),
            int(round(search_radius_px)),
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    cv2.circle(annotated, (bx, by), 9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(annotated, (bx, by), 7, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.drawMarker(
        annotated, (bx, by), (0, 255, 0), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA
    )
    _draw_outlined_label(
        annotated,
        f"Suggested: ({suggested_xy[0]:.1f}, {suggested_xy[1]:.1f})",
        (20, 40),
        (0, 255, 0),
    )

    if not cv2.imwrite(str(out_path), annotated):
        raise IOError(f"Failed to write bar suggestion image: {out_path}")
    return out_path


def _draw_outlined_label(
    image: np.ndarray,
    text: str,
    pos: tuple[int, int],
    color: tuple[int, int, int],
) -> None:
    """Draw outlined text label on an image."""
    cv2.putText(
        image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 4, cv2.LINE_AA
    )
    cv2.putText(
        image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA
    )


def save_bar_snap_image(
    frame0: np.ndarray,
    given_xy: tuple[float, float],
    refined_xy: tuple[float, float],
    output_path: str | Path,
    snap_radius_px: float | None = None,
) -> Path:
    """Save frame 0 with the given and refined bar points marked in different colours."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    annotated = frame0.copy()

    gx, gy = int(round(given_xy[0])), int(round(given_xy[1]))
    rx, ry = int(round(refined_xy[0])), int(round(refined_xy[1]))

    if snap_radius_px is not None and snap_radius_px > 0:
        cv2.circle(
            annotated,
            (gx, gy),
            int(round(snap_radius_px)),
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

    # Given tap in red, refined centre in green
    cv2.circle(annotated, (gx, gy), 9, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(annotated, (gx, gy), 7, (0, 0, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(
        annotated, (gx, gy), (0, 0, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA
    )

    cv2.circle(annotated, (rx, ry), 7, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(annotated, (rx, ry), 5, (0, 255, 0), -1, cv2.LINE_AA)

    _draw_outlined_label(
        annotated,
        f"Given: ({given_xy[0]:.1f}, {given_xy[1]:.1f})",
        (20, 40),
        (0, 0, 255),
    )
    _draw_outlined_label(
        annotated,
        f"Refined: ({refined_xy[0]:.1f}, {refined_xy[1]:.1f})",
        (20, 72),
        (0, 255, 0),
    )

    if not cv2.imwrite(str(out_path), annotated):
        raise IOError(f"Failed to write bar snap image: {out_path}")
    return out_path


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
    snap_output_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Track the bar end from frame 0 after snapping (x, y) to the bar end centre."""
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
        given_x, given_y = float(x), float(y)
        search_radius_px = params["bar_snap_radius"] * width
        snapped_x, snapped_y, found_circle = snap_bar_start(
            frame0, given_x, given_y, params["bar_snap_radius"]
        )
        if not found_circle:
            print(
                f"Warning: no clear circular bar end found within {search_radius_px:.1f} px "
                f"of ({given_x:.1f}, {given_y:.1f}); keeping given point."
            )
        print(
            f"Bar snap: given=({given_x:.1f}, {given_y:.1f}), "
            f"refined=({snapped_x:.1f}, {snapped_y:.1f})"
        )

        snap_path = (
            Path(snap_output_path)
            if snap_output_path is not None
            else PROJECT_ROOT / "outputs" / Path(video_path).stem / "bar_snap.png"
        )
        save_bar_snap_image(
            frame0,
            (given_x, given_y),
            (snapped_x, snapped_y),
            snap_path,
            snap_radius_px=search_radius_px,
        )

        half = _compute_patch_half_size(width, height, snapped_x, snapped_y)
        rx, ry = int(round(snapped_x)), int(round(snapped_y))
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
        below_hip0 = hip_y0 is not None and snapped_y > hip_y0
        low_conf0 = 1.0 < min_confidence
        tracked0 = not (low_conf0 or below_hip0)
        prev_xy: tuple[float, float] | None = (snapped_x, snapped_y)

        results: list[dict[str, Any]] = [
            {
                "frame": 0,
                "x": snapped_x,
                "y": snapped_y,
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
