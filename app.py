"""Streamlit web app for side-view squat assessment using the existing pipeline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

from pipeline.annotate import VERDICT_LABELS, annotate_video
from pipeline.bar import (
    load_bar_params,
    save_bar_snap_image,
    save_bar_suggestion_image,
    snap_bar_start,
    suggest_bar_start,
    track_bar,
)
from pipeline.measures import compute_measurements, load_criteria
from pipeline.pose import extract_pose
from pipeline.reps import DEFAULT_CRITERIA_PATH, analyze_reps
from pipeline.rules import evaluate_rules
from scripts.pose_check import save_bar_csv, save_pose_csv

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
UPLOADS_DIR = OUTPUT_ROOT / "uploads"

BAR_POSITION_LABELS = {
    "Low bar": "low",
    "High bar": "high",
    "Not sure": "not_sure",
}
BAR_POSITION_OPTIONS = list(BAR_POSITION_LABELS.keys())
DEFAULT_BAR_POSITION_INDEX = BAR_POSITION_OPTIONS.index("Not sure")

BARBELL_OPTIONS = ["Yes", "No (bodyweight or other)"]
NO_BAR_INFO_TEXT = (
    "Running with no bar. Bar path and balance will not be assessed, "
    "and torso angle will use the shoulder landmark. "
    "The reference document describes the barbell squat. Back angle is judged against that standard."
)

MEETS_FEEDBACK_LABEL = "No change needed on this criterion."
BORDERLINE_NOTE_TEXT = (
    "This result is within measurement noise of the threshold. Treat it as uncertain."
)
CHECK_YOURSELF_LABEL = "Check this yourself:"


def format_verdict_label(record: dict[str, Any]) -> str:
    """Format a criterion verdict for display, keeping the borderline asterisk."""
    raw = str(record["verdict"])
    label = VERDICT_LABELS.get(raw, raw)
    return f"{label}*" if record.get("borderline") else label


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys once."""
    defaults: dict[str, Any] = {
        "upload_id": None,
        "video_path": None,
        "video_meta": None,
        "upload_error": None,
        "pose_frames": None,
        "rep_analysis": None,
        "suggestion_computed": False,
        "suggested_xy": None,
        "suggestion_png_path": None,
        "bar_mode": None,
        "tap_attempt": 0,
        "last_tap_unix_time": None,
        "given_xy": None,
        "refined_xy": None,
        "found_circle": False,
        "snap_png_path": None,
        "confirmed_bar_xy": None,
        "analysis_result": None,
        "analysis_error": None,
        "annotated_video_path": None,
        "measurements_json_path": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _reset_for_new_upload(upload_id: str) -> None:
    """Reset bar selection and analysis outputs when a new video is uploaded."""
    st.session_state.upload_id = upload_id
    st.session_state.video_path = None
    st.session_state.video_meta = None
    st.session_state.upload_error = None
    st.session_state.pose_frames = None
    st.session_state.rep_analysis = None
    st.session_state.suggestion_computed = False
    st.session_state.suggested_xy = None
    st.session_state.suggestion_png_path = None
    st.session_state.bar_mode = None
    st.session_state.tap_attempt = 0
    st.session_state.last_tap_unix_time = None
    st.session_state.given_xy = None
    st.session_state.refined_xy = None
    st.session_state.found_circle = False
    st.session_state.snap_png_path = None
    st.session_state.confirmed_bar_xy = None
    st.session_state.analysis_result = None
    st.session_state.analysis_error = None
    st.session_state.annotated_video_path = None
    st.session_state.measurements_json_path = None


def validate_upload_basics(
    filename: str, size_bytes: int, video_limits: dict[str, Any]
) -> str | None:
    """Check uploaded file extension and size against video_limits in criteria.yaml."""
    allowed = [str(ext).lower().lstrip(".") for ext in video_limits["formats"]]
    ext = Path(filename).suffix.lower().lstrip(".")
    if ext not in allowed:
        return (
            f"Unsupported format '.{ext or 'unknown'}'. "
            f"Allowed formats: {', '.join(allowed)}."
        )
    max_mb = float(video_limits["max_file_mb"])
    file_mb = size_bytes / (1024.0 * 1024.0)
    if file_mb > max_mb:
        return (
            f"File size ({file_mb:.2f} MB) exceeds the {max_mb:.0f} MB limit."
        )
    return None


def probe_video(video_path: Path) -> dict[str, Any]:
    """Read resolution, fps, duration, and frame 0 from a video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path.name}")
    try:
        ok, frame0 = cap.read()
        if not ok or frame0 is None:
            raise ValueError(f"Could not read frame 0 from video: {video_path.name}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if fps > 0 and frame_count > 0:
            duration_s = frame_count / fps
        else:
            count = 1
            last_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            while True:
                ok_next, _ = cap.read()
                if not ok_next:
                    break
                count += 1
                pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if pos_ms > last_ms:
                    last_ms = pos_ms
            duration_s = (last_ms / 1000.0) if last_ms > 0 else (count / fps if fps > 0 else 0.0)
        height, width = frame0.shape[:2]
        return {
            "width": width,
            "height": height,
            "fps": fps,
            "frame_count": frame_count,
            "duration_s": float(duration_s),
            "frame0_bgr": frame0,
        }
    finally:
        cap.release()


def validate_video_duration(
    duration_s: float, video_limits: dict[str, Any]
) -> str | None:
    """Check video duration against max_duration_seconds in criteria.yaml."""
    max_s = float(video_limits["max_duration_seconds"])
    if duration_s > max_s:
        return (
            f"Video duration ({duration_s:.1f} s) exceeds the "
            f"{max_s:.0f} s limit."
        )
    return None


def save_uploaded_video(uploaded_bytes: bytes, filename: str) -> Path:
    """Save uploaded video bytes under outputs/uploads/ and return the file path."""
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    dest = UPLOADS_DIR / safe_name
    dest.write_bytes(uploaded_bytes)
    return dest


def display_to_original_xy(
    tap_x: float,
    tap_y: float,
    disp_w: float,
    disp_h: float,
    orig_w: int,
    orig_h: int,
) -> tuple[float, float]:
    """Convert display coordinates to clamped original frame pixel coordinates."""
    if disp_w <= 0 or disp_h <= 0:
        raise ValueError("Invalid display image dimensions from coordinate picker.")
    orig_x = float(tap_x) * (float(orig_w) / float(disp_w))
    orig_y = float(tap_y) * (float(orig_h) / float(disp_h))
    clamped_x = max(0.0, min(float(orig_w - 1), orig_x))
    clamped_y = max(0.0, min(float(orig_h - 1), orig_y))
    return clamped_x, clamped_y


def run_bar_snap(
    frame0_bgr: np.ndarray,
    given_xy: tuple[float, float],
    video_stem: str,
) -> tuple[tuple[float, float], bool, Path]:
    """Run existing bar snapping on frame 0 and save the bar snap preview PNG."""
    params = load_bar_params(DEFAULT_CRITERIA_PATH)
    snap_fraction = params["bar_snap_radius"]
    orig_w = frame0_bgr.shape[1]
    snapped_x, snapped_y, found_circle = snap_bar_start(
        frame0_bgr, given_xy[0], given_xy[1], snap_fraction
    )
    snap_path = OUTPUT_ROOT / video_stem / "bar_snap.png"
    save_bar_snap_image(
        frame0_bgr,
        given_xy,
        (snapped_x, snapped_y),
        snap_path,
        snap_radius_px=snap_fraction * orig_w,
    )
    return (snapped_x, snapped_y), found_circle, snap_path


def run_bar_suggestion(
    video_path: Path,
    frame0_bgr: np.ndarray,
    pose_frames: list[dict[str, Any]] | None = None,
    rep_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract pose if needed and suggest a bar point around the frame 0 near-side shoulder."""
    frames = pose_frames if pose_frames is not None else extract_pose(video_path)
    reps = (
        rep_analysis
        if rep_analysis is not None
        else analyze_reps(frames, DEFAULT_CRITERIA_PATH)
    )
    near_side = reps["near_side"]
    femur_length = float(reps["femur_length"]["value"])
    shoulder_lm = frames[0]["landmarks"][f"{near_side}_shoulder"] if frames else {}
    shoulder_xy = (shoulder_lm.get("x"), shoulder_lm.get("y"))
    suggested_xy, search_radius_px = suggest_bar_start(
        frame0_bgr, shoulder_xy, femur_length, DEFAULT_CRITERIA_PATH
    )
    suggestion_path: Path | None = None
    if suggested_xy is not None:
        suggestion_path = OUTPUT_ROOT / video_path.stem / "bar_suggestion.png"
        save_bar_suggestion_image(
            frame0_bgr,
            (float(shoulder_xy[0]), float(shoulder_xy[1])),
            suggested_xy,
            suggestion_path,
            search_radius_px=search_radius_px,
        )
    return {
        "pose_frames": frames,
        "rep_analysis": reps,
        "suggested_xy": suggested_xy,
        "suggestion_png_path": suggestion_path,
    }


def run_assessment_and_annotation(
    video_path: Path,
    bar_xy: tuple[float, float] | None,
    bar_position: str,
    pose_frames: list[dict[str, Any]] | None = None,
    rep_analysis: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], Path, Path]:
    """Run pose, reps, optional bar tracking, measurements, rules, and video annotation."""
    output_dir = OUTPUT_ROOT / video_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)
    pose_csv_path = output_dir / "pose.csv"
    bar_csv_path = output_dir / "bar.csv"
    json_path = output_dir / "measurements.json"
    annotated_path = output_dir / "annotated.mp4"

    frames = pose_frames if pose_frames is not None else extract_pose(video_path)
    reps = (
        rep_analysis
        if rep_analysis is not None
        else analyze_reps(frames, DEFAULT_CRITERIA_PATH)
    )

    bar_frames: list[dict[str, Any]] | None = None
    if bar_xy is not None:
        bar_frames = track_bar(
            video_path,
            bar_xy[0],
            bar_xy[1],
            DEFAULT_CRITERIA_PATH,
            pose_frames=frames,
            near_side=reps["near_side"],
            femur_length=reps["femur_length"]["value"],
            snap_output_path=output_dir / "bar_snap.png",
        )
        save_bar_csv(bar_frames, bar_csv_path)
    elif bar_csv_path.exists():
        bar_csv_path.unlink()

    save_pose_csv(frames, pose_csv_path)
    measurements = compute_measurements(
        frames=frames,
        rep_analysis=reps,
        bar_frames=bar_frames,
        bar_position=bar_position,
        video_path=video_path,
        criteria_path=DEFAULT_CRITERIA_PATH,
    )
    assessment = evaluate_rules(
        measurements,
        bar_position=bar_position,
        criteria_path=DEFAULT_CRITERIA_PATH,
    )
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(assessment, f, indent=2)

    annotate_video(
        video_path=video_path,
        measurements_path=json_path,
        pose_csv_path=pose_csv_path,
        output_path=annotated_path,
        bar_csv_path=bar_csv_path if bar_frames is not None else None,
        criteria_path=DEFAULT_CRITERIA_PATH,
    )
    return assessment, json_path, annotated_path


def format_source_citation(source_spec: dict[str, Any]) -> str:
    """Format reference pages and figures from a criterion's source field."""
    pages = [f"p{p}" for p in source_spec.get("pages", [])]
    figures = [str(fig) for fig in source_spec.get("figures", [])]
    parts: list[str] = []
    if pages:
        parts.append(", ".join(pages))
    if figures:
        parts.append(f"Fig {', '.join(figures)}")
    return "; ".join(parts) if parts else "-"


def build_preconditions_rows(
    precondition_results: dict[str, Any],
) -> list[dict[str, str]]:
    """Format precondition check outcomes, statuses (including ASSUMED), and notes."""
    rows: list[dict[str, str]] = []
    for check in precondition_results["checks"]:
        status = check.get("status")
        if status is None:
            status = "PASS" if check["passed"] else "FAIL"
        detail = check.get("reason") or check.get("note") or ""
        rows.append(
            {
                "Precondition": str(check["id"]),
                "Status": str(status),
                "Notes": str(detail) if detail else "-",
            }
        )
    return rows


def format_value_and_unit(record: dict[str, Any]) -> str:
    """Format measurement value and unit for display in the findings table."""
    val = record.get("value")
    if val is None:
        return "-"
    unit = record.get("unit") or ""
    return f"{float(val):.2f} {unit}".strip()


def format_margin(record: dict[str, Any]) -> str:
    """Format threshold margin and unit when present on a finding."""
    margin = record.get("margin")
    if margin is None:
        return "-"
    unit = record.get("unit") or ""
    return f"{float(margin):.3f} {unit}".strip()


def build_rep_findings_rows(
    rep_record: dict[str, Any], criteria_by_id: dict[str, dict[str, Any]]
) -> list[dict[str, str]]:
    """Build table rows for every criterion finding in one rep."""
    rows: list[dict[str, str]] = []
    for rec in rep_record["criteria"]:
        cid = str(rec["criterion_id"])
        spec = criteria_by_id[cid]
        borderline_val = rec.get("borderline")
        borderline_str = (
            "Yes" if borderline_val is True else ("No" if borderline_val is False else "-")
        )
        rows.append(
            {
                "Criterion": f"{cid} - {rec['criterion_name']}",
                "Source section": format_source_citation(spec.get("source", {})),
                "Verdict": format_verdict_label(rec),
                "Value": format_value_and_unit(rec),
                "Type": str(rec.get("type") or "-"),
                "Frame & timestamp": f"f{rec['frame']} ({float(rec['timestamp']):.2f}s)",
                "Margin": format_margin(rec),
                "Borderline": borderline_str,
                "Cannot assess reason": str(rec.get("reason") or "-"),
            }
        )
    return rows


def select_feedback_lines(
    record: dict[str, Any], spec: dict[str, Any]
) -> list[str]:
    """Return feedback lines derived strictly from criteria.yaml and rules output."""
    if spec.get("side_view") == "not_assessable":
        reason = record.get("reason") or spec.get("reason", "")
        lines = [
            f"**Reason:** {reason}",
            f"**{CHECK_YOURSELF_LABEL}** {spec['standard']}",
        ]
        if "advice_for_user" in spec:
            lines.append(f"**Advice:** {spec['advice_for_user']}")
        return lines

    verdict = str(record["verdict"])
    if verdict == "does_not_meet_standard":
        fb = spec["feedback_if_not_met"]
        if isinstance(fb, dict):
            direction = record.get("direction")
            fb_text = fb[direction] if direction in fb else str(fb)
        else:
            fb_text = str(fb)
        return [f"**Feedback:** {fb_text}"]

    if verdict == "meets_standard":
        return [f"**Feedback:** {MEETS_FEEDBACK_LABEL}"]

    reason = record.get("reason") or ""
    return [f"**Feedback:** {reason}"]


def render_finding_card(
    record: dict[str, Any], spec: dict[str, Any]
) -> None:
    """Render one finding's verdict, borderline notice, explanation, and feedback."""
    cid = str(record["criterion_id"])
    source_text = format_source_citation(spec.get("source", {}))
    verdict_label = format_verdict_label(record)
    val_text = format_value_and_unit(record)
    type_text = record.get("type") or "-"
    borderline = bool(record.get("borderline"))

    with st.container(border=True):
        st.markdown(f"**{cid} — {record['criterion_name']}** ({source_text})")
        verdict_line = (
            f"**Verdict:** `{verdict_label}` | **Value:** {val_text} ({type_text}) | "
            f"**Frame:** f{record['frame']} ({float(record['timestamp']):.2f}s)"
        )
        if record.get("margin") is not None:
            verdict_line += f" | **Margin:** {format_margin(record)}"
        if borderline:
            verdict_line += f" — {BORDERLINE_NOTE_TEXT}"
        st.markdown(verdict_line)

        st.markdown(f"**Standard:** {spec['standard']}")
        if "measurement" in spec:
            st.markdown(f"**Measurement:** {spec['measurement']}")
        if "estimation_note" in spec:
            st.markdown(f"**Estimation note:** {spec['estimation_note']}")
        if "load_caveat" in spec:
            st.markdown(f"**Load caveat:** {spec['load_caveat']}")
        if record.get("torso_line"):
            st.markdown(f"**Torso line:** `{record['torso_line']}`")
        if record.get("note"):
            st.markdown(f"**Note:** {record['note']}")

        for line in select_feedback_lines(record, spec):
            st.markdown(line)


def _handle_upload(
    uploaded_file: Any, video_limits: dict[str, Any]
) -> None:
    """Validate, save, and probe a newly uploaded video file."""
    raw_bytes = uploaded_file.getvalue()
    digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
    upload_id = f"{uploaded_file.name}_{len(raw_bytes)}_{digest}"
    if st.session_state.upload_id == upload_id:
        return

    _reset_for_new_upload(upload_id)
    basic_err = validate_upload_basics(
        uploaded_file.name, len(raw_bytes), video_limits
    )
    if basic_err is not None:
        st.session_state.upload_error = basic_err
        return

    saved_path = save_uploaded_video(raw_bytes, uploaded_file.name)
    try:
        meta = probe_video(saved_path)
    except ValueError as exc:
        st.session_state.upload_error = str(exc)
        return

    duration_err = validate_video_duration(meta["duration_s"], video_limits)
    if duration_err is not None:
        st.session_state.upload_error = duration_err
        return

    st.session_state.video_path = str(saved_path)
    st.session_state.video_meta = meta


def _render_tap_step(
    video_path: Path,
    frame0_bgr: np.ndarray,
    orig_w: int,
    orig_h: int,
    disp_width: int,
) -> None:
    """Render frame 0 tap coordinate picker and no-bar fallback button."""
    if st.session_state.suggestion_computed and st.session_state.suggested_xy is None:
        st.info("Could not find the bar end. Please tap it.", title="Bar end not found")
    st.caption(
        "Tap the end of the bar on frame 0, or choose the button below if the bar end is not visible."
    )
    frame0_rgb = cv2.cvtColor(frame0_bgr, cv2.COLOR_BGR2RGB)
    tap_key = f"bar_tap_{st.session_state.upload_id}_{st.session_state.tap_attempt}"
    coords = streamlit_image_coordinates(
        frame0_rgb,
        width=disp_width,
        key=tap_key,
        cursor="crosshair",
    )
    if coords is not None and coords.get("unix_time") != st.session_state.last_tap_unix_time:
        given_xy = display_to_original_xy(
            coords["x"],
            coords["y"],
            coords["width"],
            coords["height"],
            orig_w,
            orig_h,
        )
        refined_xy, found_circle, snap_path = run_bar_snap(
            frame0_bgr, given_xy, video_path.stem
        )
        st.session_state.last_tap_unix_time = coords.get("unix_time")
        st.session_state.given_xy = given_xy
        st.session_state.refined_xy = refined_xy
        st.session_state.found_circle = found_circle
        st.session_state.snap_png_path = str(snap_path)
        st.session_state.bar_mode = "preview"
        st.rerun()

    if st.button("I can't see the end of the bar", key="no_bar_btn_tapping"):
        st.session_state.bar_mode = "no_bar"
        st.session_state.confirmed_bar_xy = None
        st.rerun()


def _render_bar_selection_step(video_path: Path, meta: dict[str, Any]) -> str | None:
    """Render Step 2: barbell question, suggested bar point, and tap fallback."""
    st.subheader("2. Barbell on frame 0")
    barbell_choice = st.segmented_control(
        "Is there a barbell in this video?",
        options=BARBELL_OPTIONS,
        key=f"barbell_present_{st.session_state.upload_id}",
    )
    if barbell_choice is None:
        return None

    if barbell_choice == "No (bodyweight or other)":
        st.info(NO_BAR_INFO_TEXT, title="No bar selected")
        return barbell_choice

    frame0_bgr: np.ndarray = meta["frame0_bgr"]
    orig_w = int(meta["width"])
    orig_h = int(meta["height"])
    disp_width = min(orig_w, 420 if orig_h > orig_w else 720)

    if not st.session_state.suggestion_computed:
        with st.spinner("Detecting pose and searching for the bar end on frame 0..."):
            try:
                res = run_bar_suggestion(
                    video_path,
                    frame0_bgr,
                    pose_frames=st.session_state.pose_frames,
                    rep_analysis=st.session_state.rep_analysis,
                )
            except Exception as exc:  # noqa: BLE001
                st.warning(
                    f"Could not detect pose for bar suggestion ({exc}).",
                    title="Bar suggestion unavailable",
                )
                st.session_state.suggestion_computed = True
                st.session_state.suggested_xy = None
                st.session_state.bar_mode = "tapping"
            else:
                st.session_state.pose_frames = res["pose_frames"]
                st.session_state.rep_analysis = res["rep_analysis"]
                st.session_state.suggestion_computed = True
                st.session_state.suggested_xy = res["suggested_xy"]
                st.session_state.suggestion_png_path = (
                    str(res["suggestion_png_path"])
                    if res["suggestion_png_path"] is not None
                    else None
                )
                st.session_state.bar_mode = (
                    "suggested" if res["suggested_xy"] is not None else "tapping"
                )
    elif st.session_state.bar_mode is None:
        st.session_state.bar_mode = (
            "suggested" if st.session_state.suggested_xy is not None else "tapping"
        )

    mode = st.session_state.bar_mode
    if mode == "suggested":
        suggested_xy = st.session_state.suggested_xy
        st.image(
            st.session_state.suggestion_png_path,
            width=disp_width,
            alt="Frame 0 with suggested barbell end marked near the shoulder",
        )
        st.write(
            f"Suggested bar point (original px): ({suggested_xy[0]:.1f}, {suggested_xy[1]:.1f})"
        )
        with st.container(horizontal=True):
            if st.button("Use this point", type="primary", key="use_suggested_btn"):
                st.session_state.confirmed_bar_xy = suggested_xy
                st.session_state.given_xy = suggested_xy
                st.session_state.refined_xy = suggested_xy
                st.session_state.snap_png_path = st.session_state.suggestion_png_path
                st.session_state.bar_mode = "confirmed"
                st.rerun()
            if st.button("Tap the bar end instead", key="tap_instead_btn"):
                st.session_state.tap_attempt += 1
                st.session_state.confirmed_bar_xy = None
                st.session_state.bar_mode = "tapping"
                st.rerun()
        return barbell_choice

    if mode == "tapping":
        _render_tap_step(video_path, frame0_bgr, orig_w, orig_h, disp_width)
        return barbell_choice

    if mode == "preview":
        given_xy = st.session_state.given_xy
        refined_xy = st.session_state.refined_xy
        snap_path = st.session_state.snap_png_path
        st.image(
            snap_path,
            width=disp_width,
            alt="Frame 0 with given tap point and refined bar center",
        )
        st.write(
            f"Given bar point (original px): ({given_xy[0]:.1f}, {given_xy[1]:.1f})"
        )
        st.write(
            f"Refined bar point (original px): ({refined_xy[0]:.1f}, {refined_xy[1]:.1f})"
        )
        if not st.session_state.found_circle:
            st.info(
                "No clear circular bar end was detected within the snap radius; keeping the given point."
            )
        with st.container(horizontal=True):
            if st.button(
                "Confirm bar position", type="primary", key="confirm_bar_btn"
            ):
                st.session_state.confirmed_bar_xy = given_xy
                st.session_state.bar_mode = "confirmed"
                st.rerun()
            if st.button("Tap again", key="tap_again_btn"):
                st.session_state.tap_attempt += 1
                st.session_state.bar_mode = "tapping"
                st.rerun()
            if st.button("I can't see the end of the bar", key="no_bar_btn_preview"):
                st.session_state.bar_mode = "no_bar"
                st.session_state.confirmed_bar_xy = None
                st.rerun()
        return barbell_choice

    if mode == "confirmed":
        given_xy = st.session_state.given_xy
        refined_xy = st.session_state.refined_xy
        snap_path = st.session_state.snap_png_path
        st.success(
            f"Bar position confirmed (original px): ({refined_xy[0]:.1f}, {refined_xy[1]:.1f})",
            title="Bar position set",
        )
        st.image(
            snap_path,
            width=disp_width,
            alt="Confirmed bar position on frame 0",
        )
        with st.container(horizontal=True):
            if st.button("Tap again", key="tap_again_confirmed_btn"):
                st.session_state.tap_attempt += 1
                st.session_state.confirmed_bar_xy = None
                st.session_state.bar_mode = "tapping"
                st.rerun()
            if st.button(
                "I can't see the end of the bar", key="no_bar_btn_confirmed"
            ):
                st.session_state.bar_mode = "no_bar"
                st.session_state.confirmed_bar_xy = None
                st.rerun()
        return barbell_choice

    st.info(NO_BAR_INFO_TEXT, title="No bar selected")
    if st.button("Tap bar on frame 0 instead", key="switch_to_tap_btn"):
        st.session_state.tap_attempt += 1
        st.session_state.bar_mode = "tapping"
        st.rerun()
    return barbell_choice


def _render_results(
    assessment: dict[str, Any],
    criteria_by_id: dict[str, dict[str, Any]],
    json_path: Path,
    annotated_path: Path,
) -> None:
    """Render preconditions, annotated video, per-rep findings, and JSON download."""
    st.subheader("Results")
    precond_results = assessment["precondition_results"]
    precond_rows = build_preconditions_rows(precond_results)

    st.markdown("**Preconditions**")
    st.dataframe(
        precond_rows,
        hide_index=True,
        alt="Precondition check statuses and notes",
    )

    whole_video_passed = bool(precond_results["whole_video_passed"])
    if not whole_video_passed:
        reasons = " ".join(precond_results.get("whole_video_failure_reasons", []))
        st.error(
            f"This video cannot be assessed. {reasons}",
            title="Video cannot be assessed",
        )

    if annotated_path.exists():
        st.markdown("**Annotated video**")
        st.video(
            annotated_path.read_bytes(),
            alt="Annotated squat assessment video with pose landmarks and per-rep verdicts",
        )

    if json_path.exists():
        st.download_button(
            label="Download measurements.json",
            data=json_path.read_bytes(),
            file_name="measurements.json",
            mime="application/json",
            icon=":material/download:",
        )

    if not whole_video_passed:
        return

    reps = assessment.get("reps", [])
    if not reps:
        st.warning("No reps were detected in this video.", title="No reps detected")
        return

    for rep_record in reps:
        rep_num = rep_record["rep"]
        bot = rep_record["bottom_frame"]
        st.markdown(
            f"### Rep {rep_num} "
            f"(bottom: frame {bot['frame']}, {float(bot['timestamp_s']):.2f}s)"
        )
        table_rows = build_rep_findings_rows(rep_record, criteria_by_id)
        st.dataframe(
            table_rows,
            hide_index=True,
            alt=f"Squat assessment findings for rep {rep_num}",
        )
        for rec in rep_record["criteria"]:
            spec = criteria_by_id[str(rec["criterion_id"])]
            render_finding_card(rec, spec)


def main() -> None:
    """Run the Streamlit squat assessment application."""
    st.set_page_config(page_title="Squat assessment", layout="wide")
    _init_session_state()

    criteria_data = load_criteria(DEFAULT_CRITERIA_PATH)
    video_limits = criteria_data["video_limits"]
    criteria_by_id = {c["id"]: c for c in criteria_data["criteria"]}

    st.title("Squat assessment")
    st.caption(
        f"Skill: {criteria_data['skill']['id']} v{criteria_data['skill']['version']} | "
        f"{criteria_data['skill']['scope']}"
    )

    st.subheader("1. Upload a squat video")
    allowed_formats = [str(ext).lower().lstrip(".") for ext in video_limits["formats"]]
    uploaded_file = st.file_uploader(
        "Upload a video (mp4 or mov)",
        type=allowed_formats,
        key="video_uploader",
        help=(
            f"Max {video_limits['max_duration_seconds']} s, "
            f"max {video_limits['max_file_mb']} MB."
        ),
    )

    if uploaded_file is not None:
        _handle_upload(uploaded_file, video_limits)

    if st.session_state.upload_error is not None:
        st.error(st.session_state.upload_error, title="Video limit check failed")
        return

    if st.session_state.video_path is None or st.session_state.video_meta is None:
        with st.container(border=True):
            st.markdown("**Recording requirements**")
            for req in video_limits["recording_requirements"]:
                st.markdown(f"- {req}")
        return

    video_path = Path(st.session_state.video_path)
    meta = st.session_state.video_meta
    st.caption(
        f"Saved `{video_path.relative_to(PROJECT_ROOT)}` — "
        f"{meta['width']}x{meta['height']}, {meta['duration_s']:.1f} s"
    )

    barbell_choice = _render_bar_selection_step(video_path, meta)

    st.subheader("3. Bar position")
    bar_choice = st.radio(
        "Where was the bar on your back?",
        options=BAR_POSITION_OPTIONS,
        index=DEFAULT_BAR_POSITION_INDEX,
        key="bar_position_radio",
    )
    bar_position = BAR_POSITION_LABELS[bar_choice]

    ready_to_analyse = (barbell_choice == "No (bodyweight or other)") or (
        barbell_choice == "Yes" and st.session_state.bar_mode in ("confirmed", "no_bar")
    )
    st.subheader("4. Run assessment")
    if not ready_to_analyse:
        st.caption(
            "Answer the barbell question and confirm the bar position (or select \"I can't see the end of the bar\") before analysing."
        )

    if st.button(
        "Analyse",
        type="primary",
        disabled=not ready_to_analyse,
        key="analyse_btn",
    ):
        st.session_state.analysis_error = None
        bar_xy = (
            st.session_state.confirmed_bar_xy
            if barbell_choice == "Yes" and st.session_state.bar_mode == "confirmed"
            else None
        )
        with st.spinner("Running pose estimation, measurements, rules, and video annotation..."):
            try:
                assessment, json_path, annotated_path = run_assessment_and_annotation(
                    video_path=video_path,
                    bar_xy=bar_xy,
                    bar_position=bar_position,
                    pose_frames=st.session_state.pose_frames,
                    rep_analysis=st.session_state.rep_analysis,
                )
            except Exception as exc:  # noqa: BLE001
                st.session_state.analysis_error = str(exc)
                st.session_state.analysis_result = None
            else:
                st.session_state.analysis_result = assessment
                st.session_state.measurements_json_path = str(json_path)
                st.session_state.annotated_video_path = str(annotated_path)

    if st.session_state.analysis_error is not None:
        st.error(st.session_state.analysis_error, title="Assessment failed")
        return

    if st.session_state.analysis_result is not None:
        _render_results(
            st.session_state.analysis_result,
            criteria_by_id,
            Path(st.session_state.measurements_json_path),
            Path(st.session_state.annotated_video_path),
        )


main()
