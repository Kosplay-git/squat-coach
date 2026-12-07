"""Run pose extraction on a video and export pose.csv, pose_check.mp4, and visibility stats."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.bar import load_bar_params, track_bar
from pipeline.pose import TARGET_LANDMARKS, extract_pose
from pipeline.reps import analyze_reps

CRITERIA_PATH = PROJECT_ROOT / "skill" / "criteria.yaml"
OUTPUT_ROOT = PROJECT_ROOT / "outputs"

NEAR_SIDE_LANDMARKS = [
    ("shoulder", "shoulder"),
    ("hip", "hip"),
    ("knee", "knee"),
    ("ankle", "ankle"),
    ("heel", "heel"),
    ("foot_index", "toe"),
]
NEAR_SIDE_CONNECTIONS = [
    ("shoulder", "hip"),
    ("hip", "knee"),
    ("knee", "ankle"),
    ("ankle", "heel"),
    ("heel", "foot_index"),
    ("ankle", "foot_index"),
]

SKELETON_CONNECTIONS = [
    ("left_shoulder", "left_hip"),
    ("left_hip", "left_knee"),
    ("left_knee", "left_ankle"),
    ("left_ankle", "left_heel"),
    ("left_heel", "left_foot_index"),
    ("left_ankle", "left_foot_index"),
    ("right_shoulder", "right_hip"),
    ("right_hip", "right_knee"),
    ("right_knee", "right_ankle"),
    ("right_ankle", "right_heel"),
    ("right_heel", "right_foot_index"),
    ("right_ankle", "right_foot_index"),
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
]


def load_min_landmark_visibility(criteria_path: Path = CRITERIA_PATH) -> float:
    """Read min_landmark_visibility from skill/criteria.yaml at runtime."""
    with criteria_path.open("r", encoding="utf-8") as f:
        criteria = yaml.safe_load(f)
    return float(criteria["global_parameters"]["min_landmark_visibility"]["value"])


def save_pose_csv(frames: list[dict[str, Any]], csv_path: Path) -> None:
    """Write per-frame pose landmarks and measurement types to a CSV file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    landmark_names = list(TARGET_LANDMARKS.keys())
    fieldnames = ["frame", "timestamp_s"]
    for name in landmark_names:
        fieldnames.extend(
            [f"{name}_x", f"{name}_y", f"{name}_visibility", f"{name}_type"]
        )

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for frame_data in frames:
            row: dict[str, Any] = {
                "frame": frame_data["frame"],
                "timestamp_s": round(frame_data["timestamp_s"], 6),
            }
            for name in landmark_names:
                lm = frame_data["landmarks"][name]
                row[f"{name}_x"] = "" if lm["x"] is None else round(lm["x"], 2)
                row[f"{name}_y"] = "" if lm["y"] is None else round(lm["y"], 2)
                row[f"{name}_visibility"] = round(lm["visibility"], 4)
                row[f"{name}_type"] = lm["measurement_type"]
            writer.writerow(row)


def _draw_frame_overlay(
    image: Any,
    frame_data: dict[str, Any],
    min_visibility: float,
) -> Any:
    """Draw tracked landmarks, skeleton lines, and the frame number on one frame."""
    landmarks = frame_data["landmarks"]
    for start_name, end_name in SKELETON_CONNECTIONS:
        start = landmarks[start_name]
        end = landmarks[end_name]
        if start["x"] is None or end["x"] is None:
            continue
        p1 = (int(round(start["x"])), int(round(start["y"])))
        p2 = (int(round(end["x"])), int(round(end["y"])))
        cv2.line(image, p1, p2, (220, 220, 220), 2, cv2.LINE_AA)

    for lm in landmarks.values():
        if lm["x"] is None or lm["y"] is None:
            continue
        pt = (int(round(lm["x"])), int(round(lm["y"])))
        color = (0, 220, 0) if lm["visibility"] >= min_visibility else (0, 140, 255)
        cv2.circle(image, pt, 5, color, -1, cv2.LINE_AA)

    label = f"Frame {frame_data['frame']}"
    cv2.putText(image, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def _draw_bar_trail(
    image: Any,
    bar_frames: list[dict[str, Any]],
    current_idx: int,
) -> Any:
    """Draw the tracked bar path trail up to current_idx and highlight the current point."""
    limit = min(current_idx, len(bar_frames) - 1)
    for k in range(1, limit + 1):
        prev_b = bar_frames[k - 1]
        curr_b = bar_frames[k]
        if prev_b["x"] is None or curr_b["x"] is None:
            continue
        p1 = (int(round(prev_b["x"])), int(round(prev_b["y"])))
        p2 = (int(round(curr_b["x"])), int(round(curr_b["y"])))
        if prev_b["tracked"] and curr_b["tracked"]:
            cv2.line(image, p1, p2, (0, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.circle(image, p2, 2, (0, 0, 255), -1, cv2.LINE_AA)

    if limit >= 0:
        curr_b = bar_frames[limit]
        if curr_b["x"] is not None and curr_b["y"] is not None:
            pt = (int(round(curr_b["x"])), int(round(curr_b["y"])))
            color = (0, 255, 255) if curr_b["tracked"] else (0, 0, 255)
            cv2.circle(image, pt, 8, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(image, pt, 6, color, -1, cv2.LINE_AA)
        status = "tracked" if curr_b["tracked"] else "not tracked"
        bar_label = f"Bar conf: {curr_b['confidence']:.2f} ({status})"
        _draw_outlined_text(
            image,
            bar_label,
            (20, 80),
            font_scale=0.8,
            color=(0, 255, 255) if curr_b["tracked"] else (0, 0, 255),
        )
    return image


def save_annotated_video(
    video_path: Path,
    frames: list[dict[str, Any]],
    output_path: Path,
    min_visibility: float,
    bar_frames: list[dict[str, Any]] | None = None,
) -> bool:
    """Render outputs/pose_check.mp4; return False if the output file cannot be opened."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video for annotation: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps > 0 else 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        writer.release()
        return False

    try:
        for idx, frame_data in enumerate(frames):
            ok, bgr_frame = cap.read()
            if not ok:
                break
            annotated = _draw_frame_overlay(bgr_frame, frame_data, min_visibility)
            if bar_frames is not None:
                annotated = _draw_bar_trail(annotated, bar_frames, idx)
            writer.write(annotated)
        return True
    finally:
        cap.release()
        writer.release()


def print_visibility_shares(
    frames: list[dict[str, Any]], min_visibility: float
) -> None:
    """Print the share of frames where each landmark meets min_landmark_visibility."""
    total = len(frames)
    print(f"Total frames: {total} (min_landmark_visibility={min_visibility})")
    if total == 0:
        return
    for name in TARGET_LANDMARKS:
        valid_count = sum(
            1 for f in frames if f["landmarks"][name]["visibility"] >= min_visibility
        )
        share = valid_count / total
        print(f"  {name:<18} {valid_count:>4}/{total} ({share:.1%})")


def _draw_outlined_text(
    image: Any,
    text: str,
    pos: tuple[int, int],
    font_scale: float = 0.7,
    color: tuple[int, int, int] = (255, 255, 255),
) -> None:
    """Draw readable outlined text onto an image."""
    cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, pos, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2, cv2.LINE_AA)


def _label_offset(part: str, facing_direction: str) -> tuple[int, int]:
    """Choose a non-overlapping label offset for each near-side landmark."""
    forward = -1 if facing_direction == "left" else 1
    offsets = {
        "shoulder": (-35 * forward, -18),
        "hip": (-95 if forward == -1 else 14, -10),
        "knee": (14 if forward == 1 else -85, -10),
        "ankle": (-95 if forward == -1 else 14, -10),
        "heel": (-85 if forward == -1 else 14, 24),
        "foot_index": (14 if forward == 1 else -60, 24),
    }
    return offsets.get(part, (12, -8))


def _draw_near_side_bottom(
    image: Any,
    frame_data: dict[str, Any],
    near_side: str,
    facing_direction: str,
    min_visibility: float,
    rep_num: int,
) -> Any:
    """Draw only the near-side landmarks and labels on a detected bottom frame."""
    annotated = image.copy()
    height, width = annotated.shape[:2]
    landmarks = frame_data["landmarks"]

    for start_part, end_part in NEAR_SIDE_CONNECTIONS:
        start = landmarks[f"{near_side}_{start_part}"]
        end = landmarks[f"{near_side}_{end_part}"]
        if start["x"] is None or end["x"] is None:
            continue
        p1 = (int(round(start["x"])), int(round(start["y"])))
        p2 = (int(round(end["x"])), int(round(end["y"])))
        cv2.line(annotated, p1, p2, (230, 230, 230), 2, cv2.LINE_AA)

    for suffix, label in NEAR_SIDE_LANDMARKS:
        lm = landmarks[f"{near_side}_{suffix}"]
        if lm["x"] is None or lm["y"] is None:
            continue
        px = int(round(lm["x"]))
        py = int(round(lm["y"]))
        color = (0, 220, 0) if lm["visibility"] >= min_visibility else (0, 140, 255)
        cv2.circle(annotated, (px, py), 6, color, -1, cv2.LINE_AA)
        dx, dy = _label_offset(suffix, facing_direction)
        tx = max(10, min(width - 130, px + dx))
        ty = max(25, min(height - 15, py + dy))
        _draw_outlined_text(annotated, label, (tx, ty), font_scale=0.75, color=color)

    header = f"Rep {rep_num} Bottom - Frame {frame_data['frame']} ({frame_data['timestamp_s']:.2f}s)"
    _draw_outlined_text(annotated, header, (20, 45), font_scale=1.0)
    return annotated


def save_bottom_frames(
    video_path: Path,
    frames: list[dict[str, Any]],
    rep_analysis: dict[str, Any],
    output_dir: Path,
    min_visibility: float,
) -> list[Path]:
    """Save one annotated PNG per detected bottom frame to outputs/bottoms/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_png in output_dir.glob("*.png"):
        old_png.unlink()

    bottom_map = {
        rep["bottom_frame"]["frame"]: rep["rep"] for rep in rep_analysis["reps"]
    }
    if not bottom_map:
        return []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video for bottom snapshots: {video_path}")

    saved_paths: list[Path] = []
    near_side = rep_analysis["near_side"]
    facing_direction = rep_analysis["facing_direction"]
    try:
        for frame_data in frames:
            ok, bgr_frame = cap.read()
            if not ok:
                break
            frame_idx = int(frame_data["frame"])
            if frame_idx not in bottom_map:
                continue
            rep_num = bottom_map[frame_idx]
            annotated = _draw_near_side_bottom(
                bgr_frame, frame_data, near_side, facing_direction, min_visibility, rep_num
            )
            out_path = output_dir / f"rep_{rep_num}_frame_{frame_idx}.png"
            cv2.imwrite(str(out_path), annotated)
            saved_paths.append(out_path)
    finally:
        cap.release()
    return saved_paths


def save_hip_curve(
    frames: list[dict[str, Any]],
    rep_analysis: dict[str, Any],
    output_path: Path,
) -> None:
    """Plot smoothed hip y over time with each detected bottom marked."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamps = [float(f["timestamp_s"]) for f in frames]
    frame_to_idx = {int(f["frame"]): idx for idx, f in enumerate(frames)}
    smoothed_y = rep_analysis["smoothed_hip_y"]["values"]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(timestamps, smoothed_y, color="#1f77b4", linewidth=2, label="Smoothed hip y")

    for idx, rep in enumerate(rep_analysis["reps"]):
        bottom_frame = rep["bottom_frame"]["frame"]
        bottom_t = rep["bottom_frame"]["timestamp_s"]
        bottom_y = smoothed_y[frame_to_idx[bottom_frame]]
        label = "Detected bottom" if idx == 0 else None
        ax.scatter([bottom_t], [bottom_y], color="#d62728", s=70, zorder=5, label=label)
        ax.annotate(
            f"Rep {rep['rep']} (f={bottom_frame}, {bottom_t:.2f}s)",
            xy=(bottom_t, bottom_y),
            xytext=(0, -18),
            textcoords="offset points",
            ha="center",
            fontsize=9,
            color="#d62728",
        )

    ax.margins(y=0.15)
    ax.invert_yaxis()
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Smoothed Hip Y (px, y increases downward)")
    ax.set_title(
        f"Smoothed Hip Y ({rep_analysis['near_side']} side, facing {rep_analysis['facing_direction']})"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def print_rep_summary(rep_analysis: dict[str, Any]) -> None:
    """Print near side, facing direction, reference lengths, and rep phase timings."""
    femur = rep_analysis["femur_length"]
    foot = rep_analysis["foot_length"]
    print(f"Near side: {rep_analysis['near_side']}")
    print(f"Facing direction: {rep_analysis['facing_direction']}")
    print(
        f"Femur length: {femur['value']:.2f} {femur['unit']} ({femur['measurement_type']})"
    )
    print(
        f"Foot length: {foot['value']:.2f} {foot['unit']} ({foot['measurement_type']})"
    )
    print(f"Standing frames: {len(rep_analysis['standing_frames'])}")
    print(f"Detected reps: {len(rep_analysis['reps'])}")
    for rep in rep_analysis["reps"]:
        sod = rep["start_of_descent"]
        bot = rep["bottom_frame"]
        eea = rep["end_of_early_ascent"]
        lck = rep["lockout"]
        print(
            f"  Rep {rep['rep']}: "
            f"start_of_descent=f{sod['frame']} ({sod['timestamp_s']:.2f}s), "
            f"bottom=f{bot['frame']} ({bot['timestamp_s']:.2f}s), "
            f"end_of_early_ascent=f{eea['frame']} ({eea['timestamp_s']:.2f}s), "
            f"lockout=f{lck['frame']} ({lck['timestamp_s']:.2f}s)"
        )


def save_bar_csv(bar_frames: list[dict[str, Any]], csv_path: Path) -> None:
    """Write per-frame bar coordinates, confidence, hip y, and bar-below-hip flags to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "frame",
        "bar_x",
        "bar_y",
        "confidence",
        "tracked",
        "bar_type",
        "near_side_hip_y",
        "hip_type",
        "bar_below_hip",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for b in bar_frames:
            writer.writerow(
                {
                    "frame": b["frame"],
                    "bar_x": "" if b["x"] is None else round(b["x"], 2),
                    "bar_y": "" if b["y"] is None else round(b["y"], 2),
                    "confidence": round(b["confidence"], 4),
                    "tracked": b["tracked"],
                    "bar_type": b["measurement_type"],
                    "near_side_hip_y": ""
                    if b.get("near_side_hip_y") is None
                    else round(b["near_side_hip_y"], 2),
                    "hip_type": "estimated",
                    "bar_below_hip": bool(b.get("bar_below_hip", False)),
                }
            )


def print_bar_rep_summary(
    rep_analysis: dict[str, Any],
    bar_frames: list[dict[str, Any]],
    min_confidence: float,
    max_bar_jump: float | None = None,
    femur_length: float | None = None,
) -> None:
    """Print untracked counts, jump limit, per-check failure counts, and per-rep bar confidence."""
    total = len(bar_frames)
    not_tracked_total = sum(1 for b in bar_frames if not b["tracked"])
    low_conf_total = sum(1 for b in bar_frames if b.get("low_confidence", False))
    below_hip_total = sum(1 for b in bar_frames if b.get("bar_below_hip", False))
    jump_total = sum(1 for b in bar_frames if b.get("bar_jump_exceeded", False))
    bar_by_frame = {int(b["frame"]): b for b in bar_frames}
    print(
        f"Bar tracking summary (bar_tracking_min_confidence={min_confidence}, "
        f"not_tracked={not_tracked_total}/{total}):"
    )
    if max_bar_jump is not None:
        if femur_length is not None:
            max_jump_px = max_bar_jump * femur_length
            print(f"  max_bar_jump={max_bar_jump} femur_length ({max_jump_px:.2f} px)")
        else:
            print(f"  max_bar_jump={max_bar_jump} femur_length (pixel limit unavailable)")
    print(
        f"  Check failures: low_confidence={low_conf_total}/{total}, "
        f"bar_below_hip={below_hip_total}/{total}, "
        f"bar_jump_exceeded={jump_total}/{total}"
    )
    if not rep_analysis["reps"]:
        print("  No reps detected.")
        return
    for rep in rep_analysis["reps"]:
        start_f = int(rep["start_of_descent"]["frame"])
        bot_f = int(rep["bottom_frame"]["frame"])
        end_f = int(rep["lockout"]["frame"])
        bot_entry = bar_by_frame.get(bot_f)
        bot_conf = bot_entry["confidence"] if bot_entry is not None else 0.0
        bot_state = "tracked" if (bot_entry is not None and bot_entry["tracked"]) else "not tracked"
        rep_entries = [
            bar_by_frame[f] for f in range(start_f, end_f + 1) if f in bar_by_frame
        ]
        if not rep_entries:
            print(f"  Rep {rep['rep']}: no bar tracking frames in rep range f{start_f}-f{end_f}")
            continue
        lowest = min(rep_entries, key=lambda b: b["confidence"])
        untracked = sum(1 for b in rep_entries if not b["tracked"])
        print(
            f"  Rep {rep['rep']}: "
            f"bottom_frame=f{bot_f} conf={bot_conf:.3f} ({bot_state}), "
            f"lowest_conf={lowest['confidence']:.3f} (f{lowest['frame']}), "
            f"untracked={untracked}/{len(rep_entries)}"
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the pose check script."""
    parser = argparse.ArgumentParser(
        description="Run MediaPipe Pose Landmarker on a video and export pose.csv and pose_check.mp4."
    )
    parser.add_argument("video_path", type=Path, help="Path to the input video file.")
    parser.add_argument(
        "--bar",
        nargs=2,
        type=float,
        metavar=("X", "Y"),
        default=None,
        help="Optional frame-0 pixel position (x y) of the bar end to track.",
    )
    return parser.parse_args()


def main() -> None:
    """Run pose extraction, rep analysis, optional bar tracking, and export outputs."""
    args = parse_args()
    output_dir = OUTPUT_ROOT / args.video_path.stem
    output_csv_path = output_dir / "pose.csv"
    output_bar_csv_path = output_dir / "bar.csv"
    output_bar_snap_path = output_dir / "bar_snap.png"
    output_video_path = output_dir / "pose_check.mp4"
    output_bottoms_dir = output_dir / "bottoms"
    output_hip_curve_path = output_dir / "hip_curve.png"

    min_visibility = load_min_landmark_visibility()
    frames = extract_pose(args.video_path)
    rep_analysis = analyze_reps(frames, CRITERIA_PATH)
    bar_frames: list[dict[str, Any]] | None = None
    bar_min_conf: float | None = None
    max_bar_jump: float | None = None
    if args.bar is not None:
        bar_params = load_bar_params(CRITERIA_PATH)
        bar_min_conf = bar_params["min_confidence"]
        max_bar_jump = bar_params["max_bar_jump"]
        bar_frames = track_bar(
            args.video_path,
            args.bar[0],
            args.bar[1],
            CRITERIA_PATH,
            pose_frames=frames,
            near_side=rep_analysis["near_side"],
            femur_length=rep_analysis["femur_length"]["value"],
            snap_output_path=output_bar_snap_path,
        )

    save_pose_csv(frames, output_csv_path)
    if bar_frames is not None:
        save_bar_csv(bar_frames, output_bar_csv_path)
    video_saved = save_annotated_video(
        args.video_path,
        frames,
        output_video_path,
        min_visibility,
        bar_frames=bar_frames,
    )
    bottom_paths = save_bottom_frames(
        args.video_path, frames, rep_analysis, output_bottoms_dir, min_visibility
    )
    save_hip_curve(frames, rep_analysis, output_hip_curve_path)
    print(f"Saved CSV: {output_csv_path}")
    if bar_frames is not None:
        print(f"Saved bar CSV: {output_bar_csv_path}")
        print(f"Saved bar snap: {output_bar_snap_path}")
    if video_saved:
        print(f"Saved video: {output_video_path}")
    else:
        print(f"Warning: could not write video (file may be locked): {output_video_path}")
    print(f"Saved bottom frames ({len(bottom_paths)}): {output_bottoms_dir}")
    print(f"Saved hip curve: {output_hip_curve_path}")
    print_visibility_shares(frames, min_visibility)
    print_rep_summary(rep_analysis)
    if bar_frames is not None and bar_min_conf is not None:
        print_bar_rep_summary(
            rep_analysis,
            bar_frames,
            bar_min_conf,
            max_bar_jump=max_bar_jump,
            femur_length=rep_analysis["femur_length"]["value"],
        )


if __name__ == "__main__":
    main()
