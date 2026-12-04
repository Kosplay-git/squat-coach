"""Run pose extraction on a video and export pose.csv, pose_check.mp4, and visibility stats."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.pose import TARGET_LANDMARKS, extract_pose

CRITERIA_PATH = PROJECT_ROOT / "skill" / "criteria.yaml"
OUTPUT_CSV_PATH = PROJECT_ROOT / "outputs" / "pose.csv"
OUTPUT_VIDEO_PATH = PROJECT_ROOT / "outputs" / "pose_check.mp4"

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


def save_annotated_video(
    video_path: Path,
    frames: list[dict[str, Any]],
    output_path: Path,
    min_visibility: float,
) -> None:
    """Render outputs/pose_check.mp4 with drawn landmarks and corner frame numbers."""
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

    try:
        for frame_data in frames:
            ok, bgr_frame = cap.read()
            if not ok:
                break
            annotated = _draw_frame_overlay(bgr_frame, frame_data, min_visibility)
            writer.write(annotated)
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


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the pose check script."""
    parser = argparse.ArgumentParser(
        description="Run MediaPipe Pose Landmarker on a video and export pose.csv and pose_check.mp4."
    )
    parser.add_argument("video_path", type=Path, help="Path to the input video file.")
    return parser.parse_args()


def main() -> None:
    """Run pose extraction, save CSV and annotated video, and print visibility shares."""
    args = parse_args()
    min_visibility = load_min_landmark_visibility()
    frames = extract_pose(args.video_path)
    save_pose_csv(frames, OUTPUT_CSV_PATH)
    save_annotated_video(args.video_path, frames, OUTPUT_VIDEO_PATH, min_visibility)
    print(f"Saved CSV: {OUTPUT_CSV_PATH}")
    print(f"Saved video: {OUTPUT_VIDEO_PATH}")
    print_visibility_shares(frames, min_visibility)


if __name__ == "__main__":
    main()
