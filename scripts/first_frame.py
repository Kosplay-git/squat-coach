"""Save frame 0 of a video as a PNG into that video's outputs subfolder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def save_first_frame(video_path: Path, output_path: Path) -> tuple[int, int]:
    """Extract frame 0 from video_path, save it to output_path, and return (width, height)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Could not read frame 0 from video: {video_path}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output_path), frame):
            raise IOError(f"Failed to write image: {output_path}")
        height, width = frame.shape[:2]
        return width, height
    finally:
        cap.release()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for saving frame 0."""
    parser = argparse.ArgumentParser(
        description="Save frame 0 of a video as a PNG in outputs/<video_name>/first_frame.png."
    )
    parser.add_argument("video_path", type=Path, help="Path to the input video file.")
    return parser.parse_args()


def main() -> None:
    """Save frame 0 of the input video and print its path and resolution."""
    args = parse_args()
    output_path = OUTPUT_ROOT / args.video_path.stem / "first_frame.png"
    width, height = save_first_frame(args.video_path, output_path)
    print(f"Saved frame 0: {output_path} ({width}x{height})")


if __name__ == "__main__":
    main()
