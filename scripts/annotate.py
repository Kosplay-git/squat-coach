"""CLI script to render outputs/<video>/annotated.mp4 from precomputed assessment files."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.annotate import DEFAULT_CRITERIA_PATH, annotate_video

OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the video annotation script."""
    parser = argparse.ArgumentParser(
        description="Render annotated.mp4 from measurements.json, pose.csv, and optional bar.csv."
    )
    parser.add_argument("video_path", type=Path, help="Path to the input video file.")
    return parser.parse_args()


def _format_xy(pt: tuple[float, float] | None, coord_type: str, fallback: str = "not drawn") -> str:
    """Format an (x, y) pixel coordinate pair with its raw/smoothed label."""
    if pt is None:
        return fallback
    return f"({pt[0]:.2f}, {pt[1]:.2f}) [{coord_type}]"


def print_summary(summary: dict[str, Any]) -> None:
    """Print output video stats and first rep bottom frame drawn pixel positions."""
    print(f"Output path: {summary['output_path']}")
    print(f"Input frame count: {summary['input_frame_count']}")
    print(f"Output frame count: {summary['output_frame_count']}")
    print(f"Duration: {summary['duration_s']:.3f}s (fps={summary['fps']:.3f})")

    bot = summary.get("first_rep_bottom")
    if bot is None:
        print("First rep bottom frame: none (no reps detected)")
        return

    ctype = bot["coordinate_type"]
    print(f"First rep bottom frame (Rep {bot['rep']}, frame {bot['frame']}, coordinates={ctype}):")
    bar_fallback = "none (no bar given)" if bot["bar_status"] == "no_bar_given" else "not tracked"
    print(f"  bar: {_format_xy(bot['bar'], ctype, fallback=bar_fallback)}")
    print(f"  hip: {_format_xy(bot['hip'], ctype)}")
    print(f"  knee: {_format_xy(bot['knee'], ctype)}")
    mid_x = bot["midfoot_x"]
    mid_str = f"{mid_x:.2f} [{ctype}]" if mid_x is not None else "not drawn"
    print(f"  midfoot x: {mid_str}")


def main() -> None:
    """Read precomputed outputs for the given video and write annotated.mp4."""
    args = parse_args()
    video_path: Path = args.video_path
    output_dir = OUTPUT_ROOT / video_path.stem
    measurements_path = output_dir / "measurements.json"
    pose_csv_path = output_dir / "pose.csv"
    bar_csv_path = output_dir / "bar.csv"
    output_video_path = output_dir / "annotated.mp4"

    if not measurements_path.exists():
        raise FileNotFoundError(f"Missing measurements file: {measurements_path}")
    if not pose_csv_path.exists():
        raise FileNotFoundError(f"Missing pose CSV file: {pose_csv_path}")

    summary = annotate_video(
        video_path=video_path,
        measurements_path=measurements_path,
        pose_csv_path=pose_csv_path,
        output_path=output_video_path,
        bar_csv_path=bar_csv_path if bar_csv_path.exists() else None,
        criteria_path=DEFAULT_CRITERIA_PATH,
    )
    print_summary(summary)


if __name__ == "__main__":
    main()
