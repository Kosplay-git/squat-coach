"""Run the full squat assessment pipeline and write outputs/<video>/measurements.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.bar import track_bar
from pipeline.measures import compute_measurements
from pipeline.pose import extract_pose
from pipeline.reps import DEFAULT_CRITERIA_PATH, analyze_reps
from pipeline.rules import VALID_BAR_POSITIONS, evaluate_rules

OUTPUT_ROOT = PROJECT_ROOT / "outputs"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the squat assessment script."""
    parser = argparse.ArgumentParser(
        description="Run pose, reps, optional bar tracking, measurements, and rules engine."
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
    parser.add_argument(
        "--bar-position",
        choices=list(VALID_BAR_POSITIONS),
        default="not_sure",
        help="Bar placement on the back: low, high, or not_sure (default: not_sure).",
    )
    return parser.parse_args()


def _format_cell(criterion_record: dict[str, Any]) -> str:
    """Format a criterion verdict and optional numeric value for table display."""
    verdict = criterion_record["verdict"]
    val = criterion_record.get("value")
    if val is None:
        return verdict
    unit = criterion_record.get("unit") or ""
    short_unit = {
        "femur_length": "fl",
        "foot_length": "ft",
        "degrees": "deg",
        "seconds": "s",
    }.get(unit, unit)
    mark = "*" if criterion_record.get("borderline") else ""
    return f"{verdict}{mark} ({val:.2f} {short_unit})".strip()


def print_assessment_table(assessment: dict[str, Any]) -> None:
    """Print video metadata, precondition status, and a verdict table by rep and criterion."""
    print(f"Skill version: {assessment['skill_version']}")
    print(f"Video: {assessment['video']}")
    print(
        f"Near side: {assessment['near_side']}, "
        f"Facing: {assessment['facing_direction']}, "
        f"Bar position: {assessment['bar_position']}"
    )
    femur = assessment["femur_length"]
    foot = assessment["foot_length"]
    print(
        f"Femur length: {femur['value']:.2f} {femur['unit']} ({femur['type']}), "
        f"Foot length: {foot['value']:.2f} {foot['unit']} ({foot['type']})"
    )

    print("Preconditions:")
    for check in assessment["precondition_results"]["checks"]:
        status = check.get("status")
        if status is None:
            status = "PASS" if check["passed"] else "FAIL"
        detail = check.get("reason") or check.get("note") or ""
        suffix = f" - {detail}" if detail else ""
        print(f"  {check['id']:<20} {status}{suffix}")

    reps = assessment["reps"]
    if not reps:
        print("No reps detected.")
        return

    rep_headers = [f"Rep {r['rep']}" for r in reps]
    rows: list[list[str]] = []
    num_criteria = len(reps[0]["criteria"])
    for idx in range(num_criteria):
        first = reps[0]["criteria"][idx]
        row = [first["criterion_id"], first["criterion_name"]]
        for rep in reps:
            row.append(_format_cell(rep["criteria"][idx]))
        rows.append(row)

    headers = ["ID", "Criterion"] + rep_headers
    widths = [
        max(len(headers[col]), *(len(r[col]) for r in rows))
        for col in range(len(headers))
    ]
    header_line = " | ".join(headers[c].ljust(widths[c]) for c in range(len(headers)))
    sep_line = "-+-".join("-" * widths[c] for c in range(len(headers)))
    print()
    print(header_line)
    print(sep_line)
    for r in rows:
        print(" | ".join(r[c].ljust(widths[c]) for c in range(len(headers))))


def run_assessment(
    video_path: Path,
    bar_xy: tuple[float, float] | None = None,
    bar_position: str = "not_sure",
    criteria_path: Path = DEFAULT_CRITERIA_PATH,
    output_root: Path = OUTPUT_ROOT,
) -> tuple[dict[str, Any], Path]:
    """Execute the full assessment pipeline and write measurements.json."""
    output_dir = output_root / video_path.stem
    output_json_path = output_dir / "measurements.json"

    frames = extract_pose(video_path)
    rep_analysis = analyze_reps(frames, criteria_path)

    bar_frames: list[dict[str, Any]] | None = None
    if bar_xy is not None:
        bar_frames = track_bar(
            video_path,
            bar_xy[0],
            bar_xy[1],
            criteria_path,
            pose_frames=frames,
            near_side=rep_analysis["near_side"],
            femur_length=rep_analysis["femur_length"]["value"],
            snap_output_path=output_dir / "bar_snap.png",
        )

    measurements = compute_measurements(
        frames=frames,
        rep_analysis=rep_analysis,
        bar_frames=bar_frames,
        bar_position=bar_position,
        video_path=video_path,
        criteria_path=criteria_path,
    )
    assessment = evaluate_rules(
        measurements, bar_position=bar_position, criteria_path=criteria_path
    )

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(assessment, f, indent=2)

    return assessment, output_json_path


def main() -> None:
    """CLI entrypoint for running squat assessment on a video."""
    args = parse_args()
    bar_xy = (args.bar[0], args.bar[1]) if args.bar is not None else None
    assessment, output_json_path = run_assessment(
        video_path=args.video_path,
        bar_xy=bar_xy,
        bar_position=args.bar_position,
    )
    print(f"Saved measurements JSON: {output_json_path}")
    print_assessment_table(assessment)


if __name__ == "__main__":
    main()
