"""Rules engine evaluating squat measurements against skill/criteria.yaml at runtime."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pipeline.measures import load_criteria
from pipeline.reps import DEFAULT_CRITERIA_PATH

VALID_BAR_POSITIONS = ("low", "high", "not_sure")


def _thresholds_for_criterion(
    criterion_spec: dict[str, Any],
    global_params: dict[str, Any],
) -> list[dict[str, Any]]:
    """Collect every threshold parameter with its value, unit, and origin from criteria.yaml."""
    thresholds: list[dict[str, Any]] = []
    for name, spec in criterion_spec.get("parameters", {}).items():
        thresholds.append(
            {
                "name": name,
                "value": spec["value"],
                "unit": spec.get("unit"),
                "origin": spec["origin"],
            }
        )
    cid = criterion_spec["id"]
    if cid in ("C2", "C3"):
        bconf = global_params["bar_tracking_min_confidence"]
        thresholds.append(
            {
                "name": "bar_tracking_min_confidence",
                "value": bconf["value"],
                "unit": bconf.get("unit"),
                "origin": bconf["origin"],
            }
        )
    if cid in ("C3", "C8"):
        mvfr = global_params["min_valid_frame_ratio"]
        thresholds.append(
            {
                "name": "min_valid_frame_ratio",
                "value": mvfr["value"],
                "unit": mvfr.get("unit"),
                "origin": mvfr["origin"],
            }
        )
    return thresholds


def _evaluate_numeric_rule(
    cid: str,
    value: float,
    params: dict[str, Any],
) -> tuple[str, str | None, str | None]:
    """Evaluate a single numeric measurement against its criterion rule in criteria.yaml."""
    if cid == "C1":
        band = float(params["uncertainty_band"]["value"])
        if value > band:
            return "meets_standard", None, None
        if value < -band:
            return "does_not_meet_standard", None, None
        return (
            "cannot_assess",
            "Hip crease falls within the uncertainty_band around the estimated top of the kneecap.",
            None,
        )

    if cid in ("C2", "C3"):
        tol = float(params["tolerance"]["value"])
        metric = abs(value) if cid == "C2" else value
        return ("meets_standard" if metric <= tol else "does_not_meet_standard"), None, None

    if cid == "C4":
        target = float(params["target"]["value"])
        tol = float(params["tolerance"]["value"])
        if value > target + tol:
            return "does_not_meet_standard", None, "too_vertical"
        if value < target - tol:
            return "does_not_meet_standard", None, "too_horizontal"
        return "meets_standard", None, None

    if cid == "C5":
        tol = float(params["tolerance"]["value"])
        if value > tol:
            return "does_not_meet_standard", None, "chest_first"
        if value < -tol:
            return "does_not_meet_standard", None, "chest_dropped"
        return "meets_standard", None, None

    if cid in ("C6", "C8"):
        tol = float(params["tolerance"]["value"])
        return ("meets_standard" if value <= tol else "does_not_meet_standard"), None, None

    if cid == "C7":
        max_fwd = float(params["max_forward"]["value"])
        if value > max_fwd:
            return "does_not_meet_standard", None, "too_far_forward"
        if value < 0.0:
            return "does_not_meet_standard", None, "knee_behind_toe"
        return "meets_standard", None, None

    if cid == "C9":
        max_dwell = float(params["max_dwell"]["value"])
        return ("meets_standard" if value <= max_dwell else "does_not_meet_standard"), None, None

    raise ValueError(f"Unsupported criterion id for numeric evaluation: {cid}")


def _threshold_margin(cid: str, value: float, params: dict[str, Any]) -> float:
    """Return distance from value to the nearest threshold deciding the verdict."""
    if cid == "C1":
        band = float(params["uncertainty_band"]["value"])
        return min(abs(value - band), abs(value + band))
    if cid in ("C2", "C5"):
        tol = float(params["tolerance"]["value"])
        return min(abs(value - tol), abs(value + tol))
    if cid in ("C3", "C6", "C8"):
        tol = float(params["tolerance"]["value"])
        return abs(value - tol)
    if cid == "C4":
        target = float(params["target"]["value"])
        tol = float(params["tolerance"]["value"])
        return min(abs(value - (target + tol)), abs(value - (target - tol)))
    if cid == "C7":
        max_fwd = float(params["max_forward"]["value"])
        return min(abs(value), abs(value - max_fwd))
    if cid == "C9":
        max_dwell = float(params["max_dwell"]["value"])
        return abs(value - max_dwell)
    raise ValueError(f"Unsupported criterion id for margin computation: {cid}")


def _evaluate_criterion_for_rep(
    criterion_spec: dict[str, Any],
    rep_data: dict[str, Any],
    bar_position: str,
    whole_video_passed: bool,
    whole_video_reasons: list[str],
    preconds_by_id: dict[str, Any],
    global_params: dict[str, Any],
) -> dict[str, Any]:
    """Produce the verdict record for one criterion on one rep."""
    cid = criterion_spec["id"]
    cname = criterion_spec["name"]
    bot_ref = rep_data["bottom_frame"]

    if criterion_spec["side_view"] == "not_assessable":
        return {
            "criterion_id": cid,
            "criterion_name": cname,
            "verdict": "cannot_assess",
            "value": None,
            "unit": None,
            "inputs": [],
            "type": None,
            "timestamp": float(bot_ref["timestamp_s"]),
            "frame": int(bot_ref["frame"]),
            "thresholds_used": [],
            "torso_line": None,
            "reason": criterion_spec["reason"],
        }

    meas = rep_data["measurements"][cid]
    thresholds = _thresholds_for_criterion(criterion_spec, global_params)
    base: dict[str, Any] = {
        "criterion_id": cid,
        "criterion_name": cname,
        "value": meas["value"],
        "unit": meas["unit"],
        "inputs": meas.get("inputs", []),
        "type": meas["type"],
        "timestamp": meas["timestamp"],
        "frame": meas["frame"],
        "thresholds_used": thresholds,
        "torso_line": meas.get("torso_line"),
    }
    if "forward_of_midfoot" in meas:
        base["forward_of_midfoot"] = meas["forward_of_midfoot"]
    if "max_distance_from_midfoot" in meas:
        base["max_distance_from_midfoot"] = meas["max_distance_from_midfoot"]

    if not whole_video_passed:
        return {
            **base,
            "verdict": "cannot_assess",
            "reason": " ".join(whole_video_reasons),
        }

    if criterion_spec.get("precondition") == "bar_position_low" and bar_position == "high":
        return {
            **base,
            "verdict": "cannot_assess",
            "reason": preconds_by_id["bar_position_low"]["if_high_bar"],
        }

    if meas["value"] is None:
        return {
            **base,
            "verdict": "cannot_assess",
            "reason": meas["missing_reason"],
        }

    params = criterion_spec.get("parameters", {})
    numeric_value = float(meas["value"])
    verdict, reason, direction = _evaluate_numeric_rule(cid, numeric_value, params)
    margin = _threshold_margin(cid, numeric_value, params)
    borderline_limit = float(global_params["borderline_margin"][meas["unit"]])
    record: dict[str, Any] = {
        **base,
        "verdict": verdict,
        "margin": margin,
        "borderline": margin < borderline_limit,
        "reason": reason,
    }
    if direction is not None:
        record["direction"] = direction
    if (
        criterion_spec.get("precondition") == "bar_position_low"
        and bar_position == "not_sure"
    ):
        record["note"] = preconds_by_id["bar_position_low"]["if_not_sure"]
    return record


def evaluate_rules(
    measurement_result: dict[str, Any],
    bar_position: str = "not_sure",
    criteria_path: str | Path = DEFAULT_CRITERIA_PATH,
) -> dict[str, Any]:
    """Load criteria.yaml at runtime and evaluate every criterion for every rep."""
    if bar_position not in VALID_BAR_POSITIONS:
        raise ValueError(
            f"bar_position must be one of {VALID_BAR_POSITIONS}, got {bar_position!r}."
        )

    criteria_data = load_criteria(criteria_path)
    global_params = criteria_data["global_parameters"]
    preconds_by_id = {p["id"]: p for p in criteria_data["video_preconditions"]}
    precond_results = measurement_result["precondition_results"]
    whole_video_passed = bool(precond_results["whole_video_passed"])
    whole_video_reasons = list(precond_results.get("whole_video_failure_reasons", []))

    evaluated_reps: list[dict[str, Any]] = []
    for rep_data in measurement_result["reps"]:
        criteria_records = [
            _evaluate_criterion_for_rep(
                criterion_spec=spec,
                rep_data=rep_data,
                bar_position=bar_position,
                whole_video_passed=whole_video_passed,
                whole_video_reasons=whole_video_reasons,
                preconds_by_id=preconds_by_id,
                global_params=global_params,
            )
            for spec in criteria_data["criteria"]
        ]
        evaluated_reps.append(
            {
                "rep": rep_data["rep"],
                "start_of_descent": rep_data["start_of_descent"],
                "bottom_frame": rep_data["bottom_frame"],
                "end_of_early_ascent": rep_data["end_of_early_ascent"],
                "lockout": rep_data["lockout"],
                "criteria": criteria_records,
            }
        )

    return {
        "skill_version": str(criteria_data["skill"]["version"]),
        "video": measurement_result["video"],
        "precondition_results": precond_results,
        "near_side": measurement_result["near_side"],
        "facing_direction": measurement_result["facing_direction"],
        "femur_length": measurement_result["femur_length"],
        "foot_length": measurement_result["foot_length"],
        "bar_position": bar_position,
        "reps": evaluated_reps,
    }
