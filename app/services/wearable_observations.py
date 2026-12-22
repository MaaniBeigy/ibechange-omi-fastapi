"""Translate available wearable readings into calibrated policy inputs."""

import math
import os
from datetime import datetime

from sqlmodel import Session, select

from app.models.event import Event
from app.utils.helpers import _aware_utc, _to_naive_utc


def _channel_calibration(
    mean_var: str, std_var: str, label: str
) -> tuple[float, float] | None:
    mean = os.getenv(mean_var)
    std = os.getenv(std_var)
    if mean is None and std is None:
        return None
    try:
        mean_value, std_value = float(mean), float(std)
    except (ValueError, TypeError) as error:
        raise ValueError(f"Both {label} calibration values are required") from error
    if not math.isfinite(mean_value) or not math.isfinite(std_value) or std_value <= 0:
        raise ValueError(
            f"{label.capitalize()} calibration must be finite with positive std"
        )
    return mean_value, std_value


def sleep_calibration() -> tuple[float, float] | None:
    """Use the training distribution, expressed in percentage points."""
    return _channel_calibration(
        "POLICY_SLEEP_EFFICIENCY_MEAN_PCT",
        "POLICY_SLEEP_EFFICIENCY_STD_PCT",
        "sleep efficiency",
    )


def steps_calibration() -> tuple[float, float] | None:
    """Use the training distribution for daily step counts."""
    return _channel_calibration("POLICY_STEPS_MEAN", "POLICY_STEPS_STD", "steps")


def activity_score_calibration() -> tuple[float, float] | None:
    """Use the training distribution for daily activity scores."""
    return _channel_calibration(
        "POLICY_ACTIVITY_SCORE_MEAN",
        "POLICY_ACTIVITY_SCORE_STD",
        "activity score",
    )


def _analysis_available(data: dict, now: datetime) -> bool:
    source = data.get("wearable_source") or {}
    completed = source.get("analysiscompletedtime")
    if isinstance(completed, str):
        completed = completed.strip()
    if not completed:
        return True
    try:
        parsed = datetime.fromisoformat(completed.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return False
        return _aware_utc(parsed) <= now
    except (TypeError, ValueError, AttributeError):
        return False


def _latest_events(db: Session, user_id, event_name: str, now: datetime) -> list[Event]:
    return db.exec(
        select(Event)
        .where(
            Event.user_id == user_id,
            Event.event_name == event_name,
            Event.event_end_time != None,
            Event.event_end_time <= _to_naive_utc(now),
            Event.created_at <= now,
            Event.is_deleted == False,
            Event.is_virtual == False,
        )
        .order_by(Event.event_end_time.desc(), Event.created_at.desc(), Event.id.desc())
    ).all()


def _latest_metric(
    rows: list[Event],
    keys: tuple[str, ...],
    now: datetime,
    lower: float,
    upper: float | None = None,
) -> float | None:
    for event in rows:
        data = event.characteristics or {}
        if not _analysis_available(data, now):
            continue
        for key in keys:
            value = data.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if not math.isfinite(value) or value < lower:
                continue
            if upper is not None and value > upper:
                continue
            return float(value)
    return None


def wearable_observation(db: Session, user_id, now: datetime) -> dict[str, float]:
    """Read the most recent usable, completed wearable summaries known by now.

    Without the model's training calibration for a channel, preserve its
    missing-data state. Unconfigured or missing channels stay at zero.
    """
    sleep_cal = sleep_calibration()
    steps_cal = steps_calibration()
    activity_cal = activity_score_calibration()
    if sleep_cal is None and steps_cal is None and activity_cal is None:
        return {"wearable_present": 0.0}
    now = _aware_utc(now)
    observation: dict[str, float] = {}
    if sleep_cal is not None:
        sleep_rows = _latest_events(db, user_id, "sleep_summary", now)
        value = _latest_metric(
            sleep_rows, ("sleep_efficiency_thryve", "efficiency"), now, 0.0, 100.0
        )
        if value is not None:
            mean, std = sleep_cal
            observation["sleep_efficiency"] = (value - mean) / std
    if steps_cal is not None or activity_cal is not None:
        activity_rows = _latest_events(db, user_id, "physical_activity_summary", now)
        if steps_cal is not None:
            value = _latest_metric(activity_rows, ("steps",), now, 0.0)
            if value is not None:
                mean, std = steps_cal
                observation["steps"] = (value - mean) / std
        if activity_cal is not None:
            value = _latest_metric(activity_rows, ("score",), now, 0.0, 100.0)
            if value is not None:
                mean, std = activity_cal
                observation["activity_score"] = (value - mean) / std
    if not observation:
        return {"wearable_present": 0.0}
    return {"wearable_present": 1.0, **observation}
