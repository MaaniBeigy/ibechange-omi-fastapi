"""Translate available wearable readings into calibrated policy inputs."""

import math
import os
from datetime import datetime

from sqlmodel import Session, select

from app.models.event import Event
from app.utils.helpers import _aware_utc, _to_naive_utc


def sleep_calibration() -> tuple[float, float] | None:
    """Use the training distribution, expressed in percentage points."""
    mean = os.getenv("POLICY_SLEEP_EFFICIENCY_MEAN_PCT")
    std = os.getenv("POLICY_SLEEP_EFFICIENCY_STD_PCT")
    if mean is None and std is None:
        return None
    try:
        mean, std = float(mean), float(std)
    except (ValueError, TypeError) as error:
        raise ValueError(
            "Both sleep efficiency calibration values are required"
        ) from error
    if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError(
            "Sleep efficiency calibration must be finite with positive std"
        )
    return mean, std


def wearable_observation(db: Session, user_id, now: datetime) -> dict[str, float]:
    """Read the most recent usable, completed sleep summary known by now.

    Without the model's training calibration, preserve its missing-data state.
    Other wearable channels remain at their missing-data defaults.
    """
    calibration = sleep_calibration()
    if calibration is None:
        return {"wearable_present": 0.0}
    now = _aware_utc(now)
    rows = db.exec(
        select(Event)
        .where(
            Event.user_id == user_id,
            Event.event_name == "sleep_summary",
            Event.event_end_time != None,
            Event.event_end_time <= _to_naive_utc(now),
            Event.created_at <= now,
            Event.is_deleted == False,
            Event.is_virtual == False,
        )
        .order_by(Event.event_end_time.desc(), Event.created_at.desc(), Event.id.desc())
    ).all()
    for event in rows:
        data = event.characteristics or {}
        source = data.get("wearable_source") or {}
        completed = source.get("analysiscompletedtime")
        if completed:
            try:
                completed = datetime.fromisoformat(completed.replace("Z", "+00:00"))
                if completed.tzinfo is None or completed.utcoffset() is None:
                    continue
                if _aware_utc(completed) > now:
                    continue
            except (TypeError, ValueError, AttributeError):
                continue
        value = data.get("sleep_efficiency_thryve")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value) or not 0 <= value <= 100:
            continue
        mean, std = calibration
        return {"wearable_present": 1.0, "sleep_efficiency": (value - mean) / std}
    return {"wearable_present": 0.0}
