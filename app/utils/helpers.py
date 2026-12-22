import json
import math
import os
import uuid
from datetime import date, datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from sqlmodel import Session, select

from app.models.event import Event
from app.models.user import User

NA_SENTINELS = {"N/A", "NA", "NaN", "", None}


def policy_timezone() -> ZoneInfo:
    """Use one calendar for queue selection, limits and learning."""
    return ZoneInfo(os.getenv("POLICY_TIMEZONE", "UTC"))


def _coerce_by_type(value, typ: str):
    if value in NA_SENTINELS:
        return None
    if typ is None:
        return value
    t = typ.lower()
    try:
        if t in ("int", "integer"):
            return int(value)
        if t in ("float", "double", "number"):
            return float(value)
        # leave strings, booleans, etc. as-is
        return value
    except (ValueError, TypeError):
        # if it can't be coerced, store as NULL to avoid bad casts downstream
        return None


def _combine_vars_row(vars_, row):
    out = {}
    for i in range(min(len(vars_), len(row))):
        name = vars_[i].name
        typ = getattr(vars_[i], "type", None)
        out[name] = _coerce_by_type(row[i], typ)
    return out


def _to_naive_utc(dt: datetime) -> datetime:
    """Return a UTC-naive datetime (tzinfo=None) for stable storage/comparison."""
    if dt.tzinfo is None:
        # treat naive input as UTC already
        return dt.replace(tzinfo=None)
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def _aware_utc(dt: datetime) -> datetime:
    return dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _iso_to_utc_aware(dt_str: str) -> datetime:
    dt = datetime.fromisoformat(dt_str)
    if dt.tzinfo is None:
        # treat naive as UTC
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _minutes_since_midnight(dt: datetime) -> int:
    return dt.hour * 60 + dt.minute


def _to_utc(dt: datetime | None) -> datetime | None:
    return _aware_utc(dt) if dt is not None else None


def _parse_uuid_or_none(value: str) -> Optional[uuid.UUID]:
    try:
        return uuid.UUID(value)
    except Exception:
        return None


def _ensure_user(db: Session, user_id: uuid.UUID) -> None:
    user = db.get(User, user_id)
    if user:
        return user
    user = db.exec(select(User).where(User.id == user_id)).first()
    if user:
        return user

    user = User(id=user_id, created_at=datetime.now(timezone.utc), is_deleted=False)
    db.add(user)
    db.flush()
    return user


def _parse_iso_z(dt_str: str) -> datetime:
    """
    Accepts strings that may end with 'Z' or offset; returns timezone-aware UTC datetime.
    """
    # Normalize trailing Z → +00:00 for fromisoformat
    if dt_str.endswith("Z"):
        dt_str = dt_str[:-1] + "+00:00"
    dt = datetime.fromisoformat(dt_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt


def _iso_utc(dt: Optional[datetime]) -> Optional[str]:
    if dt is None:
        return None
    # if naive, treat it as UTC
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def _parse_unix_ms(value: Any) -> Optional[datetime]:
    """Convert Unix epoch milliseconds to a timezone-aware UTC datetime."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    try:
        return datetime.fromtimestamp(value / 1000.0, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def _parse_activity_time(value: Any, fallback_date: str) -> datetime:
    raw = "" if value is None else str(value).strip()
    if not raw:
        raise ValueError("Missing activity timestamp")
    if "T" in raw or " " in raw:
        return _parse_iso_z(raw)
    if not fallback_date:
        raise ValueError("Missing activity date for time-only timestamp")
    suffix = "" if raw.endswith("Z") or "+" in raw or "-" in raw else "Z"
    return _parse_iso_z(f"{fallback_date}T{raw}{suffix}")


def _multiple_row_times(
    row_dict: Dict[str, Any], default_day: Optional[date] = None
) -> Tuple[datetime, datetime]:
    """
    Build start/end UTC datetimes from row fields:
    - accepts full ISO-8601 timestamps in 'start time'/'end time' (with offset or Z)
    - or legacy HH:MM:SS times paired with a YYYY-MM-DD prefix in 'id' or default_day
    """
    rid = str(row_dict.get("id") or "")
    prefix = rid.split("_")[0]
    try:
        date.fromisoformat(prefix)
        fallback_date = prefix
    except ValueError:
        fallback_date = default_day.isoformat() if default_day is not None else ""
    return (
        _parse_activity_time(row_dict.get("start time"), fallback_date),
        _parse_activity_time(row_dict.get("end time"), fallback_date),
    )


def _canon_characteristics(obj: Dict[str, Any]) -> str:
    """
    Canonical JSON for characteristics:
    - sorted keys
    - no whitespace differences (compact separators)
    - stable unicode handling
    """
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _event_exists(
    db: Session,
    user_id: uuid.UUID,
    name: str,
    start: datetime,
    end: Optional[datetime],
    characteristics: Dict[str, Any],
) -> bool:
    start_naive = _to_naive_utc(start)
    end_naive = _to_naive_utc(end) if end is not None else None
    with db.no_autoflush:
        q = (
            select(Event)
            .where(Event.user_id == user_id)
            .where(Event.event_name == name)
            .where(Event.event_start_time == start_naive)
            .where(Event.event_end_time == end_naive)
        )
        rows = db.exec(q).all()
    canon_new = _canon_characteristics(characteristics)

    for ev in rows:
        existing_dict = (
            ev.characteristics if isinstance(ev.characteristics, dict) else {}
        )
        if _canon_characteristics(existing_dict) == canon_new:
            return True
    return False


def _insert_event(
    db: Session,
    user_id: uuid.UUID,
    name: str,
    start: datetime,
    end: datetime,
    characteristics: Dict[str, Any],
    process_id: Optional[uuid.UUID] = None,
) -> Optional[Event]:
    start_naive = _to_naive_utc(start)
    end_naive = _to_naive_utc(end) if end is not None else None
    if _event_exists(db, user_id, name, start, end, characteristics):
        return None

    ev = Event(
        user_id=user_id,
        event_name=name,
        event_start_time=start_naive,
        event_end_time=end_naive,
        characteristics=characteristics,
        process_id=process_id,
    )
    db.add(ev)
    db.flush()
    return ev
