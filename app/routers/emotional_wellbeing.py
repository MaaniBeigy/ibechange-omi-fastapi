from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session

from app.dependencies import get_db
from app.schemas.emotional_wellbeing import EmotionalWellbeingRecord
from app.utils.helpers import (
    _canon_characteristics,
    _combine_vars_row,
    _ensure_user,
    _insert_event,
    _iso_utc,
    _parse_iso_z,
    _parse_unix_ms,
    _parse_uuid_or_none,
    _to_naive_utc,
)

router = APIRouter(prefix="/emotional_wellbeing", tags=["emotional_wellbeing"])


def _extract_sleep_event(
    row_dict: Dict[str, Any],
    *,
    fallback_bounds: Optional[Tuple[datetime, datetime]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Build event payload from a mapped row:
      - name: from 'type_sleep', or 'sleep_summary' when the field is absent
      - start/end: from 'bedtime_start'/'bedtime_end' (ISO with Z/offset),
        falling back to 'sleep_start_time_thryve'/'sleep_end_time_thryve' (unix_ms),
        or envelope bounds for daily summaries
      - characteristics: all other keys except type_sleep, bedtime_start, bedtime_end
    Returns None if required fields are missing/empty.
    """
    event_name = str(row_dict.get("type_sleep", "sleep_summary") or "").strip()
    if not event_name:
        return None

    start_raw = row_dict.get("bedtime_start")
    end_raw = row_dict.get("bedtime_end")
    if start_raw and end_raw:
        start_dt = _parse_iso_z(str(start_raw))
        end_dt = _parse_iso_z(str(end_raw))
    else:
        thryve_start = _parse_unix_ms(row_dict.get("sleep_start_time_thryve"))
        thryve_end = _parse_unix_ms(row_dict.get("sleep_end_time_thryve"))
        if thryve_start is not None and thryve_end is not None:
            start_dt, end_dt = thryve_start, thryve_end
        elif fallback_bounds is not None:
            start_dt, end_dt = fallback_bounds
        else:
            return None

    characteristics = {
        k: v
        for k, v in row_dict.items()
        if k not in ("type_sleep", "bedtime_start", "bedtime_end")
    }
    return {
        "event_name": event_name,
        "start_dt": start_dt,
        "end_dt": end_dt,
        "characteristics": characteristics,
    }


def store_emotional_wellbeing(
    payload: EmotionalWellbeingRecord | List[EmotionalWellbeingRecord], db: Session
):
    """
    Ingests 'emotional_wellbeing' pillar records and inserts into Event.

    Rules:
    - The RCT userid must be an OMI UUID; legacy invalid user_uuid records are skipped.
    - Create user if not existing.
    - singleindicator: take only FIRST row (if any).
      Derive event_name from 'type_sleep', or use 'sleep_summary' when absent.
      Derive times from 'bedtime_start'/'bedtime_end', falling back to
      'sleep_start_time_thryve'/'sleep_end_time_thryve' or envelope bounds.
    - multipleindicators: for each row, derive from bedtime or thryve timestamps.
    - Idempotent on (user_id, event_name, start_time, end_time, characteristics).
    - Also de-duplicate.
    """
    inserted: List[Dict[str, Any]] = []

    records = payload if isinstance(payload, list) else [payload]
    for rec in records:
        if rec.pillar_id != "emotional_wellbeing":
            continue

        user_uuid = _parse_uuid_or_none(rec.user_uuid)
        if not user_uuid:
            continue

        _ensure_user(db, user_uuid)

        # Keep a set of tuples to deduplicate within this single request payload for this user
        # Key uses naive UTC times + canonical characteristics
        seen_keys = set()

        # ------------------------------ singleindicator ------------------------------
        if rec.data.singleindicator and rec.data.singleindicator.rows:
            si = rec.data.singleindicator
            first_row = si.rows[0]
            row_dict = _combine_vars_row(si.vars, first_row)
            try:
                fallback_bounds = rec.envelope_bounds()
                evt = _extract_sleep_event(row_dict, fallback_bounds=fallback_bounds)
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            if evt:
                source = rec.source_metadata()
                if source:
                    evt["characteristics"]["wearable_source"] = source
                start_naive = _to_naive_utc(evt["start_dt"])
                end_naive = _to_naive_utc(evt["end_dt"])
                canon = _canon_characteristics(evt["characteristics"])
                local_key = (
                    user_uuid,
                    evt["event_name"],
                    start_naive,
                    end_naive,
                    canon,
                )
                seen_keys.add(local_key)
                ev = _insert_event(
                    db,
                    user_uuid,
                    name=evt["event_name"],
                    start=evt["start_dt"],
                    end=evt["end_dt"],
                    characteristics=evt["characteristics"],
                    process_id=None,
                )
                if ev:
                    inserted.append(
                        {
                            "user_id": str(user_uuid),
                            "event_name": ev.event_name,
                            "start_time": _iso_utc(ev.event_start_time),
                            "end_time": _iso_utc(ev.event_end_time),
                        }
                    )

        # ----------------------------- multipleindicators ----------------------------
        if rec.data.multipleindicators and rec.data.multipleindicators.rows:
            mi = rec.data.multipleindicators
            for row in mi.rows:
                row_dict = _combine_vars_row(mi.vars, row)
                try:
                    evt = _extract_sleep_event(row_dict)
                except ValueError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error
                if not evt:
                    continue
                source = rec.source_metadata()
                if source:
                    evt["characteristics"]["wearable_source"] = source
                start_naive = _to_naive_utc(evt["start_dt"])
                end_naive = _to_naive_utc(evt["end_dt"])
                canon = _canon_characteristics(evt["characteristics"])
                local_key = (
                    user_uuid,
                    evt["event_name"],
                    start_naive,
                    end_naive,
                    canon,
                )
                if local_key in seen_keys:
                    continue
                seen_keys.add(local_key)

                ev = _insert_event(
                    db,
                    user_uuid,
                    name=evt["event_name"],
                    start=evt["start_dt"],
                    end=evt["end_dt"],
                    characteristics=evt["characteristics"],
                    process_id=None,
                )
                if ev:
                    inserted.append(
                        {
                            "user_id": str(user_uuid),
                            "event_name": ev.event_name,
                            "start_time": _iso_utc(ev.event_start_time),
                            "end_time": _iso_utc(ev.event_end_time),
                        }
                    )

    return {"inserted": inserted}


@router.post("/", status_code=200)
def ingest_emotional_wellbeing(
    payload: EmotionalWellbeingRecord | List[EmotionalWellbeingRecord],
    db: Session = Depends(get_db),
):
    result = store_emotional_wellbeing(payload, db)
    db.commit()
    return result
