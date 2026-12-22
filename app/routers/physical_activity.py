from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session

from app.dependencies import get_db
from app.schemas.physical_activity import PhysicalActivityRecord
from app.utils.helpers import (
    _combine_vars_row,
    _ensure_user,
    _insert_event,
    _iso_utc,
    _multiple_row_times,
    _parse_uuid_or_none,
)

INTENSITY_TO_EVENT = {
    "low": "low_intensity_physical_activity",
    "light": "low_intensity_physical_activity",
    "medium": "medium_intensity_physical_activity",
    "moderate": "medium_intensity_physical_activity",
    "high": "high_intensity_physical_activity",
    "vigorous": "high_intensity_physical_activity",
}

MULTIPLE_META_KEYS = {
    "start time",
    "end time",
    "type activity",
    "id",
    "average MET",
    "duration",
    "mean heart rate",
}

router = APIRouter(prefix="/physical_activity", tags=["physical_activity"])


def store_physical_activity(
    payload: PhysicalActivityRecord | List[PhysicalActivityRecord], db: Session
):
    """
    Ingests 'physical_activity' pillar records and inserts into Event, idempotent-ly.

    Rules:
    - The RCT userid must be an OMI UUID; legacy invalid user_uuid records are skipped.
    - Create user if not existing.
    - singleindicator: take only FIRST row (if any), map `vars` to that row.
      Event name: 'physical_activity_summary'; null times use the UTC calendar day.
    - multipleindicator: for each row, map `vars` to row dict. Event name is derived from 'type activity':
        'low'|'light', 'medium'|'moderate', 'high'|'vigorous' map to '{intensity}_intensity_physical_activity'
      Times: accept ISO-8601 timestamps or legacy 'id' (YYYY-MM-DD_*) + HH:MM:SS.
    - Idempotent on (user_id, name, start_time, end_time, characteristics).
    """
    inserted: List[Dict[str, Any]] = []

    records = payload if isinstance(payload, list) else [payload]
    for rec in records:
        if rec.pillar_id != "physical_activity":
            continue

        user_uuid = _parse_uuid_or_none(rec.user_uuid)
        if not user_uuid:  # Skip invalid user IDs
            continue

        _ensure_user(db, user_uuid)  # make sure user exists

        # ------------------------------ singleindicator ------------------------------
        if rec.data.singleindicator and rec.data.singleindicator.rows:
            si = rec.data.singleindicator
            first_row = si.rows[0]  # only the first row
            characteristics = _combine_vars_row(si.vars, first_row)

            source = rec.source_metadata()
            if source:
                characteristics["wearable_source"] = source
            try:
                bounds = rec.envelope_bounds()
            except ValueError as error:
                raise HTTPException(status_code=422, detail=str(error)) from error
            if bounds is None:
                raise HTTPException(
                    status_code=422,
                    detail="Supply both starttime and endtime, or day with both null",
                )
            start_dt, end_dt = bounds
            ev = _insert_event(
                db,
                user_uuid,
                name="physical_activity_summary",
                start=start_dt,
                end=end_dt,
                characteristics=characteristics,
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

        # ----------------------------- multipleindicator -----------------------------
        if rec.data.multipleindicator and rec.data.multipleindicator.rows:
            mi = rec.data.multipleindicator
            for row in mi.rows:
                row_dict = _combine_vars_row(mi.vars, row)

                # event name from 'type activity'
                intensity = str(row_dict.get("type activity") or "").strip().lower()
                event_name = INTENSITY_TO_EVENT.get(intensity, "physical_activity")

                # event times from ISO timestamps or legacy 'id' date + HH:MM:SS
                try:
                    start_dt, end_dt = _multiple_row_times(
                        row_dict, default_day=rec.day
                    )
                except ValueError as error:
                    raise HTTPException(status_code=422, detail=str(error)) from error

                characteristics = {
                    "average MET": row_dict.get("average MET"),
                    "duration": row_dict.get("duration"),
                    "mean heart rate": row_dict.get("mean heart rate"),
                }
                for key, value in row_dict.items():
                    if key not in MULTIPLE_META_KEYS:
                        characteristics[key] = value

                source = rec.source_metadata()
                if source:
                    if row_dict.get("id"):
                        source = {**source, "activity_id": row_dict["id"]}
                    characteristics["wearable_source"] = source

                ev = _insert_event(
                    db,
                    user_uuid,
                    name=event_name,
                    start=start_dt,
                    end=end_dt,
                    characteristics=characteristics,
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
def ingest_physical_activity(
    payload: PhysicalActivityRecord | List[PhysicalActivityRecord],
    db: Session = Depends(get_db),
):
    result = store_physical_activity(payload, db)
    db.commit()
    return result
