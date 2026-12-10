import json
import uuid
from datetime import datetime, time, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlmodel import Session, select

from app.dependencies import get_db
from app.models.event import Event
from app.models.user import User
from app.schemas.physical_activity import IndicatorVar, PhysicalActivityRecord
from app.utils.helpers import (
    _ensure_user,
    _insert_event,
    _iso_utc,
    _multiple_row_times,
    _parse_iso_z,
    _parse_uuid_or_none,
)

INTENSITY_TO_EVENT = {
    "low": "low_intensity_physical_activity",
    "medium": "medium_intensity_physical_activity",
    "high": "high_intensity_physical_activity",
}


def _combine_vars_row(vars_: List[IndicatorVar], row: List[Any]) -> Dict[str, Any]:
    return {vars_[i].name: row[i] for i in range(min(len(vars_), len(row)))}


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
        'low'|'medium'|'high' will be put into '{intensity}_intensity_physical_activity'
      Times: derive using 'id' (YYYY-MM-DD_*) + 'start time'/'end time'.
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

            if rec.source_metadata():
                characteristics["wearable_source"] = rec.source_metadata()
            if rec.start_date and rec.end_date:
                start_dt = _parse_iso_z(rec.start_date)
                end_dt = _parse_iso_z(rec.end_date)
            elif rec.day and rec.start_date is None and rec.end_date is None:
                zone = timezone.utc
                start_dt = datetime.combine(rec.day, time.min, tzinfo=zone)
                end_dt = datetime.combine(
                    rec.day + timedelta(days=1), time.min, tzinfo=zone
                )
            else:
                raise HTTPException(
                    status_code=422,
                    detail="Supply both starttime and endtime, or day with both null",
                )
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
                intensity = str(row_dict.get("type activity", "")).strip().lower()
                event_name = INTENSITY_TO_EVENT.get(intensity, "physical_activity")

                # event times from 'id' date + 'start time'/'end time'
                start_dt, end_dt = _multiple_row_times(row_dict)

                characteristics = {
                    "average MET": row_dict.get("average MET"),
                    "duration": row_dict.get("duration"),
                    "mean heart rate": row_dict.get("mean heart rate"),
                }

                if rec.source_metadata():
                    characteristics["wearable_source"] = rec.source_metadata()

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
