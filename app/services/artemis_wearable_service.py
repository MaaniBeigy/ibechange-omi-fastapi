"""Transactional ingestion of wearable aggregation messages from Artemis."""

import hashlib
import json
from uuid import UUID

from fastapi import HTTPException
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session

from app.models.artemis import ArtemisInbox
from app.routers.emotional_wellbeing import (
    _extract_sleep_event,
    store_emotional_wellbeing,
)
from app.routers.physical_activity import store_physical_activity
from app.schemas.emotional_wellbeing import EmotionalWellbeingRecord
from app.schemas.physical_activity import PhysicalActivityRecord
from app.services.policy_learning_service import lock_user
from app.utils.helpers import _combine_vars_row


def _validate_sleep_rows(payload: EmotionalWellbeingRecord) -> None:
    try:
        fallback_bounds = payload.envelope_bounds()
    except ValueError as error:
        raise ValueError("Invalid wearable event timestamps") from error
    for indicator, bounds in (
        (payload.data.singleindicator, fallback_bounds),
        (payload.data.multipleindicators, None),
    ):
        if indicator is None:
            continue
        for row in indicator.rows:
            row_dict = _combine_vars_row(indicator.vars, row)
            try:
                event = _extract_sleep_event(row_dict, fallback_bounds=bounds)
            except ValueError as error:
                raise ValueError("Invalid wearable event timestamps") from error
            if event is None:
                raise ValueError(
                    "Sleep records require bedtime_start and bedtime_end, "
                    "thryve sleep times, or envelope bounds"
                )


def process_wearable_message(body: str | dict, message_id: str, db: Session) -> bool:
    """Persist one raw aggregation message and its idempotency key atomically."""
    if not message_id:
        raise ValueError("Artemis message ID is required")
    document = json.loads(body) if isinstance(body, str) else body
    if not isinstance(document, dict):
        raise ValueError("Wearable message must be a JSON object")
    pillar = document.get("pillar_id")
    if pillar == "physical_activity":
        payload = PhysicalActivityRecord.model_validate(document)
        store = store_physical_activity
    elif pillar == "emotional_wellbeing":
        payload = EmotionalWellbeingRecord.model_validate(document)
        store = store_emotional_wellbeing
    else:
        raise ValueError("Unsupported wearable aggregation pillar")
    for indicator in (
        payload.data.singleindicator,
        getattr(payload.data, "multipleindicator", None),
        getattr(payload.data, "multipleindicators", None),
    ):
        if indicator is not None and any(
            len(row) != len(indicator.vars) for row in indicator.rows
        ):
            raise ValueError("Wearable indicator row length does not match vars")
    if pillar == "emotional_wellbeing":
        _validate_sleep_rows(payload)
    try:
        user_id = UUID(payload.user_uuid)
    except (ValueError, TypeError, AttributeError) as error:
        raise ValueError("Wearable userid must be an OMI user UUID") from error
    encoded = json.dumps(document, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    existing = db.get(ArtemisInbox, message_id)
    if existing is not None:
        if existing.body_sha256 != digest:
            raise ValueError("Artemis message ID was reused with a different body")
        return False
    try:
        lock_user(db, user_id)
        db.add(
            ArtemisInbox(message_id=message_id, body_sha256=digest, event_name=pillar)
        )
        store(payload, db)
        db.commit()
    except IntegrityError:
        db.rollback()
        existing = db.get(ArtemisInbox, message_id)
        if existing is None or existing.body_sha256 != digest:
            raise
        return False
    except HTTPException as error:
        db.rollback()
        raise ValueError("Invalid wearable event timestamps") from error
    except Exception:
        db.rollback()
        raise
    return True
