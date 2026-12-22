"""Shared envelope for wearable summaries."""

from datetime import date, datetime, time, timedelta, timezone
from typing import Any, List, Optional, Tuple
from uuid import UUID

from pydantic import AliasChoices, BaseModel, Field, field_validator, model_validator

from app.utils.helpers import _parse_iso_z


class IndicatorVar(BaseModel):
    name: str
    type: Optional[str] = None
    unit: Optional[str] = None


class IndicatorTable(BaseModel):
    vars: List[IndicatorVar]
    rows: List[List[Any]]


class WearableRecord(BaseModel):
    user_uuid: str = Field(validation_alias=AliasChoices("userid", "user_uuid"))
    pillar_id: str
    dataid: Optional[str] = None
    day: Optional[date] = None
    start_date: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("starttime", "start_date")
    )
    end_date: Optional[str] = Field(
        default=None, validation_alias=AliasChoices("endtime", "end_date")
    )
    analysiscompletedtime: Optional[str] = None

    @field_validator("start_date", "end_date", mode="before")
    @classmethod
    def blank_time_as_none(cls, value):
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @model_validator(mode="before")
    @classmethod
    def validate_source_user(cls, value):
        if isinstance(value, dict) and "userid" in value:
            try:
                UUID(str(value["userid"]))
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(
                    "userid must be an OMI user UUID; external IDs require a mapping"
                ) from error
        return value

    def envelope_bounds(self) -> Optional[Tuple[datetime, datetime]]:
        """Resolve UTC start/end bounds from explicit starttime/endtime or day."""
        if self.start_date and self.end_date:
            return _parse_iso_z(self.start_date), _parse_iso_z(self.end_date)
        if self.day and self.start_date is None and self.end_date is None:
            start_dt = datetime.combine(self.day, time.min, tzinfo=timezone.utc)
            end_dt = datetime.combine(
                self.day + timedelta(days=1), time.min, tzinfo=timezone.utc
            )
            return start_dt, end_dt
        return None

    def source_metadata(self) -> dict:
        return {
            key: value.isoformat() if isinstance(value, date) else value
            for key, value in {
                "dataid": self.dataid,
                "day": self.day,
                "analysiscompletedtime": self.analysiscompletedtime,
            }.items()
            if value is not None
        }
