"""Shared envelope for wearable summaries."""

from datetime import date
from typing import Optional
from uuid import UUID

from pydantic import AliasChoices, BaseModel, Field, model_validator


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
