from typing import Optional

from pydantic import AliasChoices, BaseModel, Field

from app.schemas.wearable import IndicatorTable, IndicatorVar, WearableRecord


class SingleIndicator(IndicatorTable):
    pass


class MultipleIndicators(IndicatorTable):
    pass


class EmotionalWellbeingData(BaseModel):
    singleindicator: Optional[SingleIndicator] = None
    multipleindicators: Optional[MultipleIndicators] = Field(
        default=None,
        validation_alias=AliasChoices("multipleindicators", "multipleindicator"),
    )


class EmotionalWellbeingRecord(WearableRecord):
    data: EmotionalWellbeingData
