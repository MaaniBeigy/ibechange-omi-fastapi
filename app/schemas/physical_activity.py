from typing import Optional

from pydantic import AliasChoices, BaseModel, Field

from app.schemas.wearable import IndicatorTable, IndicatorVar, WearableRecord


class SingleIndicator(IndicatorTable):
    pass


class MultipleIndicator(IndicatorTable):
    pass


class PhysicalActivityData(BaseModel):
    singleindicator: Optional[SingleIndicator] = None
    multipleindicator: Optional[MultipleIndicator] = Field(
        default=None,
        validation_alias=AliasChoices("multipleindicator", "multipleindicators"),
    )


class PhysicalActivityRecord(WearableRecord):
    data: PhysicalActivityData
