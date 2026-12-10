from typing import Any, List, Optional

from pydantic import BaseModel

from app.schemas.wearable import WearableRecord


class IndicatorVar(BaseModel):
    name: str
    type: Optional[str] = None
    unit: Optional[str] = None


class SingleIndicator(BaseModel):
    vars: List[IndicatorVar]
    rows: List[List[Any]]


class MultipleIndicators(BaseModel):
    vars: List[IndicatorVar]
    rows: List[List[Any]]


class EmotionalWellbeingData(BaseModel):
    singleindicator: Optional[SingleIndicator] = None
    multipleindicators: Optional[MultipleIndicators] = None


class EmotionalWellbeingRecord(WearableRecord):
    data: EmotionalWellbeingData
