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


class MultipleIndicator(BaseModel):
    vars: List[IndicatorVar]
    rows: List[List[Any]]


class PhysicalActivityData(BaseModel):
    singleindicator: Optional[SingleIndicator] = None
    multipleindicator: Optional[MultipleIndicator] = None


class PhysicalActivityRecord(WearableRecord):
    data: PhysicalActivityData
