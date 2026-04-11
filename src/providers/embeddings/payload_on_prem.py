from typing import List

from pydantic import BaseModel


class EMOnPremParams(BaseModel):
    model: str
    input: List[str]
