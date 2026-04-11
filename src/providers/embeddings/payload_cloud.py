from typing import List, Optional

from pydantic import BaseModel


class EMCloudParams(BaseModel):
    model: str
    texts: List[str]


class EMCloudRequest(BaseModel):
    uid: Optional[str] = None  # uid is None for synchronous requests
    provider: str
    use_case_id: str
    embedding_params: EMCloudParams
