from typing import List, Dict

from pydantic import BaseModel, ConfigDict


class LLMInterfaceMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    role: str
    content: str


class LLMInterfaceParams(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    model: str
    messages: List[LLMInterfaceMessage]
    temperature: float
    max_tokens: int
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    stream: bool
    logprobs: bool
    top_logprobs: int
    logit_bias: Dict[str, int]
