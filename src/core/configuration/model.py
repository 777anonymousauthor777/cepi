from enum import StrEnum
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict, Field


class LLM(StrEnum):
    gpt = "GPT"
    gemini = "GEMINI"
    llama = "LLAMA"
    mixtral = "MIXTRAL"
    qwen2 = "QWEN2"
    qwen3 = "QWEN3"
    gemma = "GEMMA"


class EM(StrEnum):
    qwen = "QWEN"


class Provider(StrEnum):
    azure = "azure"
    google = "google"
    on_prem = "on_prem"


class ModelParams(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)
    stream: bool = Field(..., alias="STREAM")
    max_tokens: int = Field(..., alias="MAX_TOKENS")
    temperature: float = Field(..., alias="TEMPERATURE")
    top_p: float = Field(..., alias="TOP_P")
    frequency_penalty: float = Field(..., alias="FREQUENCY_PENALTY")
    presence_penalty: float = Field(..., alias="PRESENCE_PENALTY")
    timeout: int = Field(..., alias="TIMEOUT")
    logprobs: bool = Field(..., alias="LOGPROBS")
    top_logprobs: int = Field(..., alias="TOP_LOGPROBS")
    logit_bias: Dict[str, int] = Field(..., alias="LOGIT_BIAS")

class ConnectionConfig(BaseModel):
    dispatcher_url: str = Field(..., alias="DISPATCHER_URL")
    api_key: str | None = Field(None, alias="API_KEY")
    model_id: str = Field(..., alias="MODEL")
    provider: Provider = Field(..., alias="PROVIDER")
    # only valid for layer
    generation_path: Optional[str] = Field(None, alias="GENERATION_PATH")
    use_case_id: Optional[str] = Field(None, alias="USE_CASE_ID")
    response_format: Optional[str] = Field(None, alias="RESPONSE_FORMAT")
    init_response_path: Optional[str] = Field(None, alias="INIT_RESPONSE_PATH")
    generation_path_async: Optional[str] = Field(None, alias="GENERATION_PATH_ASYNC")
    get_response_status_path: Optional[str] = Field(
        None, alias="GET_RESPONSE_STATUS_PATH"
    )
    retrieve_response_path: Optional[str] = Field(None, alias="RETRIEVE_RESPONSE_PATH")


class EmbeddingConfig(BaseModel):
    alias: EM
    connection: ConnectionConfig


class LLMConfig(BaseModel):
    alias: LLM
    connection: ConnectionConfig
    params: ModelParams
    cepi_prompts: Dict[str, str]
    siepi_prompts: dict[str, str]
