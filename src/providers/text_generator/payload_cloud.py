import base64
from typing import Any, Literal, Optional, Union
from typing import List

from pydantic import BaseModel
from pydantic import Field, model_validator

_GOOGLE_PART_MIME_TYPE = Literal[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/bmp",
    "image/webp",
    "image/tiff",
    "image/svg+xml",
]


class AiaasAzureContentPart(BaseModel):
    type: Literal["text", "image_url"]
    text: Optional[str] = None
    image_url: Optional[str] = None
    image_url_detail: Optional[Literal["auto", "low", "high"]] = None


class AiaasAzureContent(BaseModel):
    role: Literal["system", "user", "assistant", "tool", "function"]
    name: Optional[str] = None
    content: List[AiaasAzureContentPart]


class GoogleTextPart(BaseModel):
    text: str


class GoogleDataPart(BaseModel):
    data: str
    mime_type: _GOOGLE_PART_MIME_TYPE

    @model_validator(mode="after")
    def check_data_content(self):
        try:
            base64.b64decode(self.data, validate=True)
        except Exception:
            raise ValueError("data must be a valid base64 encoded string")
        return self


class GoogleUriPart(BaseModel):
    uri: str
    mime_type: _GOOGLE_PART_MIME_TYPE


class GoogleDictPart(BaseModel):
    part_dict: dict[str, Any]


class GoogleFunctionResponse(BaseModel):
    name: str
    """The function name."""

    response: dict[str, Any]
    """The function response."""


class GoogleFunctionPart(BaseModel):
    function_response: Optional[GoogleFunctionResponse] = None
    """Response from a function related to the Google part."""


GooglePart = Union[
    GoogleTextPart, GoogleDataPart, GoogleUriPart, GoogleDictPart, GoogleFunctionPart
]


class GoogleContent(BaseModel):
    role: str
    parts: list[GooglePart] = Field(min_length=1)


class LayerGenerationParams(BaseModel):
    model: str
    messages: List[Union[AiaasAzureContent, GoogleContent]]
    temperature: float
    max_output_tokens: int
    top_p: float
    frequency_penalty: float
    presence_penalty: float
    timeout: float
    stream: bool
    response_format: Literal["text", "json_object"] = "text"


class AzureRequest(BaseModel):
    uid: Optional[str] = None
    provider: Literal["azure"] = "azure"
    use_case_id: str
    generation_params: LayerGenerationParams


class GoogleRequest(BaseModel):
    uid: Optional[str] = None
    provider: Literal["google"] = "google"
    use_case_id: str
    generation_params: LayerGenerationParams
