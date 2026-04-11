import json
import re
from abc import abstractmethod
from typing import List, Union

from openai import BaseModel
from pydantic import ValidationError

from src.core.configuration.model import ModelParams, ConnectionConfig
from src.core.configuration.output import OutputModel, CepiBinaryOutput, SiepiBinaryOutput
from src.providers.text_generator.payload_cloud import AiaasAzureContent


class LLMValidationError(Exception):
    pass


class LLM:
    def __init__(self, model_params: ModelParams, model_connections: ConnectionConfig):
        # connection
        self.model = model_connections.model_id
        self.dispatcher_url = model_connections.dispatcher_url
        self.provider = model_connections.provider

        # connection for layerAI
        self.text_generation_url = model_connections.generation_path
        self.init_response_url = model_connections.init_response_path
        self.text_generation_url_async = model_connections.generation_path_async
        self.get_response_status_url = model_connections.get_response_status_path
        self.retrieve_response_url = model_connections.retrieve_response_path
        self.response_format = model_connections.response_format
        self.use_case_id = model_connections.use_case_id

        # params
        self.temperature = model_params.temperature
        self.top_p = model_params.top_p
        self.frequency_penalty = model_params.frequency_penalty
        self.presence_penalty = model_params.presence_penalty
        self.max_tokens = model_params.max_tokens
        self.stream = model_params.stream
        self.timeout = model_params.timeout
        self.logprobs = model_params.logprobs
        self.top_logprobs = model_params.top_logprobs
        self.logit_bias = model_params.logit_bias

        # additional
        self.verify = False

    def validate_answer_binary(
            self, response, model
    ) -> Union[CepiBinaryOutput, SiepiBinaryOutput]:
        to_validate = {
            "raw_answer": response.choices[0].message.content,
            "raw_logprob": None,
            "top_logprobs": None,
        }
        if self.logprobs:
            to_validate["raw_logprob"] = response.choices[0].logprobs.content[0].logprob
            to_validate["top_logprobs"] = (
                response.choices[0].logprobs.content[0].top_logprobs
            )
        return model(**to_validate)

    # TODO: to be fixed
    @staticmethod
    def validate_answer_with_xai(
        response,
        escaping_char: str = "<start output>",
    ) -> OutputModel:
        content = response.choices[0].message.content
        try:
            content = content.lower()
            if escaping_char in content and "<end output>" in content:
                cleaned_text = content[content.index(escaping_char):]
                cleaned_text = cleaned_text.replace(escaping_char, "")
                cleaned_text = cleaned_text[
                    : cleaned_text.index("<end output>")
                ].strip()
            else:
                regex_pattern = r"(?s)^.*?```(?:json)?\s*|\s*```.*$"
                cleaned_text = re.sub(regex_pattern, "", content)
                cleaned_text = cleaned_text.replace("\n", "")
                cleaned_text = cleaned_text.replace('\\"', "")
                cleaned_text = cleaned_text.replace("\\", "")
            json_content = json.loads(cleaned_text)
            return OutputModel.validate(json_content)
        except ValidationError as e:
            raise LLMValidationError(f"Error validating LLM output... {e}")

    @abstractmethod
    def generate_text(self, messages: List[AiaasAzureContent]):
        pass

    @abstractmethod
    def generate_text_async(
        self, messages: List[AiaasAzureContent], model: type[BaseModel] | None = None
    ):
        pass

    @abstractmethod
    def get_payload(self, messages: List[AiaasAzureContent]):
        pass
