import time
from typing import List, Dict, Any

from openai import OpenAI, AsyncOpenAI
from pydantic import BaseModel
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.core.configuration.model import ModelParams, ConnectionConfig
from src.core.configuration.output import (
    OutputModel,
    SingleCandidateOutputModel,
    CepiBinaryOutput,
    SiepiBinaryOutput,
)
from src.core.utils.logger import get_logger
from src.providers.text_generator.base_model import LLM, LLMValidationError
from src.providers.text_generator.payload_cloud import AiaasAzureContent
from src.providers.text_generator.payload_on_prem import (
    LLMInterfaceParams,
    LLMInterfaceMessage,
)

logger = get_logger("pro-exp-con")

# Number of retries for any HTTP request
N_RETRY = 5


class LlmOnPrem(LLM):
    """Abstract GPT class to handle text generation using LayerAI API."""

    def __init__(self, model_params: ModelParams, model_connections: ConnectionConfig):
        """
        Initialize the GPT class by loading configurations.

        Args:
            model_params (ModelParams): Path to the model configuration file.
            model_connections (ConnectionConfig): Path to the LayerAI configuration file.
        """
        super().__init__(model_params=model_params, model_connections=model_connections)
        self.api_key = model_connections.api_key

    def get_payload(self, messages: List[AiaasAzureContent]) -> Dict[str, Any]:
        """
        Create a payload for the LayerAI API.

        Args:
            messages (list): A list of messages in the conversation.

        Returns:
            dict: A dictionary containing the payload for the LayerAI API.
        """

        # fixing content as expected by LlmOnPrem (only "role" and "content")
        messages = [
            LLMInterfaceMessage(role=message.role, content=message.content[0].text)
            for message in messages
        ]

        payload_model = LLMInterfaceParams(
            messages=messages,
            model=self.model,
            stream=self.stream,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            logprobs=self.logprobs,
            top_logprobs=self.top_logprobs,
            logit_bias=self.logit_bias,
        )

        return payload_model.model_dump()

    @staticmethod
    def get_stream_output(s):
        output = ""
        for n in s:
            if len(n.choices) == 0 or n.choices[0].delta.content is None:
                continue
            output += n.choices[0].delta.content
        return output

    @staticmethod
    async def get_stream_output_async(s):
        output = ""
        async for n in s:
            if len(n.choices) == 0 or n.choices[0].delta.content is None:
                continue
            output += n.choices[0].delta.content
        return output

    @retry(
        wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY)
    )
    def generate_text(self, messages: List[AiaasAzureContent]) -> str:
        """
        Generate text using GPT asynchronously.

        Args:
            messages (list): A list of conversation messages.

        Returns:
            str: The generated text from the asynchronous request.

        Raises:
            Exception: If there is an error during the request.
        """
        try:
            client = OpenAI(base_url=self.dispatcher_url, api_key=self.api_key)

            payload = self.get_payload(messages=messages)
            time.sleep(1)
            stream = client.chat.completions.create(**payload)
            time.sleep(1)
            response_text = self.get_stream_output(stream)
            return response_text
        except Exception as e:
            logger.error(f"Error during asynchronous text generation: {e}")
            raise

    # @retry(wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY))
    async def generate_text_async(
            self, messages: List[AiaasAzureContent], model: type[BaseModel] | None = None
    ) -> dict:
        """
        Generate text using GPT asynchronously.

        Args:
            messages (list): A list of conversation messages.
            model (BaseModel): pydantic model used to validate the LLM's output
        Returns:
            str: The generated text from the asynchronous request.

        Raises:
            Exception: If there is an error during the request.
        """

        VALIDATOR_MAP = {
            OutputModel: self.validate_answer_with_xai,
            SingleCandidateOutputModel: self.validate_answer_with_xai,
            CepiBinaryOutput: self.validate_answer_binary,
            SiepiBinaryOutput: self.validate_answer_binary,
        }

        try:
            payload = self.get_payload(messages=messages)
            async with AsyncOpenAI(
                    base_url=self.dispatcher_url, api_key=self.api_key, timeout=300
            ) as client:
                response = await client.chat.completions.create(**payload)
                processed_response = VALIDATOR_MAP[model](
                    response=response, model=model
                )
            return processed_response

        except LLMValidationError as e:
            raise e
        except Exception as e:
            raise RuntimeError(f"Error during asynchronous text generation: {e}")
