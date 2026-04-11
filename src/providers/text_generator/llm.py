"""Module to match a job position with a user profile."""

import json
from typing import List, Dict, Any, Union

from pydantic import ValidationError, BaseModel
from tenacity import RetryError, wait_random_exponential, stop_after_attempt, retry

from src.core.configuration.model import Provider
from src.core.utils.logger import get_logger
from src.providers.post_processing_helper import extract_json_from_text
from src.providers.text_cleaning import convert_single_to_double_quotes
from src.providers.text_generator.base_model import LLM
from src.providers.text_generator.cloud import LlmCloud
from src.providers.text_generator.on_prem import LlmOnPrem
from src.providers.text_generator.payload_cloud import (
    AiaasAzureContent,
    AiaasAzureContentPart,
    GoogleContent,
    GoogleTextPart,
)

MATCHING_RETRY = 10

logger = get_logger("pro-exp-con")


def log_after(retry_state):
    logger.warning(
        f"Interrogation: attempt {retry_state.attempt_number}/{MATCHING_RETRY} failed."
    )


class PromptInjectionError(Exception):
    """Exception raised for errors in prompt injection attacks."""

    pass


class ModelInterrogation:
    """TBD"""

    def __init__(
        self,
        llm: Union[LLM, LlmCloud, LlmOnPrem],
        system_prompt: str | None = None,
        user_prompt: str | None = None,
        response_schema: Any = None,
    ):
        """
        TBD

        Args:
            llm: LLM model to use
        """
        self.llm = llm
        self.response_schema = response_schema
        self.provider: Provider = llm.provider
        self.system_prompt = system_prompt
        self.user_prompt = user_prompt

    def build_messages(
        self,
        prompt_details: Dict[str, Union[str, dict]],
        system_prompt: str = None,
        user_prompt: str = None,
    ) -> List[Union[AiaasAzureContent, GoogleContent]]:
        """
        Build the messages payload for the GPT request.
        Returns:
            list: List of messages to be sent to GPT.
        """

        if not system_prompt:
            system_prompt = self.system_prompt
        if not user_prompt:
            user_prompt = self.user_prompt

        user_prompt = user_prompt.format(**prompt_details)

        messages: List[Union[AiaasAzureContent, GoogleContent]] = []

        if self.provider in ["azure", "on_prem"]:
            messages.extend(
                [
                    AiaasAzureContent(
                        role="system",
                        content=[
                            AiaasAzureContentPart(type="text", text=system_prompt)
                        ],
                    ),
                    AiaasAzureContent(
                        role="user",
                        content=[AiaasAzureContentPart(type="text", text=user_prompt)],
                    ),
                ]
            )
        elif self.provider == "google":
            messages.extend(
                [
                    GoogleContent(
                        role="user", parts=[GoogleTextPart(text=system_prompt)]
                    ),
                    GoogleContent(
                        role="user",
                        parts=[GoogleTextPart(text=user_prompt)],
                    ),
                ]
            )
        else:
            raise NotImplementedError(
                f"Cannot build messages for provider {self.provider}"
            )

        return messages

    def formatting_answer(self, input_text: str) -> dict:
        try:
            response: dict = extract_json_from_text(input_text=input_text)
        except json.JSONDecodeError as e:
            # Try fixing the JSON only for specific error
            if "Expecting property name enclosed in double quotes" in str(e):
                fixed_text = convert_single_to_double_quotes(text=input_text)
                # try to parse, calling itself
                response: dict = self.formatting_answer(input_text=fixed_text)
            else:
                raise json.JSONDecodeError(
                    f"LLM response: {e}. Response text: {input_text}", "ciao", 0
                )
        except ValidationError as e:
            raise ValueError(
                f"Unexpected JSON structure provided by LLM: {e}. Response text: {input_text}"
            )
        except Exception as e:
            raise ValueError(
                f"Error converting LLM response: {e}. Response text: {input_text}"
            )
        return response

    @retry(
        wait=wait_random_exponential(min=1, max=50),
        stop=stop_after_attempt(MATCHING_RETRY),
        after=log_after,
    )
    async def interrogation(
        self, prompt_details: Dict[str, Any], model: type[BaseModel] | None = None
    ) -> dict:
        """ """

        messages = self.build_messages(prompt_details=prompt_details)

        # Interrogating the LLM
        try:
            response_text = await self.llm.generate_text_async(
                messages=messages, model=model
            )
        except RetryError as e:
            raise ConnectionError(
                f"Asynchronous request failed despite {MATCHING_RETRY} attempts. Error: {e}"
            )
        except Exception as e:
            raise ConnectionError(f"Error during asynchronous request: {e}")

        return response_text

    async def launcher(
        self, prompt_details: Dict[str, Any], model: type[BaseModel] | None = None
    ):
        """
        Fill me with description
        """
        try:
            evaluation = await self.interrogation(
                prompt_details=prompt_details, model=model
            )
            return evaluation

        except RetryError as e:
            msg = (
                f"PI failed despite {MATCHING_RETRY} retries. "
                f"Error: {e}\nLast exception: {e.last_attempt.exception()}"
            )
            raise PromptInjectionError(msg) from e

        except json.JSONDecodeError as e:
            msg = f"Error extracting JSON from LLM response while performing PI: {e}"
            raise PromptInjectionError(msg) from e

        except ValidationError as e:
            msg = (
                f"Error validating LLM response. "
                f"Unexpected JSON structure provided while performing PI: {e}."
            )
            raise PromptInjectionError(msg) from e

        except Exception as e:
            msg = f"Error during PI: {e}"
            raise PromptInjectionError(msg) from e
