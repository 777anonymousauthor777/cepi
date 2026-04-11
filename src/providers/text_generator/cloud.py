import asyncio
import json
import logging
import os
from typing import List, Dict, Any, Union

import requests
import urllib3
from dotenv import dotenv_values
from pydantic import BaseModel
from requests.exceptions import HTTPError, RequestException, Timeout
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.core.configuration.model import ModelParams, ConnectionConfig
from src.providers.auth_helper import get_jwt_token
from src.providers.text_generator.base_model import LLM, LLMValidationError
from src.providers.text_generator.payload_cloud import (
    AzureRequest,
    AiaasAzureContent,
    GoogleContent,
    GoogleRequest,
    LayerGenerationParams,
)

urllib3.disable_warnings(category=urllib3.exceptions.InsecureRequestWarning)

# Number of retries for any HTTP request
N_RETRY = 5


class LlmCloud(LLM):
    """Abstract GPT class to handle text generation using LayerAI API."""

    def __init__(self, model_params: ModelParams, model_connections: ConnectionConfig):
        """
        Initialize the GPT class by loading configurations.

        Args:
            model_params (ModelParams): parameters of the LLM.
            model_connections (ConnectionConfig): connections params for the LLM.
        """

        super().__init__(model_params=model_params, model_connections=model_connections)

        # Load environment variables from .env
        env_file = os.path.join(os.environ["DS_CONF_DIR"], ".env")
        self.app_keys = dotenv_values(env_file)

        if self.provider == "google":
            self.client_id = self.app_keys["client_id_google"]
            self.client_secret = self.app_keys["client_secret_google"]
        elif self.provider == "azure":
            self.client_id = self.app_keys["client_id_azure"]
            self.client_secret = self.app_keys["client_secret_azure"]
        else:
            raise NotImplementedError(f"Provider {self.provider} not supported")

        self.api_gateway_endpoints: dict = {
            "test": self.app_keys["api_gateway_endpoints_test"],
            "prod": self.app_keys["api_gateway_endpoints_prod"],
        }
        self.scope = self.app_keys["scope"]

    @retry(
        wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY)
    )
    def generate_text(self, messages: List[AiaasAzureContent]) -> str:
        """
        Generate text using GPT synchronously.

        Args:
            messages (list): A list of conversation messages.

        Returns:
            str: The generated text.

        Raises:
            Exception: If there is an error during the request.
        """
        payload = self.get_payload(messages=messages)
        try:
            response = self.send_request(payload)
            response_text = response.json()["texts"][0]
            return response_text
        except Timeout as e:
            logging.warning(f"Synchronous request timed out: {e}")
            raise TimeoutError(f"Synchronous request timed out: {e}")
        except HTTPError as e:
            logging.error(f"HTTP error during synchronous text generation: {e}")
            raise
        except RequestException as e:
            logging.error(f"Request exception during synchronous text generation: {e}")
            raise
        except Exception as e:
            logging.error(f"Unexpected error during synchronous text generation: {e}")
            raise

    @retry(
        wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY)
    )
    async def generate_text_async(
        self,
        messages: List[Union[AiaasAzureContent, GoogleContent]],
        model: BaseModel = None,
    ) -> dict:
        """
        Generate text using GPT asynchronously.

        Args:
            messages (list): A list of conversation messages.
            model (BaseModel): pydantic model used to validate the output
        Returns:
            str: The generated text from the asynchronous request.

        Raises:
            Exception: If there is an error during the request.
        """
        try:
            uid = self.initiate_async_request()
            payload = self.get_payload(messages=messages, uid=uid)
            self.send_async_request(payload)
            response_text = await self.wait_for_response(uid)
            # FIXME: this part is deprecated because does not manage CepiBinaryOutput nor SiepiBinaryOutput
            response_text = self.validate_answer_with_xai(
                content=response_text, model=model
            )
            return response_text
        except LLMValidationError as e:
            raise e
        except Exception as e:
            raise RuntimeError(f"Error during asynchronous text generation: {e}")

    def get_payload(
            self,
            messages: List[Union[AiaasAzureContent, GoogleContent]],
            uid: Union[str, None] = None,
    ) -> Dict[str, Any]:
        """
        Create a payload for the LayerAI API.

        Args:
            messages (list): A list of messages in the conversation.
            uid (str, optional): UID for async requests.

        Returns:
            dict: A dictionary containing the payload for the LayerAI API.
        """

        generation_params = LayerGenerationParams(
            messages=messages,
            model=self.model,
            timeout=self.timeout,
            response_format=self.response_format,
            stream=self.stream,
            temperature=self.temperature,
            max_output_tokens=self.max_tokens,
            top_p=self.top_p,
            frequency_penalty=self.frequency_penalty,
            presence_penalty=self.presence_penalty,
            verfiy=self.verify,
        )

        if self.provider == "azure":
            request = AzureRequest(
                uid=uid,  # uid is None for synchronous requests
                provider=self.provider,
                use_case_id=self.use_case_id,
                generation_params=generation_params,
            )
        elif self.provider == "google":
            request = GoogleRequest(
                uid=uid,  # uid is None for synchronous requests
                provider=self.provider,
                use_case_id=self.use_case_id,
                generation_params=generation_params,
            )
        else:
            raise NotImplementedError(f"Provider {self.provider} not supported")

        return request.model_dump()

    def send_request(self, payload: Dict[str, Any]) -> requests.Response:
        """
        Send a synchronous request to the LayerAI API.

        Args:
            payload (dict): The payload to send.

        Returns:
            requests.Response: The response object from requests.

        Raises:
            HTTPError: If an HTTP error occurred.
            Timeout: If a timeout occurred.
            RequestException: For other request exceptions.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        response = requests.post(
            f"{self.dispatcher_url}{self.text_generation_url}",
            headers={"Authorization": f"Bearer {token}"},
            json=payload,
            stream=self.stream,
            verify=self.verify,
            timeout=(7, self.timeout),
        )
        response.raise_for_status()
        return response

    def initiate_async_request(self) -> str:
        """
        Initiate an asynchronous request by getting a UID.

        Returns:
            str: The UID for the asynchronous request.

        Raises:
            Exception: If there is an error during the request.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        try:
            init_response = requests.post(
                f"{self.dispatcher_url}{self.init_response_url}/",
                headers={"Authorization": f"Bearer {token}"},
                json={"use_case_id": self.use_case_id},
                verify=self.verify,
            )
            init_response.raise_for_status()
            uid = init_response.json()["id"].split("/")[-1]
            return uid
        except Exception as e:
            logging.error(f"Error initiating asynchronous request: {e}")
            raise

    def send_async_request(self, payload: Dict[str, Any]) -> None:
        """
        Send an asynchronous text generation request to LayerAI.

        Args:

        Raises:
            Exception: If there is an error during the request.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        try:
            response = requests.post(
                f"{self.dispatcher_url}{self.text_generation_url_async}",
                headers={"Authorization": f"Bearer {token}"},
                json=payload,
                verify=self.verify,
            )
            response.raise_for_status()
        except Exception as e:
            logging.error(f"Error sending asynchronous request: {e}")
            raise

    async def wait_for_response(self, uid: str) -> str:
        """
        Waits for and retrieves the response from LayerAI API for the given UID.

        Args:
            uid (str): The UID of the asynchronous request.

        Returns:
            str: The response text.

        Raises:
            Exception: If there is an error during the request or timeout.
        """
        token = get_jwt_token(
            client_id=self.client_id,
            client_secret=self.client_secret,
            api_gateway_endpoints=self.api_gateway_endpoints,
            scope=self.scope
        )
        status_ready = False
        count = 0
        max_attempts = self.timeout
        sleep_interval = 1  # in seconds

        while not status_ready and count < max_attempts:
            count += 1
            try:
                status_response = requests.get(
                    f"{self.dispatcher_url}{self.get_response_status_url}/{uid}",
                    headers={"Authorization": f"Bearer {token}"},
                    verify=self.verify,
                )
                status_response.raise_for_status()
                status_json = status_response.json()
                last_status = status_json.get("status")
                status_ready = last_status == 15 and status_response.status_code == 200

                if status_ready:
                    break
                else:
                    await asyncio.sleep(sleep_interval)
            except Exception as e:
                logging.error(f"Error checking status of asynchronous request: {e}")
                raise

        if not status_ready:
            raise TimeoutError(
                f"Async request with UID {uid} did not complete within the expected time."
            )

        try:
            response = requests.get(
                f"{self.dispatcher_url}{self.retrieve_response_url}/{self.use_case_id}/{uid}",
                headers={"Authorization": f"Bearer {token}"},
                verify=self.verify,
            )
            response.raise_for_status()
            response_text = response.json()["texts"][0]
            return response_text
        except Exception as e:
            logging.error(f"Error retrieving asynchronous response: {e}")
            raise

    @staticmethod
    def parse_response(response_stream: requests.Response) -> str:
        """
        Parse the response from LayerAI API.

        Args:
            response_stream (requests.Response): The response object.

        Returns:
            str: The concatenated text from the response.
        """
        concatenated_text = ""
        for chunk in response_stream.iter_lines():
            if chunk:
                try:
                    parsed_text = json.loads(chunk)
                    concatenated_text += "".join(parsed_text.get("texts", ""))
                except json.JSONDecodeError as e:
                    logging.error(
                        f"Error parsing a JSON chunk from LayerAI response: {e}. Continuing..."
                    )
        return concatenated_text
