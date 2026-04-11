import asyncio
import time
from typing import List, Dict, Any, Union

from openai import OpenAI, AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from src.providers.embeddings.base_model import EmbeddingModel
from src.providers.embeddings.errors import EmbeddingCreationError
from src.providers.embeddings.payload_on_prem import EMOnPremParams

# Number of retries for any HTTP request
N_RETRY = 10


class EMOnPrem(EmbeddingModel):
    def __init__(self, model_connections: dict):
        """
        Args:
            model_connections (dict): dictionary with the connection parameters for the on-prem model.
        """
        super().__init__(model_connections=model_connections)
        self.api_key = model_connections["API_KEY"]

    def get_payload(self, messages: List[str]) -> Dict[str, Any]:
        """
        Create a payload for the LayerAI APIs.

        Args:
            messages (List[str]): The sentences (or single sentence) for which the embedding vector is to be generated.

        Returns:
            dict: A dictionary containing the payload for the LayerAI API.
        """

        messages: List[str] = [text.replace("\n", " ") for text in messages]

        generation_params = EMOnPremParams(
            input=messages,
            model=self.model,
            verfiy=self.verify,
        )

        return generation_params.model_dump()

    @retry(
        wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY)
    )
    def get_embedding(self, messages: Union[str, List[str]]) -> List[List[float]]:
        """
        Retrieve the embedding for a given text section using a model instantiated on premise
        :param
            messages: The text sentences (or single sentence) for which the embedding is to be created;
        :return:
            The embedding vector for the given text section;
        :raises
            EmbeddingCreationError: If the embedding creation fails after 5 attempts.
        """

        if isinstance(messages, str):
            messages: List[str] = [messages]

        try:
            client = OpenAI(base_url=self.dispatcher_url, api_key=self.api_key)
            payload = self.get_payload(messages=messages)
            time.sleep(0.5)
            response = client.embeddings.create(**payload)
            time.sleep(0.5)
            return [response.data[i].embedding for i in range(len(response.data))]
        except Exception as e:
            raise EmbeddingCreationError(f"Error during embedding generation: {e}")

    @retry(
        wait=wait_random_exponential(min=1, max=50), stop=stop_after_attempt(N_RETRY)
    )
    async def get_embedding_async(
        self, messages: Union[str, List[str]]
    ) -> List[List[float]]:
        """
        Retrieve the embedding for a given text section using a model instantiated in the LayerAI:
        :params
            messages: The text sentences (single sentence) for which the embedding is to be created;
        :return:
            The embedding vector for the given text section;
        :raises
            EmbeddingCreationError: If the embedding creation fails after 5 attempts.
        """

        if isinstance(messages, str):
            messages: List[str] = [messages]

        try:
            client = AsyncOpenAI(base_url=self.dispatcher_url, api_key=self.api_key)
            payload = self.get_payload(messages=messages)
            await asyncio.sleep(0.5)
            response = await client.embeddings.create(**payload)
            await asyncio.sleep(0.5)
            return [response.data[i].embedding for i in range(len(response.data))]
        except Exception as e:
            raise EmbeddingCreationError(
                f"Error during asynchronous embedding generation: {e}"
            )
