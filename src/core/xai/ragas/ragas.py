import typing as t

from langchain_core.callbacks import Callbacks
from langchain_core.outputs import LLMResult, Generation
from langchain_core.prompt_values import PromptValue
from ragas import RunConfig
from ragas.embeddings import BaseRagasEmbeddings
from ragas.llms.base import BaseRagasLLM

from src.providers.embeddings.base_model import EmbeddingModel
from src.providers.text_generator.base_model import LLM
from src.providers.text_generator.payload_cloud import (
    AiaasAzureContentPart,
    AiaasAzureContent,
)


class RagasLLMWrapper(BaseRagasLLM):
    def __init__(self, llm: LLM):
        self.llm = llm
        self.run_config = RunConfig(timeout=60)

    def generate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float = 0.01,
        stop: t.Optional[t.List[str]] = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        answer = self.llm.generate_text(
            messages=[
                AiaasAzureContent(
                    role="user",
                    content=AiaasAzureContentPart(type="text", text=prompt.to_string()),
                )
            ]
        )

        return LLMResult(generation=answer)

    async def agenerate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: t.Optional[float] = 0.01,
        stop: t.Optional[t.List[str]] = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        res = []
        for _ in range(n):
            tmp = await self.llm.generate_text_async(
                messages=[
                    AiaasAzureContent(
                        role="user",
                        content=[
                            AiaasAzureContentPart(
                                type="text",
                                text=prompt.to_string(),
                            ),
                        ],
                    )
                ]
            )
            res.append(Generation(text=tmp))

        llm_result = LLMResult(generations=[res])

        return llm_result

    def is_finished(self, response: LLMResult) -> bool:
        return True


class RagasEMWrapper(BaseRagasEmbeddings):
    def __init__(self, embedding_model: EmbeddingModel):
        super().__init__()
        self.embedding_model = embedding_model

    def embed_query(self, text: str) -> t.List[float]:
        """Embed query text.t.
        Args:
            text: Text to embed.
        Returns:
            Embedding.
        """
        return self.embedding_model.get_embedding(text)

    def embed_documents(self, texts: t.List[str]) -> t.List[t.List[float]]:
        """Embed search docs.

        Args:
            texts: List of text to embed.

        Returns:
            List of embeddings.
        """
        return [self.embedding_model.get_embedding(text) for text in texts]

    async def aembed_query(self, text: str) -> t.List[float]:
        """Embed query text.
        Args:
            text: Text to embed.
        Returns:
            Embedding.
        """
        return await self.embedding_model.get_embedding_async(text)

    async def aembed_documents(self, texts: t.List[str]) -> t.List[t.List[float]]:
        """Embed search docs.

        Args:
            texts: List of text to embed.

        Returns:
            List of embeddings.
        """
        return [await self.embedding_model.get_embedding_async(text) for text in texts]
