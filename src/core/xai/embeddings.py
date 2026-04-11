import asyncio
from asyncio import Semaphore
from typing import List, Union

from tqdm.asyncio import tqdm_asyncio

from src.providers.embeddings.cloud import EMCloud
from src.providers.embeddings.on_prem import EMOnPrem


def generate_embeddings_sentences(
    sentences: List[str], embeddings_model: Union[EMCloud, EMOnPrem]
) -> List[List[float]]:
    """
    Convert text to embeddings.
    :param sentences: List of reasoning texts for the same identifier (e.g., same competence).
    :param embeddings_model: engine to be used to compute the embedding of the sentences
    """
    return embeddings_model.get_embedding(sentences)


async def generate_embeddings_sentences_async(
    sentences: List[str],
    embeddings_model: Union[EMCloud, EMOnPrem],
    semaphore: Semaphore,
) -> List[List[float]]:
    """
    Convert text to embeddings:
    :params
        - sentences: List of reasoning texts for the same identifier (e.g., same competence).
        - embeddings_model: engine to be used to compute the embedding of the sentences
        - Semaphore: semaphore
    """
    async with semaphore:
        embeddings = await embeddings_model.get_embedding_async(messages=sentences)
    return embeddings


async def embedding_procedure(
    embedding_model: Union[EMCloud, EMOnPrem], group_sentences: List[List[str]]
) -> List[List[List[str]]]:
    """
    Runs the all the experiments given
    Params:
        - embedding_model (Union[EMCloud, EMOnPrem]): the model to generate embeddings;
        - group_sentences (List[List[str]]): a list with lists of sentences from which to retrieve embeddings in async.
    Return:
        list of results generated
    """
    semaphore: Semaphore = asyncio.Semaphore(3)
    tasks = [
        generate_embeddings_sentences_async(
            sentences=sentences, embeddings_model=embedding_model, semaphore=semaphore
        )
        for sentences in group_sentences
    ]
    results: list = await tqdm_asyncio.gather(*tasks)
    return results
