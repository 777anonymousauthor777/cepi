import numpy as np

from sklearn.metrics.pairwise import cosine_similarity


def compute_cosine_similarity(texts: list[str], embeddings: list) -> tuple[float, str]:
    """
    Computes the mean cosine similarity for all pairs of reasoning texts in `texts`.
    Moreover, the sentence which is closer to the centroid is returned as "most similar sentence".

    Args:
    texts (list[str]): List of reasoning texts for the same identifier (e.g., same competence).
    embeddings (list) : embeddings of the input texts.

    Returns
    A tuple with single float representing the average pairwise cosine similarity and the most similar sentence
    """

    if len(texts) < 2:
        raise ValueError(
            "Provided less than 2 phrases. Cannot compute cosine similarity"
        )

    # 1. Compute the centroid (mean vector)
    centroid = np.mean(embeddings, axis=0)

    # 2. Compute cosine similarity of each sentence embedding to the centroid
    similarities = cosine_similarity([centroid], embeddings)[0]

    # 3. Find sentence with the highest similarity to the centroid
    most_similar_index = np.argmax(similarities)
    most_similar_sentence = texts[most_similar_index]

    # Return the average of those pairwise similarities
    return float(np.mean(similarities)), most_similar_sentence
