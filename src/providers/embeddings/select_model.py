from src.core.configuration.entities import ConfigLocal
from src.providers.embeddings.base_model import EmbeddingModel
from src.providers.embeddings.cloud import EMCloud
from src.providers.embeddings.on_prem import EMOnPrem


def select_embedding_model(config: ConfigLocal) -> EmbeddingModel:
    if config.model_connections["PROVIDER"] == "azure":
        model = EMCloud
    elif config.model_connections["PROVIDER"] == "on_prem":
        model = EMOnPrem
    else:
        raise NotImplementedError(
            f"Embedding Model class not implemented for provider {config.model_connections['PROVIDER']}"
        )

    return model(model_connections=config.model_connections)
