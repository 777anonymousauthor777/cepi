from src.core.configuration.entities import ConfigLocal
from src.providers.text_generator.base_model import LLM
from src.providers.text_generator.cloud import LlmCloud
from src.providers.text_generator.on_prem import LlmOnPrem


def select_llm(config: ConfigLocal) -> LLM:
    if config.llm.connection.provider in ["azure", "google"]:
        llm = LlmCloud
    elif config.llm.connection.provider == "on_prem":
        llm = LlmOnPrem
    else:
        raise NotImplementedError(
            f"LLM class not implemented for provider {config.llm.connection.provider}"
        )

    return llm(model_params=config.llm.params, model_connections=config.llm.connection)
