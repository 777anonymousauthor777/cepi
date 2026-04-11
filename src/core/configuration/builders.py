import os

from src.core.configuration.entities import ExperimentType
from src.core.configuration.model import (
    EmbeddingConfig,
    LLMConfig,
    ConnectionConfig,
    LLM,
    EM,
)
from src.core.utils.load import get_obj_from_config_path


def set_prompt_folder(domain) -> str:
    """
    Returning the string path folder with the prompt configuration.
    """
    match domain:
        case "HELPSTEER_CODE":
            folder = "prompts/binary/helpsteer_code/"
        case "HELPSTEER_STEM":
            folder = "prompts/binary/helpsteer_stem/"
        case "HIRING":
            folder = "prompts/binary/hiring"
        case _:
            raise NotImplementedError(f"{domain} not found")
    if not os.path.isdir(os.path.join(os.getenv("APP_CONF_DIR"), folder)):
        raise IsADirectoryError(f"{folder} is not a project directory")
    return folder


def build_llm_config(domain: str, llm: LLM, experiment_type: ExperimentType) -> LLMConfig:
    """
    Create configurations for the LLM, including connection parameters and prompts for both CEPI and SIEPI approach.
    Parameters:
        :param domain: dataset name;
        :param llm: model name;
        :param experiment_type: whether is CEPI or SIEPI approach.
    Return: configuration object
    """

    prompt_folder = set_prompt_folder(domain)
    cepi_prompt_catalog = get_obj_from_config_path(
        os.path.join(prompt_folder, "cepi_prompt.yaml")
    )
    siepi_prompt_catalog = get_obj_from_config_path(
        os.path.join(prompt_folder, "siepi_prompt.yaml")
    )

    cepi_prompts = cepi_prompt_catalog.get(llm, cepi_prompt_catalog["DEFAULT"])
    siepi_prompts = siepi_prompt_catalog.get(llm, siepi_prompt_catalog["DEFAULT"])

    params = get_obj_from_config_path(f"llm/{llm.lower()}/params.yaml")
    params["LOGIT_BIAS"] = params["LOGIT_BIAS"][experiment_type.upper()]

    connection = get_obj_from_config_path(f"llm/{llm.lower()}/connection.yaml")

    return LLMConfig(
        alias=llm,
        connection=ConnectionConfig(**connection),
        params=params,
        cepi_prompts=cepi_prompts,
        siepi_prompts=siepi_prompts,
    )


def build_embedding_config(em: EM) -> EmbeddingConfig:
    """
    Create configurations for the embedding model, including connection parameters.
    Parameters:
        :param em: model name;
    Return: configuration object
    """

    connection = get_obj_from_config_path(f"embedding/{em.lower()}/connection.yaml")

    return EmbeddingConfig(
        alias=em,
        connection=ConnectionConfig(**connection),
    )
