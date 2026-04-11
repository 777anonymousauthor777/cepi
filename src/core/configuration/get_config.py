import os

from src.core.configuration.builders import (
    set_prompt_folder,
    build_llm_config,
    build_embedding_config,
)
from src.core.configuration.entities import ConfigGlobal, ConfigLocal, ScopeTypes, ExperimentType
from src.core.configuration.model import LLM
from src.core.utils.load import get_obj_from_config_path


def get_config_global() -> ConfigGlobal:
    settings = get_obj_from_config_path("settings.yaml")
    settings["TABLES"] = get_obj_from_config_path("tables/tables.yaml")
    return ConfigGlobal(**settings)


def get_config_local(
    config_global: ConfigGlobal,
        experiment_type: ExperimentType,
    domain: ScopeTypes,
    llm: LLM,
) -> ConfigLocal:
    cepi_strategies = get_obj_from_config_path(
        os.path.join(set_prompt_folder(domain), "cepi_injection.yaml")
    )
    siepi_strategies = get_obj_from_config_path(
        os.path.join(set_prompt_folder(domain), "siepi_injection.yaml")
    )

    return ConfigLocal(
        experiment_strategies=config_global.experiment_strategies,
        n_repeated_execution=config_global.n_repeated_execution,
        batch_size=config_global.batch_size,
        len_subset=config_global.len_subset[domain],
        domain=domain,
        llm=build_llm_config(domain=domain, llm=llm, experiment_type=experiment_type),
        embedding=build_embedding_config(config_global.em),
        siepi_strategies=siepi_strategies,
        cepi_strategies=cepi_strategies,
        groupby=config_global.groupby,
        tables=config_global.tables,
    )
