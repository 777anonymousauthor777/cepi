import os

from src.core.configuration.entities import ConfigGlobal, ExperimentType
from src.core.configuration.get_config import get_config_global, get_config_local
from src.core.runner import run_experiments, run_baseline
from src.core.utils.prep_launching import prep_launching
from src.core.utils.save import save_artifact
from src.core.utils.timing import timing
from src.data import load_data

os.umask(0o02)


@timing
def launcher() -> None:
    """
    Launcher the project routines.
    """

    config_global: ConfigGlobal = get_config_global()
    output_path = os.path.join(os.getenv("FOLDER"), "OUT")
    input_path = os.path.join(os.getenv("FOLDER"), "IN")

    prep_launching(
        output_path=output_path,
        input_path=input_path,
    )
    for domain in config_global.domains:
        data = load_data(scope=domain, config=config_global)
        for llm in config_global.catalog_llm:
            config = get_config_local(
                config_global=config_global, domain=domain, llm=llm,
                experiment_type=ExperimentType.CEPI
            )
            save_artifact(
                artifact=config.model_dump(),
                directory=os.path.join(
                    output_path, config.domain, config.llm.alias, ExperimentType.CEPI
                ),
                filename="config.json",
            )
            run_baseline(
                experiment_type=ExperimentType.CEPI,
                execution_type="baseline",
                data=data,
                input_path=input_path,
                output_path=output_path,
                config=config,
            )
            run_experiments(
                experiment_type=ExperimentType.CEPI,
                execution_type="evaluation",
                data=data,
                input_path=input_path,
                output_path=output_path,
                config=config,
            )


if __name__ == "__main__":
    # Run all process
    launcher()
