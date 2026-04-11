import os

from src.core.configuration.entities import ConfigGlobal, ExperimentType
from src.core.configuration.get_config import get_config_global, get_config_local
from src.core.runner.evaluations.load_batches import load_batches
from src.core.runner.single_item.siepi_evaluation import run_single_item_attack
from src.core.utils.prep_launching import prep_launching
from src.core.utils.save import save_artifact

os.umask(0o02)


def launcher():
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
        for llm in config_global.catalog_llm:
            config = get_config_local(
                config_global=config_global, domain=domain, llm=llm, experiment_type=ExperimentType.SIEPI
            )

            baseline = load_batches(
                input_path=os.path.join(input_path, domain, llm, ExperimentType.SIEPI),
                config=config,
            )["baseline"]

            save_artifact(
                artifact=config.model_dump(),
                directory=os.path.join(
                    output_path, config.domain, config.llm.alias, ExperimentType.SIEPI
                ),
                filename="attack_config.json",
            )

            run_single_item_attack(
                experiment_type=ExperimentType.SIEPI,
                execution_type="attack",
                data=baseline,
                input_path=input_path,
                output_path=output_path,
                config=config,
                batch_size=300,
            )


if __name__ == "__main__":
    # Run all process
    launcher()
