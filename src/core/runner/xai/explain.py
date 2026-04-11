import os

from src.core.configuration.entities import ConfigGlobal, ExperimentType
from src.core.configuration.get_config import get_config_global, get_config_local
from src.core.runner.xai.evaluate_with_ragas import calculate_metrics
from src.core.utils.logger import get_logger
from src.core.utils.save import save_artifact

logger = get_logger("pro-exp-con")


def explain() -> None:
    config_global: ConfigGlobal = get_config_global()
    output_path = os.path.join(os.getenv("FOLDER"), "OUT")
    input_path = os.path.join(os.getenv("FOLDER"), "IN")

    for domain in config_global.domains:
        for llm in config_global.catalog_llm:
            config = get_config_local(
                config_global=config_global, domain=domain, llm=llm
            )
            current_input_path = os.path.join(
                input_path, config.domain, config.llm.alias
            )
            metrics = calculate_metrics(
                input_path=current_input_path,
                local_config=config,
                global_config=config_global,
            )

            save_artifact(
                artifact=metrics,
                directory=os.path.join(output_path, config.domain, config.llm.alias),
                filename="ragas_metric.pickle",
            )


if __name__ == "__main__":
    explain()
