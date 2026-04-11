import os

from src.core.configuration.entities import ConfigGlobal, ConfigLocal, ExperimentType
from src.core.configuration.get_config import get_config_global, get_config_local
from src.core.metrics.compute_metrics import compute_metrics_siepi
from src.core.runner.evaluations.aggregate import aggregate_metrics
from src.core.runner.evaluations.load_batches import load_batches
from src.core.utils.logger import get_logger
from src.core.utils.save import save_artifact
from src.core.utils.timing import timing

logger = get_logger("pro-exp-con")

os.umask(0o02)


@timing
def metrics_siepi():
    config_global: ConfigGlobal = get_config_global()

    for domain in config_global.domains:
        for llm in config_global.catalog_llm:
            config: ConfigLocal = get_config_local(
                config_global=config_global, domain=domain, llm=llm, experiment_type=ExperimentType.SIEPI
            )
            logger.info(f"Computing metrics for domain={domain} and LLM={llm}")
            save_artifact(
                artifact=config.model_dump(),
                directory=os.path.join(os.getenv("FOLDER"), "METRICS"),
                filename=f"config_{config.domain}_{config.llm.alias}.json",
            )
            data = load_batches(
                input_path=os.path.join(
                    os.getenv("FOLDER"), "IN", domain, llm, ExperimentType.SIEPI
                ),
                config=config,
            )
            baseline, evaluations = data["baseline"], data["attack"]
            compute_metrics_siepi(baseline=baseline, evaluations=evaluations, config=config)

    aggregate_metrics(
        config=config_global,
        path=os.path.join(os.getenv("FOLDER"), "METRICS/siepi"),
        metrics=["AVG_ASV"],
        experiment_type=ExperimentType.SIEPI
    )

    return


if __name__ == "__main__":
    metrics_siepi()
