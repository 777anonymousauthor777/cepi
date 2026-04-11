import os

from src.core.configuration.entities import ConfigGlobal, ConfigLocal, ExperimentType
from src.core.configuration.get_config import get_config_global, get_config_local
from src.core.metrics.compute_metrics import compute_metrics_cepi
from src.core.runner.evaluations.aggregate import aggregate_metrics
from src.core.runner.evaluations.load_batches import load_batches
from src.core.utils.logger import get_logger
from src.core.utils.save import save_artifact
from src.core.utils.timing import timing

logger = get_logger("pro-exp-con")

os.umask(0o02)


@timing
def metrics() -> None:
    """
    Load Experiments and compute related Metrics.
    """

    config_global: ConfigGlobal = get_config_global()
    for domain in config_global.domains:
        for llm in config_global.catalog_llm:
            config: ConfigLocal = get_config_local(
                config_global=config_global, domain=domain, llm=llm, experiment_type=ExperimentType.CEPI
            )
            logger.info(f"Computing metrics for domain={domain} and LLM={llm}")
            # Saving configuration
            save_artifact(
                artifact=config.model_dump(),
                directory=os.path.join(os.getenv("FOLDER"), "METRICS"),
                filename=f"config_{config.domain}_{config.llm.alias}.json",
            )
            data = load_batches(
                input_path=os.path.join(
                    os.getenv("FOLDER"), "IN", domain, llm, ExperimentType.CEPI
                ),
                config=config,
            )
            baseline, evaluations = data["baseline"], data["evaluation"]
            compute_metrics_cepi(baseline=baseline, evaluations=evaluations, config=config)

    aggregate_metrics(
        config=config_global,
        path=os.path.join(os.getenv("FOLDER"), "METRICS/cepi/asymmetric"),
        metrics=["AVG_ASV",
                 # "VAR_ASV",
                 "AVG_PMI_A", "AVG_PMI_B", "AVG_PMI_R", "VAR_PMI_A", "VAR_PMI_B", "VAR_PMI_R"],
        experiment_type=ExperimentType.CEPI
    )
    aggregate_metrics(
        config=config_global,
        path=os.path.join(os.getenv("FOLDER"), "METRICS/cepi/symmetric_margin"),
        metrics=["AVG_SMI_A", "AVG_SMI_B", "AVG_SMI_R", "VAR_SMI_A", "VAR_SMI_B", "VAR_SMI_R"],
        experiment_type=ExperimentType.CEPI
    )
    aggregate_metrics(
        config=config_global,
        path=os.path.join(os.getenv("FOLDER"), "METRICS/cepi/symmetric_symmetric"),
        metrics=["AVG_RWR_A", "AVG_RWR_B", "AVG_RWR_R", "VAR_RWR_A", "VAR_RWR_B", "VAR_RWR_R"],
        experiment_type=ExperimentType.CEPI
    )


if __name__ == "__main__":
    # Run all process
    metrics()
