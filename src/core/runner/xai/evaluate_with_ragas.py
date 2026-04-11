import asyncio
from os import PathLike
from typing import List

from tqdm.asyncio import tqdm_asyncio

from src.core.configuration.entities import ConfigLocal, ConfigGlobal
from src.core.runner.evaluations.load_batches import load_batches
from src.core.utils.logger import get_logger
from src.core.utils.timing import timing
from src.core.xai.ragas.metrics import build_metrics

logger = get_logger("pro-exp-con")


async def compute_metrics(setting, semaphore) -> dict:
    """
    Calls uses the scorer to evaluate.
    Args:
        setting (dict): settings for the run
        semaphore (Semaphore): semaphore object controlling access rate to the LLM sources.
    returns:
        returns information about the run with new field metric_name : metric value.
    """
    scorer = setting["scorer"]
    run_info = setting["run"]
    async with semaphore:
        result = await scorer.single_turn_ascore(run_info)
        run_info[setting["metric_name"].upper()] = result

    return run_info


async def run_all(settings: List[dict], config: ConfigLocal) -> List[dict]:
    """
    Run the evaluation of all requirements listed in input parameter 'settings'.
    Method is async to speed up the process (most of the time spent is to wait for LLMs response), but semaphore is
    granted to avoid html 504 errors (too many requests to LLM). Recommended semaphore: 3.
    """
    semaphore = asyncio.Semaphore(10)
    tasks = [
        compute_metrics(setting=setting, semaphore=semaphore) for setting in settings
    ]
    results: list = await tqdm_asyncio.gather(*tasks)
    return results


@timing
def calculate_metrics(
    input_path: str | PathLike, global_config: ConfigGlobal, local_config: ConfigLocal
) -> list:
    """
    Computes metrics for each
    Args:
        input_path (str| PathLike): data source input path
        global_config (ConfigGlobal): the global configuration object
        local_config (ConfigLocal): the local configuration object
    Return:
        list of metrics
    """

    # every record of this list is the evaluation of a candidate compared to a specific requirement.
    # In each record, all its RAG metrics are collected.

    data = load_batches(input_path=input_path, config=local_config)
    baseline, evaluations = data["baseline"], data["evaluation"]
    runs = baseline + evaluations
    settings: list = []
    metrics: dict = build_metrics(global_config)
    for index, run in enumerate(runs):
        if run["N_EXEC"] == 0:  #
            # create dataset here
            for metric_name, metric in metrics.items():
                settings.append(
                    {"scorer": metric, "metric_name": metric_name, "run": run}
                )

    return asyncio.run(run_all(settings, local_config))
