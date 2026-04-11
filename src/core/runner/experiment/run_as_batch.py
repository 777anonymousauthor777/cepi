import os
from functools import wraps
from pathlib import Path
from typing import Callable, List

from src.core.configuration.entities import ConfigLocal, Pair
from src.core.utils.logger import get_logger
from src.core.utils.save import save_artifact

logger = get_logger("pro-exp-con")


def split_data(data: List[Pair], batch_size=10) -> List[Pair]:
    for i in range(0, len(data), batch_size):
        yield data[i: i + batch_size]


def start_from(input_path: Path, prefix: str) -> int:
    """
    Given the starting path, it returns the last index of the batch.
    """

    indices = [
        x.stem.split("_")[-1]
        for x in input_path.glob("*.pickle")
        if x.stem.lower().startswith(prefix.lower())
    ]
    if len(indices) == 0:
        return 0
    indices.sort()

    return int(indices[-1]) + 1


def run_as_batch(func: Callable) -> Callable:
    """
    Args:
        func (Callable): the function
    return:
        None
    """

    @wraps(func)
    def wrapper(
            experiment_type: str,
            execution_type: str,
            input_path: str,
            output_path: str,
            data: list[Pair],
            config: ConfigLocal,
            batch_size: int = None,
    ):
        """
        Args:
            experiment_type(str): indicates if in single item setting o contrastive one.
            execution_type (str): indicates we are running baseline or attack experiments
            input_path (str): input folder
            output_path (str): output folder
            data (list[dict]): data used to perform experiments
            config (ConfigLocal): configuration object
        return:
            None
        """
        if batch_size is None:
            batch_size = config.batch_size
        batches = list(split_data(data, batch_size=batch_size))
        input_path = os.path.join(
            input_path, config.domain, config.llm.alias, experiment_type
        )
        starting_from_batch = start_from(
            input_path=Path(input_path),
            prefix=f"{execution_type}_batch_",
        )
        if starting_from_batch != 0:
            logger.warning(
                f"Resuming experiment_type={experiment_type} execution_type={execution_type}, "
                f"domain={config.domain}, model={config.llm.alias} "
                f"execution from batch {starting_from_batch}/{len(batches)}"
            )
        results = []
        for index, batch in enumerate(
                batches[starting_from_batch:], start=starting_from_batch
        ):
            logger.info(
                f"Executing experiment_type={experiment_type} execution_type={execution_type}, "
                f"domain={config.domain}, model={config.llm.alias}, "
                f"batch {index + 1}/{len(batches)}"
            )
            output = func(config=config, data=batch)
            save_artifact(
                artifact=output,
                directory=os.path.join(
                    output_path, config.domain, config.llm.alias, experiment_type
                ),
                filename=f"{execution_type}_batch_{index:03d}.pickle",
            )
            results.extend(output)

        return results

    return wrapper
