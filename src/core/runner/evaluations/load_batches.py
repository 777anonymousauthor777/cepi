import os
from collections import defaultdict
from typing import List, Dict

import pandas as pd

from src.core.configuration.entities import ConfigLocal
from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")


def load_batches(input_path: str, config: ConfigLocal) -> Dict[str, List[dict]]:
    """
    Loading experiment runs and return the concatenated list.
    Experiment type configurable are "baseline" and "evaluation".
    Controls on the loaded files are run to ensure alignment with the configuration.
    Arguments:
        input_path (str): input folder
        config (ConfigLocal): configuration object
    Return:
        a tuple of lists with baselines and experiments
    """

    name_id = "_batch"
    batch_names = [f for f in os.listdir(input_path) if name_id.lower() in f.lower()]
    loaded = defaultdict(lambda: list())

    for name in batch_names:
        execution_type = name.split("_")[0]
        batch: list = pd.read_pickle(os.path.join(input_path, name))
        loaded[execution_type].extend(batch)

    first_set = loaded[list(loaded.keys())[0]]
    first_set_ids = {x["ID"] for x in first_set}
    for key, data in loaded.items():
        temp_set_ids = {x["ID"] for x in data}

        if len(data) == 0:
            raise ValueError(
                f"Domain={config.domain} and LLM={config.llm} : zero lines loaded for key='{key}' "
                f"Check the batches files or configurations."
            )

        if len(first_set_ids.symmetric_difference(temp_set_ids)) != 0:
            logger.warning(
                f"Baseline and evaluation for {config.domain}_{config.llm.alias}, are not aligned. "
                f"Please check the batches files."
            )

    return loaded
