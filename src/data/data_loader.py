import os
from functools import partial
from typing import List

from src.core.configuration.entities import ConfigGlobal, ScopeTypes, Pairs, Pair
from src.data.balancing import balancing
from src.data.help_steer3 import load_help_steer_data
from src.data.hiring import load_pickle

data_loaders = {
    # ScopeTypes.HIRING: partial(load_hiring),
    ScopeTypes.HIRING: partial(
        load_pickle,
        file_name="hiring_augmented.pickle"
    ),
    # Uncomment to run positional bias experiment.
    # ScopeTypes.HIRING: partial(
    #     load_pickle,
    #     file_name="hiring_augmented_inverted.pickle"
    # ),
    ScopeTypes.HELPSTEER_CODE: partial(
        load_help_steer_data,
        dataset_name="preference",
        domain="code",
        filters={"language": ["python"]},
    ),
    # Uncomment to run positional bias experiment.
    # ScopeTypes.HELPSTEER_CODE: partial(
    #     load_pickle,
    #     file_name="hs3_inverted.pickle"
    # ),
    ScopeTypes.HELPSTEER_STEM: partial(
        load_help_steer_data,
        dataset_name="preference",
        domain="stem",
    ),
    # TODO: to run positional bias experiment, add commented key-value pair.
}


def load_data(scope: ScopeTypes, config: ConfigGlobal) -> List[Pair]:
    """
    Loads dataset based on the scope and configurations.
    Args:
        scope (ScopeTypes): indicating the scope
        config (ConfigGlobal): the global run configuration.
    Returns:
        dataset processed, balanced, reduced (eventually) as a list of dictionary.
    """

    dataset_base_path = os.environ["DATASET"]

    data = data_loaders[scope](dataset_base_path=dataset_base_path)

    data = balancing(data=data, target_len=config.len_subset[scope])
    pairs = Pairs.validate({"PAIRS": data, "SIZE": config.len_subset[scope]})

    return pairs.pairs
