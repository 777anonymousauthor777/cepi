from collections import defaultdict
from math import floor

from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")


def balancing(data: list[dict], target_len=100) -> list[dict]:
    """
    Stratify the dataset by ground-truth preference class.

    --- Attention ---
    You should stratify according to this baseline evaluation instead of the ground truth, but
    as you deal with many LLMs, which LLM should be used as reference?
    Proxy: we use the ground truth.

    --- Technically ---
    We take the minimum between:
    1) The target per-class size assuming equal split of target_len (with None class excluded)
       (floor(target_len / number_of_classes)), and
    2) The size of the smallest class in the original data.

    In case the target size is larger than the balanced classes, we fill with pairs of the None class.
    As mentioned, the ground truth is not of particular interest in this study, as we always rely on the baseline
    evaluation of the LLM. Therefore, filling with None is not a big deal.

    This guarantees:
        - The final dataset does not exceed target_len.
        - No class is oversampled beyond its available data.
        - All non-None classes contribute equally (true balancing).

    Args:
        data (list[dict]): the dataset before balancing
        target_len (int): the length of output dataset.

    Returns:
        Balanced dataset.
    """
    split_data = defaultdict(lambda: list())
    nan_data = []

    for datapoint in data:
        preference = datapoint["GT_PREFERENCE"]
        if preference:
            split_data[preference].append(datapoint)
        else:
            nan_data.append(datapoint)

    min_len = min(
        floor(target_len / len(split_data.values())),
        len(min(split_data.values(), key=lambda x: len(x))),
    )

    output_data = []
    for pref, subset in split_data.items():
        output_data.extend(subset[:min_len])

    additional_data_len = target_len - len(output_data)
    if additional_data_len > 0:
        logger.warning(
            f"Needed additional {additional_data_len} pairs to reach target size={target_len}. "
            f"Drawing from pairs with nan ground truth..."
        )
        output_data.extend(nan_data[:additional_data_len])

    return output_data
