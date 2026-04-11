from typing import List

import pandas as pd


def assess_index_series(lst: List[pd.Series]) -> None:
    """
    Verify that all Series in the list have identical indexes.

    Raises
    ------
    ValueError
        If any Series has an index different from the first one.
    """
    if not lst:
        raise ValueError("Input list of Series is empty")

    reference_index = lst[0].index

    for i, s in enumerate(lst[1:], start=1):
        if not s.index.equals(reference_index):
            raise ValueError(f"Series at position {i} has a different index")

    return
