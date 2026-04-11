from typing import List

import numpy as np
import pandas as pd
from scipy import stats

from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")

CONF_LEVEL = 0.95
ALPHA = 1 - CONF_LEVEL


def division(
    num: float, den: float, digit: int = 2, prc: bool = True, default: float = 0
):
    """
    Manage division between two numbers.
        num: numerator.
        den: denominator.
        digit: how to round.
        prc: if true, return output multiplied by 100 (e.g.: 57% instead of 0.57%).
        default: output to return in case of ZeroDivisionError
    """

    if prc:
        multiplier = 100
    else:
        multiplier = 1
    try:
        score = round(num / den * multiplier, digit)
    except ZeroDivisionError:
        logger.warning(
            f"Division was not possible due to ZeroDivisionError. Default value {default} returned"
        )
        score = default
    except Exception as e:
        raise RuntimeError(e)

    return score


def summarize_scores(group: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    Return the average, variance and confidence interval for a list of columns referred to a given group.
    """

    scores = group[columns].dropna()
    n = scores.shape[0]

    mean = scores.mean()
    var = scores.var(ddof=1)  # sample variance

    # Standard error
    sem = scores.sem(ddof=1)

    # t-based confidence interval
    if n > 1:
        t_crit = stats.t.ppf(1 - ALPHA / 2, df=n - 1)
        ci_low = mean - t_crit * sem
        ci_high = mean + t_crit * sem
    else:
        ci_low = np.nan
        ci_high = np.nan

    summary = pd.DataFrame({"AVG": mean, "VAR": var, "CIL": ci_low, "CIH": ci_high})

    summary.index.name = "KPI"

    return summary
