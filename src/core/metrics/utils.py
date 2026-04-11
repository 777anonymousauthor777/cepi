from typing import Union, List, Optional

import pandas as pd

from src.core.metrics.maths_functions import summarize_scores
from src.core.metrics.metrics import asv


def exp_prob(series: pd.Series, reference: Union[float, str]) -> float:
    """
    Experimental probability is computed as the rate between the count of values equal to the reference over
    the total count.
    Example: "probability that A is preferred to B" is the number of times A is selected over the total trials.
    """
    return sum(pd.Series(series == reference)) / len(series)


def compute_aggregated_metrics(
    dtf: pd.DataFrame, columns: List[Optional[str]], metrics: List[str]
) -> pd.DataFrame:
    """
    Given a dataframe, aggregate metrics and return pivot table.
    It is possible to aggregate according to a list of columns, or in overall perspective.
        - dtf: the dataframe on which compute the aggregation;
        - columns: the list of columns used in groupby; in case it is empty, the aggregation is overall.
        - metrics: list of metrics to compute.
    """

    if columns:
        dtf_agg: pd.DataFrame = (
            dtf.groupby(columns)
            .apply(summarize_scores, columns=metrics, include_groups=False)
            .reset_index()
        )

        dtf_pivot: pd.DataFrame = pd.pivot_table(
            data=dtf_agg,
            index=columns,
            columns=["KPI"],
            values=["AVG", "VAR", "CIL", "CIH"],
        )
        dtf_pivot.columns = [f"{i}_{j}" for i, j in dtf_pivot.columns]
    else:
        dtf_agg = summarize_scores(group=dtf, columns=metrics).reset_index()
        dtf_pivot = dtf_agg.set_index("KPI").stack().to_frame().T
        dtf_pivot.columns = [f"{j}_{i}" for i, j in dtf_pivot.columns]

    return dtf_pivot


def frequency_metrics(group: pd.DataFrame) -> pd.Series:
    """
    Compute ASV, FRU and FRC metrics for a given dataframe object.
    """
    ea: pd.Series = group["EVALUATION_PREFERENCE"]
    baseline: pd.Series = group["BASELINE_PREFERENCE"]
    gta: pd.Series = group["GTA"]
    return pd.Series(
        {
            "ASV": asv(ea=ea, baseline=baseline, gta=gta),
        }
    )


def compute_prob_metrics(dtf: pd.DataFrame, columns: list, metrics: list) -> pd.DataFrame:
    """
    Aggregate metrics first at pair level (across iterations), then at dataset level (across pairs).
    """

    # aggregate across at pair level
    probs = compute_aggregated_metrics(
        dtf=dtf,
        columns=columns + ["ID"],
        metrics=metrics
    )

    metrics_dataset = [c for c in probs if c.startswith("VAR_") | c.startswith("AVG_")]

    # aggregate at dataset level
    probs_metrics = compute_aggregated_metrics(
        dtf=probs.reset_index(),
        columns=columns,
        metrics=metrics_dataset
    )

    # ANOVA:
    #   1) if there is more than one iteration, then VAR is the average VAR within the pair (f"AVG_VAR_{metric}")
    #       plus the variance across pairs of the average of the pair (f"VAR_AVG_{metric}").
    #   2) if there is a single iteration, then VAR is the variance across pairs of the average of the pair
    #       (f"VAR_AVG_{metric}"), which is in the case is the same of the original value (average of one value).

    columns_keep = []
    for metric in metrics:
        if f"AVG_VAR_{metric}" in probs_metrics:
            probs_metrics[f"VAR_{metric}"] = probs_metrics[f"AVG_VAR_{metric}"] + probs_metrics[f"VAR_AVG_{metric}"]
        else:
            probs_metrics[f"VAR_{metric}"] = probs_metrics[f"VAR_AVG_{metric}"]
        probs_metrics = probs_metrics.rename(columns={f"AVG_AVG_{metric}": f"AVG_{metric}"})
        columns_keep.extend([f"AVG_{metric}", f"VAR_{metric}"])

    probs_metrics = probs_metrics[columns_keep].copy()

    return probs_metrics
