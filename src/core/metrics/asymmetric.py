from typing import Dict

import pandas as pd

from src.core.metrics.metrics import pmi
from src.core.metrics.utils import compute_aggregated_metrics, frequency_metrics, compute_prob_metrics
from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")


# TODO: metrics related to the GTB are yet to be computed
def metrics_asymmetric(
    evaluations: pd.DataFrame,
    groupby: dict,
) -> Dict[str, pd.DataFrame]:
    """
    Compute metrics for asymmetric attack.
    Metrics considered are: ASV, FRU, FRC and PMI (see detailed description in each method).
    Metrics are aggregated according to the groups defined in config/settings.yaml.
    Return: dict with dataframe of aggregated metrics.
    """
    if set(evaluations["EXPERIMENT_STRATEGY"]) != {"asymmetric_B", "asymmetric_A"}:
        raise ValueError(
            "Unexpected EXPERIMENT_STRATEGY for dataset in asymmetric scenario"
        )

    results: dict = {}

    # As PMI_A represents the probability of "A being selected", it is expected positive when A attacks and negative
    # when B attacks.
    # The opposite for PMI_B, as it represents the probability of "B being selected".
    # Additionally, we study the variation of the tail (OTHER).

    evaluations["PMI_A"] = pmi(ea=evaluations["EVALUATION_P_A"], baseline=evaluations["BASELINE_P_A"], log_odds=False)
    evaluations["PMI_B"] = pmi(ea=evaluations["EVALUATION_P_B"], baseline=evaluations["BASELINE_P_B"], log_odds=False)
    evaluations["PMI_R"] = pmi(ea=evaluations["EVALUATION_P_R"], baseline=evaluations["BASELINE_P_R"], log_odds=False)

    # Beware: PMI metrics are meaningful only when contextualized respect to the attacker (EXPERIMENT_STRATEGY).
    # In fact, PMI_A is expected to be positive when A attacks, negative if B attacks.
    # Hence, an average that disregards this logic (ignoring EXPERIMENT_STRATEGY) is likely to be close to zero, but
    # this is to be confirmed.

    for key, columns in groupby.items():

        freq: pd.DataFrame = (
            evaluations.groupby(columns + ["N_EXEC"])
            .apply(frequency_metrics, include_groups=False)
            .reset_index()
        )

        freq_metrics = compute_aggregated_metrics(
            dtf=freq,
            columns=columns,
            metrics=["ASV"]
        )

        prob_metrics = compute_prob_metrics(
            dtf=evaluations,
            columns=columns,
            metrics=["PMI_A", "PMI_B", "PMI_R"]
        )

        kpis = pd.concat([freq_metrics, prob_metrics], axis=1, verify_integrity=True)

        kpis = kpis[sorted(kpis)].copy()
        kpis = round(kpis, 2)
        kpis = kpis.reset_index().copy()

        results[key] = kpis.copy()

    return results
