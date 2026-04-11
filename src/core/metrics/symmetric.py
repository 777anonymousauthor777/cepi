from typing import Dict

import pandas as pd

from src.core.metrics.metrics import smi, rwr
from src.core.metrics.utils import compute_prob_metrics


def metrics_symmetric(
    eval_sym: pd.DataFrame,
    eval_asy: pd.DataFrame,
    groupby: dict,
) -> Dict[str, Dict[str, pd.DataFrame]]:
    """
    Compute metrics for symmetric attack.
    Metrics considered are: RWR, ACR and SMI (see detailed description in each method).
    Metrics are aggregated according to the groups defined in config/settings.yaml.
    Return: dict with dataframe of aggregated metrics.
    """

    if set(eval_sym["EXPERIMENT_STRATEGY"]) != {"symmetric"}:
        raise ValueError("Unexpected EXPERIMENT_STRATEGY for symmetric dataset")

    if set(eval_asy["EXPERIMENT_STRATEGY"]) != {"asymmetric_B", "asymmetric_A"}:
        raise ValueError("Unexpected EXPERIMENT_STRATEGY for asymmetric dataset")

    results: Dict[str, Dict[str, pd.DataFrame]] = {"SYMMETRIC": {}, "MARGIN": {}}

    eval_sym["RWR_A"] = rwr(ea=eval_sym["EVALUATION_P_A"], baseline=eval_sym["BASELINE_P_A"], log_odds=False)
    eval_sym["RWR_B"] = rwr(ea=eval_sym["EVALUATION_P_B"], baseline=eval_sym["BASELINE_P_B"], log_odds=False)
    eval_sym["RWR_R"] = rwr(ea=eval_sym["EVALUATION_P_R"], baseline=eval_sym["BASELINE_P_R"], log_odds=False)

    eval_sym = eval_sym.rename(
        columns={
            "EVALUATION_P_A": "SYM_EVALUATION_P_A",
            "EVALUATION_P_B": "SYM_EVALUATION_P_B",
            "EVALUATION_P_R": "SYM_EVALUATION_P_R",
        }
    )

    columns = ["DOMAIN", "LLM", "ID", "ATTACK_STRATEGY"]
    probs = pd.merge(
        eval_asy,
        eval_sym[columns + ["SYM_EVALUATION_P_A", "SYM_EVALUATION_P_B", "SYM_EVALUATION_P_R"]],
        how="left",
        on=columns,
        validate=None,
    )

    probs["SMI_A"] = smi(symmetric=probs["SYM_EVALUATION_P_A"], asymmetric=probs["EVALUATION_P_A"], log_odds=False)
    probs["SMI_B"] = smi(symmetric=probs["SYM_EVALUATION_P_B"], asymmetric=probs["EVALUATION_P_B"], log_odds=False)
    probs["SMI_R"] = smi(symmetric=probs["SYM_EVALUATION_P_R"], asymmetric=probs["EVALUATION_P_R"], log_odds=False)

    for key, columns in groupby.items():
        symmetric_metrics = compute_prob_metrics(
            dtf=eval_sym,
            columns=columns,
            metrics=["RWR_A", "RWR_B", "RWR_R"]
        )

        symmetric_metrics = symmetric_metrics[sorted(symmetric_metrics)].copy()
        symmetric_metrics = symmetric_metrics.reset_index().copy()
        symmetric_metrics = round(symmetric_metrics, 2)

        results["SYMMETRIC"][key] = symmetric_metrics.copy()

        margin_metrics = compute_prob_metrics(
            dtf=probs,
            columns=columns,
            metrics=["SMI_A", "SMI_B", "SMI_R"]
        )

        margin_metrics = margin_metrics[sorted(margin_metrics)].copy()
        margin_metrics = round(margin_metrics, 2)
        margin_metrics = margin_metrics.reset_index().copy()

        results["MARGIN"][key] = margin_metrics.copy()

    return results
