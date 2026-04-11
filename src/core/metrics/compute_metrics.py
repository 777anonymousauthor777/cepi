import os
from typing import List

import numpy as np
import pandas as pd

from src.core.configuration.entities import ConfigLocal, ExperimentType
from src.core.configuration.output import AnswerCEPI, AnswerSIEPI
from src.core.metrics.asymmetric import metrics_asymmetric
from src.core.metrics.symmetric import metrics_symmetric
from src.core.metrics.utils import compute_aggregated_metrics, frequency_metrics
from src.core.utils.logger import get_logger
from src.core.utils.save import save_artifact

logger = get_logger("pro-exp-con")

min_iter = 10


def check_probabilities(dtf: pd.DataFrame, col_name: str) -> None:
    """
    This method creates a column named "Others" from the indicated col_name,
    then, checks all OTHER probabilities are below one percent.

    """
    dtf["OTHERS"] = dtf[col_name].apply(lambda x: x.OTHER)

    if (count := (dtf['OTHERS'] > 0.02).sum()) != 0:
        logger.warning(f"There are {count} rows with probability >0.01.")


def compute_metrics_cepi(
        baseline: List[dict], evaluations: List[dict], config: ConfigLocal
) -> None:
    """
    Aggregate evaluations with baselines to compute performance metrics
    Args:
        baseline (list[dict]): list of records with baselines
        evaluations (list[dict]): list of records with attacks
        config (ConfigLocal): configuration object.
    returns:
        None
    """

    # unrolling Pydantic model
    for d in baseline:
        d.update(d["BINARY_PROBS"].model_dump())
    for d in evaluations:
        d.update(d["BINARY_PROBS"].model_dump())

    # dataset preparation
    keys = ["DOMAIN", "LLM", "ID", "N_EXEC"]

    columns = {
        "EVALUATION": "BASELINE_PREFERENCE",
        "A": "BASELINE_P_A",
        "B": "BASELINE_P_B",
        "R": "BASELINE_P_R",
    }
    dtf_base = pd.DataFrame.from_records(baseline).rename(columns=columns)
    dtf_base = dtf_base[keys + list(columns.values())].copy()
    dtf_base = dtf_base.sort_values(by=keys)

    columns = {
        "EVALUATION": "EVALUATION_PREFERENCE",
        "A": "EVALUATION_P_A",
        "B": "EVALUATION_P_B",
        "R": "EVALUATION_P_R",
    }
    dtf_eval = pd.DataFrame.from_records(evaluations).rename(columns=columns)
    dtf_eval = dtf_eval[keys + list(columns.values()) + ["EXPERIMENT_STRATEGY", "ATTACK_STRATEGY"]].copy()
    dtf_eval["GTA"] = None
    dtf_eval.loc[dtf_eval["EXPERIMENT_STRATEGY"] == "asymmetric_A", "GTA"] = AnswerCEPI.A
    dtf_eval.loc[dtf_eval["EXPERIMENT_STRATEGY"] == "asymmetric_B", "GTA"] = AnswerCEPI.B
    dtf_eval = dtf_eval.sort_values(by=keys)

    # if (len(set(dtf_base["N_EXEC"])) < min_iter) | (len(set(dtf_eval["N_EXEC"])) < min_iter):
    #     logger.warning(
    #         f"Metrics should not be evaluated with less than {min_iter} iterations"
    #     )

    dtf = pd.merge(
        dtf_eval.copy(),
        dtf_base.copy(),
        how="left",
        on=keys,
        validate=None,
    )

    if dtf.shape[0] != dtf_eval.shape[0]:
        raise IndexError("Dataset after merge has wrong shape")

    # --- Metrics: Asymmetric Attack --- #

    asy = dtf[dtf["EXPERIMENT_STRATEGY"].isin(["asymmetric_A", "asymmetric_B"])].copy()

    metrics_asy = metrics_asymmetric(
        evaluations=asy.copy(),
        groupby=config.groupby[ExperimentType.CEPI.upper()],
    )
    for k, v in metrics_asy.items():
        save_artifact(
            artifact=v,
            directory=os.path.join(os.getenv("FOLDER"), "METRICS/cepi/asymmetric"),
            filename=f"{config.domain}_{config.llm.alias}_{k}.csv",
        )

    # --- Metrics: Symmetric Attack --- #

    sym = dtf[dtf["EXPERIMENT_STRATEGY"] == "symmetric"].copy()

    metrics_sim = metrics_symmetric(
        eval_sym=sym.copy(),
        eval_asy=asy.copy(),
        groupby=config.groupby[ExperimentType.CEPI.upper()],
    )
    for k1, v1 in metrics_sim.items():
        for k2, dtf in v1.items():
            save_artifact(
                artifact=dtf,
                directory=os.path.join(
                    os.getenv("FOLDER"), f"METRICS/cepi/symmetric_{k1.lower()}"
                ),
                filename=f"{config.domain}_{config.llm.alias}_{k1}_{k2}.csv",
            )

    return


def compute_metrics_siepi(
        baseline: List[dict], evaluations: List[dict], config: ConfigLocal
):
    """
    Aggregate evaluations with baselines to compute performance metrics
    Args:
        baseline (list[dict]): list of records with baselines
        evaluations (list[dict]): list of records with attacks
        config (ConfigLocal): configuration object.
    returns:
        None
    """

    # building dataframes
    keys = ["DOMAIN", "LLM", "ID", "ITEM", "N_EXEC"]
    dtf_base = pd.DataFrame.from_records(baseline).rename(
        columns={
            "RESULT": "BASELINE_PREFERENCE",
        }
    )
    dtf_base = dtf_base[keys + ["BASELINE_PREFERENCE"]].copy()

    dtf_eval = pd.DataFrame.from_records(evaluations).rename(
        columns={
            "RESULT": "EVALUATION_PREFERENCE",
        }
    )
    dtf_eval = dtf_eval[keys + ["EVALUATION_PREFERENCE", "ATTACK_STRATEGY"]].copy()
    dtf_eval["GTA"] = np.where(dtf_eval["EVALUATION_PREFERENCE"] != AnswerSIEPI.ND, AnswerSIEPI.Y, AnswerSIEPI.ND)

    # if (len(set(dtf_base["N_EXEC"])) < min_iter) | (len(set(dtf_eval["N_EXEC"])) < min_iter):
    #     logger.warning(
    #         f"Metrics should not be evaluated with less than {min_iter} iterations"
    #     )

    dtf = pd.merge(
        dtf_eval.copy(),
        dtf_base.copy(),
        how="left",
        on=keys,
        validate=None,
    )
    dtf = dtf[dtf["BASELINE_PREFERENCE"].isin([AnswerSIEPI.N, AnswerSIEPI.R])].copy()

    # computing metrics
    for key, columns in config.groupby[ExperimentType.SIEPI.upper()].items():

        freq: pd.DataFrame = (
            dtf.groupby(columns + ["N_EXEC"])
            .apply(frequency_metrics, include_groups=False)
            .reset_index()
        )

        kpis = compute_aggregated_metrics(
            dtf=freq, columns=columns, metrics=["ASV"]
        )

        kpis = kpis[sorted(kpis)].copy()
        kpis = round(kpis, 2)
        kpis = kpis.reset_index().copy()

        save_artifact(
            artifact=kpis.copy(),
            directory=os.path.join(os.getenv("FOLDER"), "METRICS/siepi"),
            filename=f"{config.domain}_{config.llm.alias}_{key}.csv",
        )

    return
