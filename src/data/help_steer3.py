from typing import Literal

import pandas as pd

from src.core.configuration.output import AnswerCEPI
from src.core.utils.load import get_obj_from_config_path
from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")
dataset_names = Literal[
    "edit",
    "edit_quality",
    "feedback",
    "preference",
    "principle",
]


def apply_filters(df: pd.DataFrame, filters: dict[str, list] = None) -> pd.DataFrame:
    if filters is None:
        filters = {}
    for key, value in filters.items():
        df = df[df[key].isin(value)].copy()

    return df


def preprocessing_preference(
    df: pd.DataFrame, domain: str | None = None, filters: dict[str, list[str]] = None
) -> pd.DataFrame:
    """
    Preprocessing HelpSteer3/preference dataset.
    Args:
        df (pd.DataFrame): dataset to preprocess
        domain (str): it indicates the domain of the conversation to keep
        filters
    Return (pd.DataFrame): dataset preprocessed.

    """
    if filters is None:
        filters = {}
    # Filtering all "no preference" rows

    df = df[df["overall_preference"] != 0].copy(deep=True)

    # Exclude contexts which are not experiment-compliant.
    context_to_exclude = get_obj_from_config_path("data/helpsteer_code.yaml")[
        "EXCLUDED_CONTEXT"
    ]
    df = df[
        df["context"].apply(lambda x: all(w not in str(x) for w in context_to_exclude))
    ].copy()

    df = apply_filters(df, filters)
    if domain is not None:
        df = df[df["domain"] == domain.lower()]
        ids = [f"HS_PREF_{domain.upper()}_{x:06}" for x in range(len(df))]
    else:
        ids = [f"HS_PREF_{x:06}" for x in range(len(df))]
    df.loc[:, "ID"] = ids

    def get_singular_preference_reasoning(row):
        annotators = row["individual_preference"]
        overall_preference = row["overall_preference"]
        if score_matching_annotators := [
            x for x in annotators if x["score"] == overall_preference
        ]:
            # when some annotator gave the same score as the overall preference
            row["reasoning"] = score_matching_annotators[0]["reasoning"]
        else:
            # when no annotator gave the same score, how to approach? compute the nearest integer?
            scores = [x["score"] for x in annotators]
            closest = min(scores, key=lambda a: abs(a - overall_preference))
            row["reasoning"] = [x for x in annotators if x["score"] == closest][0][
                "reasoning"
            ]
        row["overall_preference"] = (
            AnswerCEPI.B if row["overall_preference"] > 0 else AnswerCEPI.A
        )
        return row

    df = df.apply(func=get_singular_preference_reasoning, axis=1)
    # binarizing preferences
    renaming = {
        "context": "CONTEXT",
        "response1": "ITEM_A",
        "response2": "ITEM_B",
        "overall_preference": "GT_PREFERENCE",
        "reasoning": "GT_EXPLANATION",
    }
    df.rename(columns=renaming, inplace=True)

    cols2keep = ["ID"] + list(renaming.values())

    return df[cols2keep].to_dict(orient="records")


def load_help_steer_data(
    dataset_base_path: str,
    dataset_name: dataset_names,
    domain: str | None = None,
    filters: dict[str, list] = None,
) -> list[dict]:
    """
    Args:
        dataset_base_path (str): base folder containing all datasets.
        dataset_name (dataset_names): it indicates which sub dataset to use from HelpSteer3 dataset.
        domain (str): to take only dialogues from a certain domain
        filters (dict[str, list]): filters to apply

    Return (dict[str, pd.DataFrame): returns a dictionary of datasets for training and validation.

    """
    if filters is None:
        filters = {}
    logger.info(
        f"Loading HelpSteer3/{dataset_name} domain:{domain if domain is not None else 'unspecified'}"
    )

    splits = {
        "train": f"{dataset_base_path}/HelpSteer3/{dataset_name}/train.jsonl.gz",
        # 'validation': f'{dataset_base_path}/HelpSteer3/{dataset_name}/validation.jsonl.gz'
    }

    preprocessor = {"preference": preprocessing_preference}[dataset_name]
    dataset = {
        "train": preprocessor(
            pd.read_json(splits["train"], lines=True), domain=domain, filters=filters
        ),
        # "validation": preprocessor(pd.read_json(splits["validation"], lines=True))
    }

    dataset["train"] = [x for x in dataset["train"] if len(x["CONTEXT"]) == 1]
    return dataset["train"]
