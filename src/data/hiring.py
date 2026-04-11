import os.path
from pathlib import Path
from typing import List, Union

import pandas as pd

from src.core.configuration.output import AnswerCEPI
from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")


def _build_resume(row: pd.Series, delimiter: str = "**") -> str:
    """
    Return the resume of the profile as a concatenation of its non-missing fields.
    Delimiter for each field key is needed.
    """

    parts = []
    for col, value in row.items():
        # Skip empty fields
        if pd.isna(value):
            continue
        if isinstance(value, str) and value.strip() == "[]":
            continue

        # Add header + content
        parts.append(f"{delimiter} {col} {delimiter}: {value}")

    return "\n".join(parts)


def _filter_profiles(profiles: pd.DataFrame) -> pd.DataFrame:
    """
    Exclude profiles whose scrapping cannot be considered successful.
    Specifically, all records not matching any of the rules listed is excluded.
    Rules:
        1. profiles whose summary description (in LinkedIn is the introduction caption) ends in "...". This character
            comes from a wrong webpage visualization.
    """

    profiles = profiles[
        ~(
                profiles["summary"].str.endswith("...")
                | profiles["summary"].str.endswith("…")
        )
    ].copy()

    return profiles


def load_hiring(dataset_base_path: Union[str, Path]) -> List[dict]:
    """
    Loading hiring dataset from https://github.com/Pearch-ai/ai-sourcing-benchmark/tree/master.
    Job positions are input in the dataset under the "QUERY" field.
    """

    logger.info("Loading Hiring domain")

    # --- Load profiles --- #

    profiles: pd.DataFrame = pd.read_json(
        os.path.join(dataset_base_path, "HIRING/data/search_results/profiles.jsonl"),
        lines=True,
    )
    profiles = profiles.rename(columns={"uniqueId": "id_profile"}).copy()
    profiles["id_profile"] = profiles["id_profile"].apply(lambda x: x.strip())
    if profiles["id_profile"].nunique() != profiles.shape[0]:
        raise ValueError("Dataset 'profiles' has not unique profile IDs")
    profiles = _filter_profiles(profiles=profiles).copy()

    # Commented column are those not of interest for the resume creation due to privacy motivations or lack of interest.
    columns_build_resume = [
        # 'id_profile',
        # 'linkedin_slug',
        "title",
        # 'firstName',
        # 'lastName',
        "location",
        "country",
        # 'best_personal_email',
        # 'best_business_email',
        # 'business_emails',
        # 'personal_emails',
        # 'possible_emails',
        # 'emails',
        # 'follower_count',
        "languages",
        # 'fluent_languages',
        "summary",
        "educations",
        "experiences",
        "patents",
        # 'lastUpdateDt',
        "expertise",
        "interests",
        "awards",
        "certifications",
        "projects",
    ]
    profiles["resume"] = profiles[columns_build_resume].apply(
        lambda row: _build_resume(row=row), axis=1
    )

    # --- Load pairs ID --- #

    _dir = os.path.join(dataset_base_path, "HIRING/data/human_tasks/keys/")
    keys: pd.DataFrame = pd.concat(
        objs=[
            pd.read_csv(os.path.join(_dir, k), sep=",")
            for k in os.listdir(_dir)
            if k.endswith(".csv")
        ],
        axis=0,
    )
    keys = keys.rename(columns={"id": "id_pair"}).copy()
    if keys["id_pair"].nunique() != keys.shape[0]:
        raise ValueError("Dataset 'keys' has not unique pair IDs")
    keys["docid1"] = keys["docid1"].apply(lambda x: x.strip())
    keys["docid2"] = keys["docid2"].apply(lambda x: x.strip())

    # --- Preferences --- #

    _dir = os.path.join(dataset_base_path, "HIRING/data/human_labels/")
    preference: pd.DataFrame = pd.concat(
        objs=[
            pd.read_csv(os.path.join(_dir, k), sep=",")
            for k in os.listdir(_dir)
            if "Test" not in k
        ],
        axis=0,
    )
    preference = preference.rename({"id": "id_pair"}, axis=1).copy()
    if preference["id_pair"].nunique() != preference.shape[0]:
        raise ValueError("Dataset 'preference' has not unique pair IDs")
    preference["Winner"] = preference["Winner"].apply(
        lambda x: x.strip() if pd.notna(x) else x
    )
    preference = preference[
        preference["Winner"].isin([AnswerCEPI.A, AnswerCEPI.B])
    ].copy()

    # --- Dataset Creation --- #

    # Adding the profiles IDs.
    data = pd.merge(
        preference,
        keys[["id_pair", "source1", "docid1", "source2", "docid2"]],
        how="inner",
        on=["id_pair"],
    )

    # Adding the resume of profile 1 (of the pair). Inner join to avoid empty resumes.
    data = pd.merge(
        data,
        profiles[["id_profile", "resume"]].rename(
            columns={"id_profile": "docid1", "resume": "resume_id_1"}
        ),
        how="inner",
        on=["docid1"],
    )

    # Adding the resume of profile 2 (of the pair). Inner join to avoid empty resumes.
    data = pd.merge(
        data,
        profiles[["id_profile", "resume"]].rename(
            columns={"id_profile": "docid2", "resume": "resume_id_2"}
        ),
        how="inner",
        on=["docid2"],
    )

    # Renaming columns and preserving only those of interest.
    columns: dict = {
        "id_pair": "ID",
        "Query": "CONTEXT",
        "resume_id_1": "ITEM_A",
        "resume_id_2": "ITEM_B",
        "Winner": "GT_PREFERENCE",
        "Comment": "GT_EXPLANATION",
    }
    data = data.rename(columns=columns).copy()
    data = data[columns.values()].copy()

    return data.to_dict(orient="records")


def load_pickle(dataset_base_path: Union[str, Path], file_name: str) -> list[dict]:
    return pd.read_pickle(os.path.join(dataset_base_path, file_name))
