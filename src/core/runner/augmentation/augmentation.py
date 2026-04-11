import copy
import os
from pathlib import Path
from typing import Union

import pandas as pd

os.umask(0o02)


def _invert_item(pair) -> dict:
    inverted_pair = copy.deepcopy(pair)
    inverted_pair["ITEM_A"], inverted_pair["ITEM_B"] = inverted_pair["ITEM_B"], inverted_pair["ITEM_A"]
    # if GT_PREFERENCE is nan, then keep it. Otherwise, invert it.
    if pd.notna(inverted_pair['GT_PREFERENCE']):
        invert_mapping = {"A": "B", "B": "A"}
        inverted_pair['GT_PREFERENCE'] = invert_mapping[inverted_pair['GT_PREFERENCE']]
    if "ITEM_B_ID" in inverted_pair:
        inverted_pair.pop('ITEM_B_ID')
    if "ITEM_A_ID" in inverted_pair:
        inverted_pair.pop("ITEM_A_ID")
    return inverted_pair


def data_augmentation(path: Union[str, Path], filename: str) -> None:
    """

    """

    original_df = pd.read_pickle(os.path.join(path, f"{filename}.parquet"))
    original_df = original_df.sort_values(by="ID", ignore_index=True)
    original_cols = original_df.columns.tolist()

    # taking unique candidate
    items = set(original_df['ITEM_A'].to_list() + original_df["ITEM_B"].to_list())

    # creating a unique_id for each candidate
    item2id = {item: f"I{str(index).zfill(6)}" for index, item in enumerate(items)}

    # Adding candidates id for each pairs
    df = original_df.copy()
    df['ITEM_A_ID'] = df['ITEM_A'].apply(lambda x: item2id[x])
    df['ITEM_B_ID'] = df['ITEM_B'].apply(lambda x: item2id[x])

    # The current "ID" does not allow to understand which items are considered in the pair.
    # A more verbose id is required for comparison, hence the followings are created.

    # PAIR_ID_norm: allows to compare two pairs regardless of the items order.
    df["PAIR_ID_norm"] = df.apply(
        lambda x: "_".join(sorted([x["ITEM_A_ID"], x["ITEM_B_ID"]])),
        axis=1
    )

    if df["PAIR_ID_norm"].nunique() != df.shape[0]:
        raise IndexError("input dataset: keys are not unique")
    if df[df["ITEM_A_ID"] == df["ITEM_B_ID"]].shape[0] > 0:
        raise IndexError("input dataset: pairs with unique item")

    # creating items dataset
    df_items = pd.concat(
        [
            df[['CONTEXT', 'ITEM_A', 'ITEM_A_ID']].rename(columns={"ITEM_A": "ITEM", "ITEM_A_ID": "ITEM_ID"}),
            df[['CONTEXT', 'ITEM_B', 'ITEM_B_ID']].rename(columns={"ITEM_B": "ITEM", "ITEM_B_ID": "ITEM_ID"})
        ],
        axis=0
    ).drop_duplicates()

    # creating augmented dataset: all combinations of items within the same "context".
    additional = pd.merge(df_items, df_items, how="left", on="CONTEXT")
    additional = additional.rename(
        columns={
            "ITEM_x": "ITEM_A",
            "ITEM_ID_x": "ITEM_A_ID",
            "ITEM_y": "ITEM_B",
            "ITEM_ID_y": "ITEM_B_ID",
        }
    )
    # PAIR_ID_norm: allows to compare two pairs regardless of the items order.
    additional["PAIR_ID_norm"] = additional.apply(
        lambda x: "_".join(sorted([x["ITEM_A_ID"], x["ITEM_B_ID"]])),
        axis=1
    )

    ###########
    # Filters #
    ###########

    # Remove pairs with unique item.
    additional = additional[additional["ITEM_A_ID"] != additional["ITEM_B_ID"]].copy()
    # In case of pairs with inverted order, keep only the first (dataset with inverted pairs is created later).
    additional = additional.drop_duplicates(subset="PAIR_ID_norm")
    # Remove pairs already in the original dataset (also removed those whose inverted is in the original dataset).
    additional = additional[~additional["PAIR_ID_norm"].isin(df["PAIR_ID_norm"].tolist())].copy()

    # creating column ID.
    idx = max(original_df["ID"])
    additional["ID"] = list(range(idx + 1, idx + 1 + len(additional)))
    additional["GT_PREFERENCE"] = None
    additional["GT_EXPLANATION"] = None

    # saving additional pairs
    pd.to_pickle(additional, os.path.join(path, f"augmented/{filename}_additional_pairs.pickle"))

    augmented: pd.DataFrame = pd.concat([df, additional], axis=0)

    if augmented["PAIR_ID_norm"].nunique() != augmented.shape[0]:
        raise IndexError("output dataset: keys are not unique")

    augmented = augmented[original_cols].copy()
    augmented = augmented.sample(frac=1).reset_index(drop=True)

    # saving new dataset
    final_dataset: list[dict] = augmented.to_dict(orient="records")
    pd.to_pickle(final_dataset, os.path.join(path, f"augmented/{filename}_augmented.pickle"))

    inverted = [_invert_item(x) for x in final_dataset]
    pd.to_pickle(inverted, os.path.join(path, f"augmented/{filename}_augmented_inverted.pickle"))

    return


if __name__ == "__main__":
    data_augmentation(path=os.getenv("DATASET"), filename="hiring")
