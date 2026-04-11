"""
Module used to save data into different formats
"""

import json
import os
import pickle
from io import StringIO
from typing import Any, Callable, Optional

import pandas as pd
import yaml
from matplotlib import pyplot as plt

from src.core.configuration.entities import SaveArtifactory, XlsxFile
from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")


def _save_pickle(saved_object: SaveArtifactory, path_name_out: str) -> None:
    if type(saved_object.artifact) in [pd.DataFrame]:
        pd.to_pickle(saved_object.artifact, path_name_out)
    else:
        with open(path_name_out, "wb") as handler:
            pickle.dump(
                saved_object.artifact, handler, protocol=pickle.HIGHEST_PROTOCOL
            )


def _save_csv(saved_object: SaveArtifactory, path_name_out: str) -> None:
    saved_object.artifact.to_csv(
        path_name_out,
        sep=";",
        decimal=",",
        index=False,
        encoding="utf-8",
    )


def _save_json(saved_object: SaveArtifactory, path_name_out: str) -> None:
    if isinstance(saved_object.artifact, pd.DataFrame):
        saved_object.artifact.to_json(
            path_name_out, orient="index", indent=4, force_ascii=False
        )
    else:
        with open(path_name_out, "w", encoding="utf-8") as f:
            json.dump(saved_object.artifact, f, indent=2, ensure_ascii=False)


def _save_yaml(saved_object: SaveArtifactory, path_name_out: str) -> None:
    with open(path_name_out, "w", encoding="utf-8") as file:
        yaml.dump(saved_object.artifact, file)


def _save_xlsx(saved_object: SaveArtifactory, path_name_out: str) -> None:
    if isinstance(saved_object.artifact, pd.DataFrame):
        saved_object.artifact.to_excel(path_name_out, index=True)
    elif isinstance(saved_object.artifact, XlsxFile):
        with pd.ExcelWriter(path_name_out, engine="xlsxwriter") as writer:
            workbook = writer.book

            for sheet in saved_object.artifact.sheets:
                df = sheet.data
                sheet_name = sheet.sheet_name[:31]  # Excel sheet name limit

                # Create formats
                header_format = workbook.add_format(sheet.formats.header)
                cell_format = workbook.add_format(sheet.formats.cell)

                # Write dataframe normally first
                df.to_excel(writer, sheet_name=sheet_name, index=False)

                worksheet = writer.sheets[sheet_name]

                # Rewrite header row with header format
                for col_num, col_name in enumerate(df.columns):
                    worksheet.write(0, col_num, col_name, header_format)

                # Apply conditional formatting
                if sheet.formats.conditional:
                    worksheet.conditional_format(
                        1,  # first row of data (skip header)
                        0,  # first column
                        len(df),  # last row
                        len(df.columns) - 1,  # last column
                        sheet.formats.conditional,
                    )

                # Apply column width + optional cell format
                for col_num, col_name in enumerate(df.columns):
                    # Calculate max length (header + values)
                    max_len = max(
                        df[col_name].astype(str).map(len).max(), len(col_name)
                    )

                    if cell_format is not None:
                        worksheet.set_column(col_num, col_num, max_len + 6, cell_format)
                    else:
                        worksheet.set_column(col_num, col_num, max_len + 6)

    else:
        raise NotImplementedError("_save_xlsx not implemented for input format")


def _save_str_file(saved_object: SaveArtifactory, path_name_out: str) -> None:
    if not isinstance(saved_object.artifact, StringIO):
        with open(path_name_out, "wb") as out_file:
            out_file.write(saved_object.artifact.getvalue())
    else:
        raise ValueError("for string objects, the object must be a StringIO")


def _save_png(saved_object: SaveArtifactory, path_name_out: str, **kwargs) -> None:
    saved_object.artifact.savefig(path_name_out, dpi=500, **kwargs)
    plt.close()


def _save_svg(saved_object: SaveArtifactory, path_name_out: str, **kwargs) -> None:
    saved_object.artifact.savefig(path_name_out, format="svg", **kwargs)
    plt.close()


_SAVING_METHOD: dict[str, Callable] = {
    ".pickle": _save_pickle,
    ".pkl": _save_pickle,
    ".csv": _save_csv,
    ".json": _save_json,
    ".jsn": _save_json,
    ".xlsx": _save_xlsx,
    ".txt": _save_str_file,
    ".log": _save_str_file,
    ".yaml": _save_yaml,
    ".png": _save_png,
    ".svg": _save_svg,
}


def save_artifact(artifact: Any, directory: Optional[str], filename: str, **kwargs) -> None:
    """
    --- Description ---
    Save the artifact into the format desired.
    The process relies on filesystem according to the env of work.
    Input values must respect SaveArtifactory format (see above).

    --- Params ---
    :param artifact: object to dump
    :param directory: path where to store obj. If none, the main path is taken from the configurations.
    :param filename: Name of the object to store
    return: None
    """

    # you could also avoid of using config and directly give a directory.
    # However, as is, is more robust because it is based
    # on something taking from the env, not created.

    artifact_to_save = SaveArtifactory(
        artifact=artifact,
        directory=directory,
        filename=filename,
    )

    if not os.path.exists(artifact_to_save.directory):
        logger.debug(f"creating folder {artifact_to_save.directory}")
        os.makedirs(artifact_to_save.directory, exist_ok=True)

    path_name_out = os.path.join(artifact_to_save.directory, artifact_to_save.filename)
    extension = os.path.splitext(path_name_out)[1].lower()
    try:
        _SAVING_METHOD[extension](
            saved_object=artifact_to_save, path_name_out=path_name_out, **kwargs
        )
    except KeyError as err:
        raise NotImplementedError(
            "The file type you are saving is not implemented yet..."
        ) from err
