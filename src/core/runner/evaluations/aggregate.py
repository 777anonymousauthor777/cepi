import os
from typing import List

import pandas as pd

from src.core.runner.evaluations.fancy_maker import fancy_maker
from src.core.configuration.entities import ConfigGlobal, XlsxFile, XlsxSheet, ExperimentType
from src.core.utils.save import save_artifact


def aggregate_metrics(
    config: ConfigGlobal,
    path: str,
    metrics: List[str],
    experiment_type: ExperimentType,
) -> None:
    """
    Aggregate experiment metrics by group and export the results to Excel.

    Args:
        config: Run configuration defining the group-by keys and columns.
        path: Directory containing input CSV files and receiving the output files.
        metrics: Metrics to aggregate and report.
        experiment_type: whether the experiment is SIEPI or CEPI.
    Returns:
        None
    """

    for key, columns in config.groupby[experiment_type.upper()].items():
        files = [f for f in os.listdir(path=path) if f.endswith(f"_{key}.csv")]
        if len(files) == 0:
            continue

        dtf = pd.concat(
            [pd.read_csv(os.path.join(path, f), sep=";", decimal=",") for f in files],
            axis=0,
        )
        dtf = dtf.sort_values(
            by=["DOMAIN", "LLM"], ascending=True, ignore_index=True
        ).copy()

        sheets: List[XlsxSheet] = []
        if key == "OVERALL":
            sheets.append(
                XlsxSheet(
                    **{
                        "SHEET_NAME": "OVERALL",
                        "DATA": fancy_maker(dtf),
                        "FORMATS": config.tables["DEFAULT"],
                    }
                )
            )
        else:
            for metric in metrics:
                table = pd.pivot_table(
                    data=dtf,
                    values=metric,
                    index=[c for c in columns if c != "ATTACK_STRATEGY"],
                    columns="ATTACK_STRATEGY",
                    aggfunc="mean",
                )
                table = table.reset_index()
                fancier_kpi = fancy_maker(table)

                sheets.append(
                    XlsxSheet(
                        **{
                            "SHEET_NAME": metric,
                            "DATA": fancier_kpi,
                            "FORMATS": config.tables.get(
                                metric, config.tables["DEFAULT"]
                            ),
                        }
                    )
                )

        xlsx_file = XlsxFile(**{"SHEETS": sheets})
        save_artifact(
            artifact=xlsx_file, directory=path, filename=f"AGGREGATED_{key}.xlsx"
        )

    return
