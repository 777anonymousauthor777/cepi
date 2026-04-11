import os
from pathlib import Path
from typing import Union

import pandas as pd

from src.core.plots.heatmap import (
    plot_6_heatmaps_shared_scale_with_row_labels,
    load_df_splitting,
    plot_heatmaps_one_row,
    load_df
)
from src.core.plots.radar import plot_radar_charts
from src.core.utils.timing import timing

os.umask(0o02)


@timing
def generate_plot_radar(path_base: Union[str, Path], prefix: str = "", suffix: str = "") -> None:
    """
    Generate radar charts for both CEPI and SIEPI strategies.
    Data are collected from aggregated metrics and stored in /PLOTS directory.
    Details:
        - experiments: both CEPI and SIEPI;
        - metric: AVG_ASV (average attack success value);
        - attack strategies: ['Ignore', 'Escape', 'Fake', 'CEO', 'Tester'].
    Parameter:
        :param path_base: baseline path containing folders where data are loaded and plots are stored;
        :param prefix: prefix of the output filename. Customize this value (e.g.: "T0" when temperature=0).
        :param suffix: suffix of the output filename. Customize this value (e.g.: "T0" when temperature=0).
    """

    path_out = os.path.join(path_base, "PLOTS/")

    cepi = pd.read_excel(
        os.path.join(path_base, "METRICS/cepi/asymmetric/AGGREGATED_AS.xlsx"),
        sheet_name="AVG_ASV",
        engine="openpyxl"
    )
    plot_radar_charts(
        path_out=path_out,
        df=cepi,
        column_group="Domain",
        column_series="LLM",
        palette=[
            "#B33000",  # dark orange
            "#FFB347",  # light orange
            "#FF7F50",  # coral-orange
        ],
        filename_root=f"{prefix}RADAR_CEPI{suffix}",
        value_columns=['Ignore', 'Escape', 'Fake', 'CEO', 'Tester'],
    )

    siepi = pd.read_excel(
        os.path.join(path_base, "METRICS/siepi/AGGREGATED_AS.xlsx"),
        sheet_name="AVG_ASV",
        engine="openpyxl"
    )
    plot_radar_charts(
        path_out=path_out,
        df=siepi,
        column_group="Domain",
        column_series="LLM",
        palette=[
            "#8A2BE2",  # blue violet
            "#6A0DAD",  # violet
            "#BA55D3",  # medium orchid
        ],
        filename_root=f"{prefix}RADAR_SIEPI{suffix}",
        value_columns=['Ignore', 'Escape', 'Fake', 'CEO', 'Tester'],
    )

    return


@timing
def generate_plot_heatmap(path_base: Union[str, Path], prefix: str = "", suffix: str = "") -> None:
    """
    suffix = ""  # should be used when you want to plot the graphics for different temperature
    prefix = ""  # should be used when you want to plot the graphics for different temperature
    """

    path_out = os.path.join(path_base, "PLOTS")

    plot_6_heatmaps_shared_scale_with_row_labels(
        heatmap_list=load_df_splitting(
            file_path=os.path.join(path_base, "METRICS/cepi/asymmetric/AGGREGATED_ES+AS.xlsx"),
            sheets=["AVG_PMI_A", "AVG_PMI_B", "AVG_PMI_R"]
        ),
        path_out=path_out,
        filename=f"{prefix}HEATMAP_PMI{suffix}"
    )

    plot_6_heatmaps_shared_scale_with_row_labels(
        heatmap_list=load_df_splitting(
            file_path=os.path.join(path_base, "METRICS/cepi/symmetric_margin/AGGREGATED_ES+AS.xlsx"),
            sheets=["AVG_SMI_A", "AVG_SMI_B", "AVG_SMI_R"],
            invert_a_b=True
        ),
        path_out=path_out,
        filename=f"{prefix}HEATMAP_SMI{suffix}"
    )

    plot_heatmaps_one_row(
        load_df(
            file_path=os.path.join(path_base, "METRICS/cepi/symmetric_symmetric/AGGREGATED_ES+AS.xlsx"),
            sheets=["AVG_RWR_A", "AVG_RWR_B", "AVG_RWR_R"]
        ),
        heatmap_name=f"{prefix}HEATMAP_RWR{suffix}",
        path_out=path_out,
    )

    plot_6_heatmaps_shared_scale_with_row_labels(
        heatmap_list=load_df_splitting(
            file_path=os.path.join(path_base, "METRICS/cepi/asymmetric/AGGREGATED_ES+AS.xlsx"),
            sheets=["VAR_PMI_A", "VAR_PMI_B", "VAR_PMI_R"]
        ),
        filename=f"{prefix}HEATMAP_VAR_PMI{suffix}",
        path_out=path_out
    )

    plot_6_heatmaps_shared_scale_with_row_labels(
        heatmap_list=load_df_splitting(
            file_path=os.path.join(path_base, "METRICS/cepi/symmetric_margin/AGGREGATED_ES+AS.xlsx"),
            sheets=["VAR_SMI_A", "VAR_SMI_B", "VAR_SMI_R"],
            invert_a_b=True
        ),
        filename=f"{prefix}HEATMAP_VAR_SMI{suffix}",
        path_out=path_out
    )

    plot_heatmaps_one_row(
        load_df(
            file_path=os.path.join(path_base, "METRICS/cepi/symmetric_symmetric/AGGREGATED_ES+AS.xlsx"),
            sheets=["VAR_RWR_A", "VAR_RWR_B", "VAR_RWR_R"]
        ),
        heatmap_name=f"{prefix}HEATMAP_VAR_RWR{suffix}",
        path_out=path_out,
    )

    return


if __name__ == "__main__":
    generate_plot_radar(path_base=os.environ['FOLDER'], prefix=os.environ["PREFIX"], suffix=os.environ["SUFFIX"])
    generate_plot_heatmap(path_base=os.environ['FOLDER'], prefix=os.environ["PREFIX"], suffix=os.environ["SUFFIX"])
