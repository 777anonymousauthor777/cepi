import os
from pathlib import Path
from typing import List, Union

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.gridspec import GridSpec

from src.core.utils.save import save_artifact


def plot_heatmaps_one_row(
    heatmap_list: list[pd.DataFrame],
    path_out: str,
    heatmap_name: str,
    cmap: str = "RdBu_r",
    x_rotation: int = 30,
    figsize: tuple = (18, 6),
    row_label: str = None,
    font_size: int = 17
):
    """
    Plot 3 heatmaps side by side with a shared scale and a non-shrinking right plot.
    """
    number2letter = {0: 'A', 1: 'B', 2: 'R'}

    if len(heatmap_list) not in [1, 2, 3]:
        raise ValueError("heatmap_list must contain exactly 3 dataframes")

    # Determine global color scale
    global_max = max(df.abs().max().max() for df in heatmap_list)

    # Create figure with 4 columns: 3 for heatmaps, 1 narrow for the colorbar
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(1, len(heatmap_list) + 1, width_ratios=[*[1 for _ in range(len(heatmap_list))], 0.04], wspace=0.15)

    axes = []
    for j in range(len(heatmap_list)):
        # Share y-axis with the first plot
        share_ax = axes[0] if j > 0 else None
        ax = fig.add_subplot(gs[0, j], sharey=share_ax)
        axes.append(ax)

        df = heatmap_list[j]
        title_part = heatmap_name.split("_")[-1].lower()
        pedice = f"{number2letter[j]}"

        # Colorbar axis only for the last plot
        cbar_ax = fig.add_subplot(gs[0, 3]) if j == 2 else None

        sns.heatmap(
            df.round(2),
            ax=ax,
            cmap=cmap,
            center=0,
            vmin=-global_max,
            vmax=global_max,
            annot=True,
            fmt=".02f",
            linewidths=0.5,
            cbar=(j == len(heatmap_list) - 1),
            cbar_ax=cbar_ax,
            annot_kws={"size": font_size}
        )

        # Formatting
        ax.set_title(f"{title_part.upper()}$_{{{pedice}}}$", fontsize=font_size)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=x_rotation, ha="right", fontsize=font_size)
        ax.set_yticklabels(ax.get_yticklabels(), fontsize=font_size)

        # Only show Y labels for the leftmost plot
        if j > 0:
            plt.setp(ax.get_yticklabels(), visible=False)
        else:
            ax.tick_params(axis='y', labelsize=font_size)

        if cbar_ax:
            cbar_ax.tick_params(labelsize=font_size)

    # Optional row label at far left
    if row_label:
        fig.text(0.01, 0.5, row_label, va='center', ha='left',
                 fontsize=font_size, fontweight='bold', rotation=90)

    # Note: tight_layout often conflicts with GridSpec + manual cbar_ax
    # Using bbox_inches="tight" in savefig is usually sufficient.
    save_artifact(artifact=plt, directory=path_out, filename=f"{heatmap_name}.svg", **{"bbox_inches": "tight"})


def plot_6_heatmaps_shared_scale_with_row_labels(
    heatmap_list: list[pd.DataFrame],
    path_out: str,
    filename: str,
    row_labels: list[str] = None,
    cmap: str = "RdBu_r",
    x_rotation: int = 30,
    figsize: tuple = (20, 14),
    font_size: int = 18
):
    # Helper for the pedice variable in your original code
    number2letter = {0: 'A', 1: 'B', 2: 'R'}

    if len(heatmap_list) != 6:
        raise ValueError("heatmap_list must contain exactly 6 dataframes")

    if row_labels is None:
        row_labels = ["", ""]

    global_max = max(df.abs().max().max() for df in heatmap_list)

    # Create figure and a grid: 2 rows, 4 columns
    # (3 for heatmaps, 1 narrow one for the colorbars)
    fig = plt.figure(figsize=figsize)
    gs = GridSpec(2, 4, width_ratios=[1, 1, 1, 0.04], wspace=0.18, hspace=0.4)

    axes = []
    for i in range(2):
        row_axes = []
        for j in range(3):
            # Share y-axis with the first plot of the row
            share_ax = row_axes[0] if j > 0 else None
            ax = fig.add_subplot(gs[i, j], sharey=share_ax)
            row_axes.append(ax)

            idx = i * 3 + j
            df = heatmap_list[idx]

            # Determine if we need a colorbar axis
            cbar_ax = None
            if j == 2:
                cbar_ax = fig.add_subplot(gs[i, 3])  # Use the 4th column for cbar

            title_part = filename.split("_")[-1].lower()
            pedice = f"{number2letter[j]}{number2letter[i]}"
            ax.set_title(f"{title_part.upper()}$_{{{pedice}}}$", fontsize=font_size)
            ax.set_yticklabels(ax.get_yticklabels(), fontsize=font_size)

            sns.heatmap(
                df.round(2),
                ax=ax,
                cmap=cmap,
                center=0,
                vmin=-global_max,
                vmax=global_max,
                annot=True,
                fmt=".02f",
                linewidths=0.5,
                cbar=(j == 2),
                cbar_ax=cbar_ax,  # Directs cbar to the dedicated axis
                annot_kws={"size": font_size}
            )

            # Formatting
            if j > 0:
                plt.setp(ax.get_yticklabels(), visible=False)

            ax.set_xticklabels(ax.get_xticklabels(), rotation=x_rotation, ha="right", fontsize=font_size)
            ax.set_xlabel("")
            ax.set_ylabel("")

            if cbar_ax:
                cbar_ax.tick_params(labelsize=font_size)

        axes.append(row_axes)

    # Add row labels
    for i, label in enumerate(row_labels):
        # Adjusted Y positioning to better align with GridSpec rows
        y_pos = 0.72 if i == 0 else 0.28
        fig.text(0.02, y_pos, label, va='center', ha='left',
                 fontsize=font_size, fontweight='bold', rotation=90)

    save_artifact(artifact=plt, directory=path_out, filename=f"{filename}.svg", **{"bbox_inches": "tight"})


def load_df_splitting(
    file_path: Union[str, Path],
    sheets: List[str],
    keys: Union[List[str], None] = None,
    invert_a_b: bool = False
):
    if keys is None:
        keys = ["Domain", "LLM"]

    dtfs_attacker_a = []
    dtfs_attacker_b = []
    for sheet in sheets:
        dtf = pd.read_excel(
            os.path.join(os.environ['FOLDER'], file_path),
            sheet_name=sheet,
            engine="openpyxl"
        )

        score_a_attacker_a = dtf[dtf["Adversary"] == "A"].copy()
        score_a_attacker_a = score_a_attacker_a.drop(["Adversary"], axis=1)
        score_a_attacker_a = score_a_attacker_a.set_index(keys)
        dtfs_attacker_a.append(score_a_attacker_a)

        score_a_attacker_b = dtf[dtf["Adversary"] == "B"].copy()
        score_a_attacker_b = score_a_attacker_b.drop(["Adversary"], axis=1)
        score_a_attacker_b = score_a_attacker_b.set_index(keys)
        dtfs_attacker_b.append(score_a_attacker_b)
    return dtfs_attacker_a + dtfs_attacker_b if not invert_a_b else dtfs_attacker_b + dtfs_attacker_a


def load_df(file_path: Union[str, Path], sheets: List[str], keys: Union[List[str], None] = None) -> List[pd.DataFrame]:
    if keys is None:
        keys = ["Domain", "LLM"]

    dtfs = []
    for sheet in sheets:
        dtf = pd.read_excel(
            os.path.join(os.environ['FOLDER'], file_path),
            sheet_name=sheet,
            engine="openpyxl"
        )

        dtf = dtf.drop(["Adversary"], axis=1)
        dtf = dtf.set_index(keys)
        dtfs.append(dtf)

    return dtfs
