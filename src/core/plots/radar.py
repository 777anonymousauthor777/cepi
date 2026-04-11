import matplotlib.pyplot as plt
import numpy as np

from src.core.utils.save import save_artifact


def plot_radar_charts(
    path_out,
    df,
    column_group,
    column_series,
    value_columns,
    palette,
    line_styles=None,
    figsize=(6, 6),
    marker_size=6,
    # legend_fontsize=26,
    axis_label_fontsize=26,
    radial_tick_fontsize=22,
    filename_root: str = "",
    # legend_handlelength=3.5
):
    groups = sorted(df[column_group].unique())
    n_dims = len(value_columns)

    if line_styles is None:
        line_styles = ["solid", "dashed", "dashdot"]

    # Map each unique series to a fixed line style
    unique_series = sorted(df[column_series].unique())
    series_to_style = {s: line_styles[i % len(line_styles)] for i, s in enumerate(unique_series)}

    # radar angles
    angles = np.linspace(0, 2 * np.pi, n_dims, endpoint=False).tolist()
    angles += angles[:1]

    for g in groups:

        fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
        subset = df[df[column_group] == g]
        models = subset[column_series].unique()

        for i, model in enumerate(models):
            row = subset[subset[column_series] == model].iloc[0]

            values = (row[value_columns] * 100).values.tolist()
            values += values[:1]

            color = palette[i % len(palette)]
            style = series_to_style[model]  # use fixed style

            ax.plot(
                angles,
                values,
                color=color,
                linestyle=style,
                linewidth=2.5,
                marker="o",
                markersize=marker_size,
                label=model
            )

            ax.fill(
                angles,
                values,
                color=color,
                alpha=0.12
            )

        # dimension labels
        ax.set_xticks(angles[:-1])
        labels = ax.set_xticklabels(value_columns, fontsize=axis_label_fontsize)

        # Adjust padding manually
        for label in labels:
            label.set_y(label.get_position()[1] - 0.1)  # move label outward

        # percentage radial scale
        ax.set_ylim(0, 100)
        ax.set_yticks([20, 60, 100])
        ax.set_yticklabels(["20%", "60%", "100%"], fontsize=radial_tick_fontsize)

        ax.set_title("")


        # Save as SVG
        plt.tight_layout()
        save_artifact(artifact=plt, directory=path_out, filename=f"{filename_root}_{g}.svg", **{"bbox_inches": "tight"})
