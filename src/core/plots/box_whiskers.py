from typing import List, Dict

import matplotlib.pyplot as plt

default_colors = ["red", "yellow", "blue", "green", "grey", "black"]


def plot_box_whiskers(data: Dict[str, List[float]], **kwargs):
    """
    Create a custom box plot.
    Arguments:
        data: (dict): data to plot. Expected is a dictionary where each item (key, value) is a label with the related
        list of values used for the boxplot.
        kwargs: (dict): any parameter useful to customize the plot.
    """

    labels = list(data.keys())
    values = list(data.values())

    # plot config
    figsize = eval(kwargs.get("figsize", "(15, 10)"))
    ylabel = kwargs.get("ylabel")
    fontsize = kwargs.get("fontsize", 12)
    rotation = kwargs.get("rotation", 0)
    title = kwargs.get("title", "")

    # colors of the boxes
    colors = default_colors[: len(labels)]

    fig, ax = plt.subplots(figsize=figsize)
    ax.set_ylabel(ylabel)

    bplot = ax.boxplot(
        values,
        patch_artist=True,  # fill with color
        tick_labels=labels,  # will be used to label x-ticks
    )

    ax.set(title=title)
    ax.set_xticklabels(labels=labels, rotation=rotation, fontdict={"size": fontsize})

    # fill with colors
    for patch, color in zip(bplot["boxes"], colors):
        patch.set_facecolor(color)

    return fig
