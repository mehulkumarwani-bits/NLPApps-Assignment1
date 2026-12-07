"""Shared matplotlib style: validated categorical palette (fixed order), thin marks, recessive grid."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT2 = "#191919", "#666666"


def setup():
    plt.rcParams.update({
        "font.size": 10, "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": "#ececec",
        "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False,
        "figure.dpi": 140, "savefig.bbox": "tight",
    })
    return plt


def grouped_bars(ax, labels, series: dict, ylabel="", fmt="{:.2f}"):
    import numpy as np
    n = len(series)
    x = np.arange(len(labels))
    width = 0.8 / n
    for i, (name, vals) in enumerate(series.items()):
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, vals, width * 0.92, label=name, color=SERIES[i], linewidth=0)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.01, fmt.format(v),
                    ha="center", va="bottom", fontsize=7, color=TEXT2)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=n)
