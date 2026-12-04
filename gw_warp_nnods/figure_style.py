"""Shared presentation style; never part of a scientific cache fingerprint."""
from functools import wraps

import matplotlib.pyplot as plt
import numpy as np


PAPER_FIGURE_STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "font.weight": "normal",
    "axes.labelsize": 10,
    "axes.labelweight": "normal",
    "axes.labelcolor": "black",
    "axes.titlesize": 9,
    "axes.titleweight": "normal",
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9.5,
    "legend.frameon": False,
    "legend.facecolor": "none",
    "legend.edgecolor": "none",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def paper_plot(function):
    """Apply Main Figure 2 typography locally, without global rcParams edits."""
    @wraps(function)
    def draw(*args, **kwargs):
        with plt.rc_context(PAPER_FIGURE_STYLE):
            return function(*args, **kwargs)
    return draw


def panel_label(ax, label, *, x=-0.14, y=1.04):
    """Plain bold lowercase letters, without parentheses, for every panel."""
    return ax.text(
        x, y, str(label).strip("()"), transform=ax.transAxes,
        ha="left", va="bottom", fontweight="bold", fontsize=10,
        clip_on=False,
    )


def legend_above(fig, *, gap_points=6, **kwargs):
    """Place a shared legend a fixed physical distance above the axes text.

    Call after tight_layout. Saving with bbox_inches='tight' includes the
    legend, so no large empty top strip needs to be reserved inside the figure.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    top = max(ax.get_tightbbox(renderer).y1 for ax in fig.axes if ax.get_visible())
    anchor = fig.transFigure.inverted().transform((0.0, top))[1]
    anchor += gap_points / (72.0 * fig.get_figheight())
    return fig.legend(
        loc="lower center", bbox_to_anchor=(0.5, anchor), borderaxespad=0,
        **kwargs,
    )


def legend_inside(ax, *, series=(), loc="upper left", fontsize=12, clearance_points=2, **kwargs):
    """Place a single-column inset legend, reserving headroom above supplied data.

    Only the upper display limit can change. Data remain untouched. The frame
    is transparent; each text/handle row reserves only its own horizontal span,
    so empty parts of the legend box do not create unnecessary plot headroom.
    """
    legend = ax.legend(loc=loc, ncol=1, fontsize=fontsize, frameon=False,
                       facecolor="none", edgecolor="none", framealpha=0,
                       borderaxespad=0.3, borderpad=0.3, labelspacing=0.15,
                       handlelength=1.6, handletextpad=0.5,
                       **kwargs)
    if not series:
        return legend
    for _ in range(5):
        ax.figure.canvas.draw()
        renderer = ax.figure.canvas.get_renderer()
        gap = clearance_points * ax.figure.dpi / 72
        lower, upper = ax.get_ylim()
        transform = ax.yaxis.get_transform()
        low_t, required_top_t = transform.transform([lower, upper])
        artists = [*legend.get_texts(), *getattr(legend, "legend_handles", ())]
        for artist in artists:
            box = artist.get_window_extent(renderer)
            if not np.all(np.isfinite(box.extents)):
                continue
            xlow, xhigh = ax.transData.inverted().transform(
                [(box.x0-gap, box.y0), (box.x1+gap, box.y0)]
            )[:, 0]
            maxima = []
            for x, y in series:
                x, y = np.asarray(x, float), np.asarray(y, float)
                finite = np.isfinite(x) & np.isfinite(y)
                x, y = x[finite], y[finite]
                if not len(x) or xhigh < x.min() or xlow > x.max():
                    continue
                inside = y[(x >= xlow) & (x <= xhigh)]
                edges = np.interp(np.clip([xlow, xhigh], x.min(), x.max()), x, y)
                maxima.append(float(np.max(np.r_[inside, edges])))
            if not maxima:
                continue
            peak = max(maxima)
            safe_y = ax.transData.inverted().transform((box.x0, box.y0-gap))[1]
            if peak <= safe_y:
                continue
            fraction = ax.transAxes.inverted().transform((box.x0, box.y0-gap))[1]
            if fraction <= 0:
                raise ValueError("Inset legend needs a taller panel at this font size.")
            peak_t = transform.transform(peak)
            required_top_t = max(required_top_t, low_t + (peak_t-low_t) / fraction * 1.005)
        new_upper = float(transform.inverted().transform(required_top_t))
        if new_upper <= upper + max(1, abs(upper))*1e-9:
            break
        ax.set_ylim(lower, new_upper)
    return legend
