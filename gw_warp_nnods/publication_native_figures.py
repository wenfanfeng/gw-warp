"""Render the native-model figures from the published numerical tables."""

import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, MultipleLocator
import numpy as np

from .figure_style import PAPER_FIGURE_STYLE, legend_above, legend_inside, panel_label
from .plots import INJECTED_TRUTH_COLOUR, POSTERIOR_MEDIAN_COLOUR
from .utils import save_figure_pdf

R_LIMIT = 14.9
PHASE_AMPLITUDE = 0.15
MIXTURE_COLOUR = "#d97706"
STYLES = {"8D": (POSTERIOR_MEDIAN_COLOUR, "--", "s"), "10D": (MIXTURE_COLOUR, "-", "o")}


PANELS = (("z0", r"$z_0$ [kpc]"), ("A0", r"$A_0$ [kpc]"), ("Rw", r"$R_{\rm w}$ [kpc]"),
          ("beta", r"$\beta$"), ("phi0", r"$\phi_0$ [rad]"), ("k_phi", r"$k_\phi$ [rad/kpc]"),
          ("Rf", r"$R_f$ [kpc]"), ("H68_R0", r"$H_{68}(R_0)$ [kpc]"),
          ("h0", r"$h_0$ (narrow) [kpc]"), ("epsilon", r"$\epsilon$"), ("kappa", r"$\kappa$"))

def plot_native_structure(profiles, bins, offsets, output):
    panels = (("amplitude_kpc", r"$A(R)$ [kpc]", r"$\Delta A$ [kpc]"),
              ("phase_rad", r"$\phi_{\rm w}(R)$ [rad]", r"$\Delta\phi_{\rm w}$ [rad]"),
              ("central68_halfwidth_kpc", r"$H_{68}(R)$ [kpc]", r"$\Delta H_{68}$ [kpc]"))
    phase_start = max(p.loc[(p.quantity == "amplitude_kpc") & (p["median"] >= PHASE_AMPLITUDE),
                            "R_kpc"].min() for p in (profiles["10D"], profiles["8D"]))
    bins = bins.assign(phase_rad=np.arctan2(-bins.cosine_coefficient_kpc, bins.sine_coefficient_kpc))
    phase_radii = offsets[(offsets.quantity == "phase_rad") & offsets.display].R_kpc.round(8).unique()
    styles = (("8D", POSTERIOR_MEDIAN_COLOUR, "--", "#dbeafe", "#93c5fd", "s", -.11),
              ("10D", MIXTURE_COLOUR, "-", "#ffedd5", "#fdba74", "o", .11))
    with plt.rc_context(PAPER_FIGURE_STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.70), sharex="col",
                                 gridspec_kw={"height_ratios": [2.17, 1.]})
        handles = {}
        for j, (quantity, label, delta_label) in enumerate(panels):
            upper, lower = axes[:, j]
            parent = bins
            for ax in (upper, lower):
                if quantity == "phase_rad":
                    ax.axvspan(7.4, phase_start, color="#e5e7eb", alpha=.65, lw=0)
                ax.axvspan(R_LIMIT, 16., facecolor="#d1d5db", edgecolor="#9ca3af", alpha=.24,
                           hatch="//", linewidth=0, zorder=1.5)
                ax.grid(alpha=.15)
                ax.set_xlim(7.4, 16.)
                ax.set_xticks([8, 10, 12, 14, 16])
            lower.axhline(0., color=INJECTED_TRUTH_COLOUR, ls="--", lw=.9, zorder=2)
            bands = {}
            for model, colour, ls, light, dark, marker, shift in styles:
                p = profiles[model]
                p = p[p.quantity == quantity]
                rows = offsets[(offsets.model == model) & (offsets.quantity == quantity) & offsets.display]
                if quantity == "phase_rad":
                    p = p[p.R_kpc >= phase_start]
                    rows = rows[rows.R_kpc >= phase_start]
                    parent = bins[(bins.R_kpc >= phase_start) & bins.R_kpc.round(8).isin(phase_radii)]
                bands[model] = (p, dark, colour, ls)
                handles[model + "95"] = upper.fill_between(p.R_kpc, p.q2p5, p.q97p5,
                                                            facecolor=light, alpha=.77, lw=0)
                x = rows.R_kpc.to_numpy() + shift
                y = rows["median"]
                lower.errorbar(x, y, yerr=[y - rows.q2p5, rows.q97p5 - y], fmt="none",
                               ecolor=colour, elinewidth=.7, alpha=.72, capsize=2.0, capthick=.7, zorder=3)
                lower.errorbar(x, y, yerr=[y - rows.q16, rows.q84 - y], fmt=marker, ms=3.6,
                               mfc="white" if model == "8D" else colour, mec=colour, mew=.85,
                               ecolor=colour, elinewidth=2.0, color=colour, zorder=4)
            for model, (p, dark, colour, ls) in bands.items():
                band = upper.fill_between(p.R_kpc, p.q16, p.q84, facecolor=dark, alpha=.49, lw=0)
                line, = upper.plot(p.R_kpc, p["median"], color=colour, ls=ls, lw=1.4, zorder=3)
                handles[model] = (band, line)
            handles["parent"] = upper.scatter(parent.R_kpc, parent[quantity], s=16, facecolor="white",
                                              edgecolor=INJECTED_TRUTH_COLOUR, linewidth=.8, zorder=4)
            upper.set_ylabel(label)
            lower.set(xlabel=r"$R$ [kpc]", ylabel=delta_label)
            lower.locator_params(axis="y", nbins=3)
            if quantity == "amplitude_kpc":
                lower.yaxis.set_major_locator(MultipleLocator(.5))
            lower.margins(y=.12)
            upper.margins(y=.075)
            panel_label(upper, "abc"[j])
        fig.tight_layout(pad=.78, w_pad=.70, h_pad=.28)
        fig.subplots_adjust(hspace=.085)
        keys = ["10D", "8D", "10D95", "8D95", "parent"]
        amplitude_bounds = [p[p.quantity == "amplitude_kpc"] for p in (profiles["10D"], profiles["8D"])]
        clearance = [(p.R_kpc, p.q97p5) for p in amplitude_bounds] + [(bins.R_kpc, bins.amplitude_kpc)]
        legend_inside(axes[0, 0], handles=[handles[k] for k in keys],
                      labels=["10D median & 68%", "8D median & 68%", "10D 95%", "8D 95%", "Parent DWD bins"],
                      loc="upper left", fontsize=8.0, series=clearance, clearance_points=1.6,
                      handler_map={tuple: HandlerTuple(ndivide=1)})
        save_figure_pdf(fig, output, metadata={"CreationDate": None})
        plt.close(fig)

def plot_vertical_profiles(cdf, path):
    groups = list(cdf.groupby(["R_low_kpc", "R_high_kpc"], sort=True))
    if len(groups) != 5:
        raise ValueError("The figure requires the five primary parent bins.")
    with plt.rc_context(PAPER_FIGURE_STYLE):
        fig = plt.figure(figsize=(7.25, 3.82))
        layout = fig.add_gridspec(2, 6, left=.095, right=.99, bottom=.13, top=.932,
                                  hspace=.48, wspace=.65)
        positions = [layout[0, :2], layout[0, 2:4], layout[0, 4:], layout[1, 1:3], layout[1, 3:5]]
        for i, (((low, high), rows), position) in enumerate(zip(groups, positions)):
            ax = fig.add_subplot(position)
            ax.axhline(.68, color="#666666", ls=":", lw=.8, zorder=1.8)
            handles = []
            for label in ("10D", "8D"):
                colour, line, marker = STYLES[label]
                model = rows[rows.model == label]
                band = ax.fill_between(model.h_kpc, model.q16, model.q84, color=colour, alpha=.17, lw=0)
                curve, = ax.plot(model.h_kpc, model["median"], color=colour, ls=line, lw=1.35, zorder=2.6)
                handles.append((band, curve))
                ax.plot(model.H68_kpc.iloc[0], .68, marker=marker, ls="none", ms=3.7, mec=colour,
                        mfc="white" if label == "8D" else colour, mew=.9, zorder=4)
            parent = rows[rows.model == "Parent"]
            step, = ax.step(parent.h_kpc, parent["median"], where="post", color=INJECTED_TRUTH_COLOUR,
                            lw=.95, zorder=2.3)
            ax.plot(parent.H68_kpc.iloc[0], .68, "o", ms=4.9, color=INJECTED_TRUTH_COLOUR,
                    mfc="none", mew=.9, zorder=5)
            ax.set(xlim=(0., 8.), ylim=(0., 1.015), xticks=[0, 2, 4, 6, 8], yticks=[0, .25, .50, .68, 1.],
                   title=fr"${low:g}\leq R<{high:g}$ kpc")
            ax.set_yticklabels(["0", "0.25", "0.50", "0.68", "1"])
            ax.tick_params(axis="both", labelsize=8.1, length=2.8, pad=2)
            ax.tick_params(labelleft=i in (0, 3))
            ax.set_axisbelow(True)
            ax.grid(axis="x", alpha=.13, lw=.5)
            panel_label(ax, "abcde"[i], x=-.14, y=1.025)
            if i == 0:
                ax.legend([*handles, step], ["10D two components", "8D one component", "Native parent"],
                          loc="lower right", fontsize=7.15, handlelength=1.55, handletextpad=.4,
                          borderpad=.2, borderaxespad=.35, labelspacing=.12,
                          handler_map={tuple: HandlerTuple(ndivide=1)})
        fig.supxlabel(r"Distance $h$ from the bin midplane [kpc]", x=.54, y=.005, fontsize=10)
        fig.supylabel("Fraction of sources enclosed", x=.005, y=.53, fontsize=10)
        save_figure_pdf(fig, path, metadata={"CreationDate": None})
        plt.close(fig)


def plot_native_precision(table, path):
    styles = (
        ("10D", "10D two components", MIXTURE_COLOUR, "-"),
        ("8D", "8D one component", POSTERIOR_MEDIAN_COLOUR, "--"),
        ("6D", "6D H3", "#059669", "-."),
    )
    with plt.rc_context(PAPER_FIGURE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.65), sharex=True)
        for model, label, colour, style in styles:
            rows = table.loc[table.model == model].sort_values("R_kpc")
            for ax, field in zip(axes, ("sigma68_kpc", "relative_sigma68_percent")):
                ax.plot(rows.R_kpc, rows[field], lw=1.5, label=label, color=colour, ls=style)
        for letter, ax, ylabel in zip("ab", axes, (r"$\sigma_{68}[A(R)]$ [kpc]", "Relative half-width [%]")):
            ax.set(xlim=(7.4, R_LIMIT), xticks=[8, 10, 12, 14], xlabel=r"$R$ [kpc]", ylabel=ylabel)
            ax.grid(alpha=.15)
            panel_label(ax, letter)
        fig.tight_layout(pad=.85, w_pad=1.25)
        handles, labels = axes[0].get_legend_handles_labels()
        legend_above(fig, handles=handles, labels=labels, ncol=3, columnspacing=1.5)
        save_figure_pdf(fig, path, metadata={"CreationDate": None})
        plt.close(fig)


def plot_native_marginals(table, path):
    palettes = {"8D": ("#dbeafe", "#93c5fd", "#60a5fa"), "10D": ("#ffedd5", "#fdba74", "#fb923c")}
    quantile_limits = (("q0p135", "q99p865"), ("q2p5", "q97p5"), ("q16", "q84"))
    with plt.rc_context(PAPER_FIGURE_STYLE):
        fig = plt.figure(figsize=(8.0, 5.10))
        layout = fig.add_gridspec(3, 8)
        for j, (parameter, label) in enumerate(PANELS):
            col = 2 * (j % 4) + int(j >= 8)
            ax = fig.add_subplot(layout[j // 4, col:col+2])
            rows = table.loc[table.parameter == parameter]
            shared = rows.model.nunique() == 2
            for model, group in rows.groupby("model", sort=False):
                group = group.sort_values("left")
                q = group.iloc[0]
                colour, style, _ = STYLES[model]
                bottom = .5 if shared and model == "10D" else 0.
                top = .5 if shared and model == "8D" else 1.
                for (lo, hi), shade, alpha in zip(quantile_limits, palettes[model], [.48, .34, .26]):
                    ax.axvspan(q[lo], q[hi], ymin=bottom, ymax=top, color=shade, alpha=alpha, lw=0, zorder=0)
                edges = np.r_[group.left.to_numpy(), group.right.iloc[-1]]
                ax.stairs(group.posterior_density, edges, color=colour, fill=True, lw=0, alpha=.14, zorder=1)
                ax.stairs(group.posterior_density, edges, color=colour, ls=style, lw=1.2, zorder=2.5)
                ax.axvline(q["median"], ymin=bottom, ymax=top, color="#111827", lw=1.05, zorder=3)
                ax.axvline(q.selected_coordinate_mode, ymin=bottom, ymax=top,
                           color=INJECTED_TRUTH_COLOUR, ls="--", lw=1.12, zorder=3.2)
            ax.set(xlim=(rows.left.min(), rows.right.max()), ylim=(0., 1.08 * rows.posterior_density.max()))
            ax.set_xlabel(label, labelpad=4)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune="both"))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(axis="x", labelsize=8.2)
            ax.tick_params(axis="y", labelsize=8.0, pad=2)
            ax.grid(alpha=.15)
        fig.tight_layout(pad=.78, w_pad=.65, h_pad=1.05)
        handles = [Line2D([], [], color=STYLES[key][0], ls=STYLES[key][1], lw=1.35, label=label)
                   for key, label in (("10D", "10D posterior (upper bands)"), ("8D", "8D posterior (lower bands)"))]
        handles.extend([Line2D([], [], color="#111827", lw=1.1, label="Posterior median"),
                        Line2D([], [], color=INJECTED_TRUTH_COLOUR, ls="--", lw=1.15,
                               label="Selected-source joint mode")])
        legend_above(fig, handles=handles, ncol=2, fontsize=9, handlelength=1.9, columnspacing=1.6,
                     labelspacing=.25, gap_points=4)
        save_figure_pdf(fig, path, metadata={"CreationDate": None})
        plt.close(fig)
