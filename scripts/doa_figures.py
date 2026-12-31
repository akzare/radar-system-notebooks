"""Draw the two figures of plan section 5.7 from a D2 analysis.json, as PNG files.

    python scripts/doa_figures.py C:/scratch/d2-analysis/analysis.json --output C:/scratch/d2-figures

Figure 1: outlier rate against SNR (Study 1). One row of panels per center-angle distribution, one column
per source set, one file per snapshot count: fig1_outlier_rate_k020.png and fig1_outlier_rate_k200.png.

Figure 2: RMSE against the array-error scale (Study 2, all error types; scale 0 is the perfect array).
Left column relative to the oracle's RMSE, right column relative to the calibration-limited bound, one
row per SNR, one file per source set: fig2_rmse_ratio_one.png and fig2_rmse_ratio_two12.8.png.

The script reads analysis.json only and writes only its PNG files; it refuses to overwrite one. Every
plotted value is also in analysis.md (the table view). matplotlib comes from the [notebooks] extra; the
radar_sim package itself does not need it.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

# The methods of plan section 5.4 in report order, and their labels (as in radar_sim.doa_diagnostic).
METHODS = ("bartlett", "music", "ml", "music_plain", "music_reg", "ml_plain", "ml_reg", "oracle")
LABELS = ("1 Bartlett", "2 MUSIC", "3 ML", "4a MUSIC plain", "4b MUSIC reg.", "5a ML plain", "5b ML reg.", "6 oracle")
# Categorical palette, light mode, in its fixed validated order: method i always gets slot i.
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
# Chart chrome: surface, primary and secondary ink, hairline grid, axis rule.
SURFACE = "#ffffff"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
# PNG resolution: at 150 dpi one point is about 2 pixels.
DPI = 150
# Line widths in points: data lines about 2 px, hairlines about 1 px, reference lines about 1.5 px.
LINE_PT = 1.0
HAIR_PT = 0.5
REF_PT = 0.75
# Dash pattern of reference lines, scaled by their width: about 6 px on, 4 px off.
REF_DASH = (4.0, 2.7)
# Study 1 grid and the outlier-rate limit of the threshold rule.
SNRS = tuple(range(-20, 21, 2))
THRESHOLD_RATE = 0.05
# Study 2: SNRs, scales of the error-scale axis, and the gate's RMSE limit.
STUDY2_SNRS = (0, 10, 20)
SCALES = (0.0, 0.5, 1.0, 2.0)
GATE_RMSE_RATIO = 1.5
# Readable names of the factors.
SOURCE_NAMES = {"one": "one source", "two06.4": "two sources 6.4 deg apart", "two12.8": "two sources 12.8 deg apart"}


def load_analysis(path) -> dict:
    """Read analysis.json (Python's json reads its NaN and Infinity values).

    Parameters
    ----------
    path : str or Path
        The file written by ``python -m radar_sim.doa_analysis``.
    """
    analysis = json.loads(Path(path).read_text(encoding="utf-8"))
    if analysis.get("tool") != "radar_sim.doa_analysis":
        raise ValueError(f"{path} is not an analysis.json of radar_sim.doa_analysis")
    return analysis


def _style(ax, log_y: bool = False) -> None:
    """Recessive chrome: hairline solid grid, light axis rules on the left and bottom only, secondary-ink ticks."""
    ax.set_facecolor(SURFACE)
    # Only the two axes that carry a scale.
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(HAIR_PT)
    if log_y:
        ax.set_yscale("log")
    # Horizontal hairlines only, behind the data.
    ax.grid(axis="y", which="major", color=GRID, linewidth=HAIR_PT, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=7, width=HAIR_PT, length=3)


def _reference(ax, y: float, text: str) -> None:
    """A dashed reference line in secondary ink across the plot, named with its number at the right end."""
    ax.axhline(y, color=INK_2, linewidth=REF_PT, linestyle=(0, REF_DASH), zorder=1)
    # The name sits just above the line, at the right edge, in axes coordinates horizontally.
    ax.annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 2), textcoords="offset points", ha="right", va="bottom", fontsize=6.5, color=INK_2)


def _legend(fig, plt) -> None:
    """One shared legend for the figure: a short line key in each method's color, text in primary ink."""
    from matplotlib.lines import Line2D

    # A short line key per method, slightly thicker than the data lines so the color reads.
    handles = [Line2D([0], [0], color=SERIES[i], linewidth=LINE_PT * 1.6) for i in range(len(METHODS))]
    legend = fig.legend(handles, LABELS, loc="lower center", ncol=len(METHODS), frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.2)
    for text in legend.get_texts():
        text.set_color(INK)


def study1_rates(analysis: dict) -> dict:
    """Outlier rates of Study 1 by (width, sources, snapshots, method): a list over the SNR grid (NaN where missing)."""
    found = {}
    for cell in analysis["cells"].values():
        f = cell["factors"]
        if f["study"] != 1:
            continue
        # The source set's label, as the cell IDs write it.
        label = "one" if f["sources"] == 1 else f"two{f['separation_deg']:04.1f}"
        for method in METHODS:
            found[(f["width_deg"], label, f["snapshots"], method, f["snr_db"])] = cell["methods"][method]["outlier_rate"]
    out = {}
    for (width, label, snapshots, method, _), _ in found.items():
        key = (width, label, snapshots, method)
        if key not in out:
            out[key] = [found.get((width, label, snapshots, method, float(s)), math.nan) for s in SNRS]
    return out


def figure1(analysis: dict, snapshots: int, path: Path, plt) -> bool:
    """Figure 1 for one snapshot count: outlier rate against SNR; False (nothing written) if Study 1 has no such cells."""
    rates = study1_rates(analysis)
    widths = sorted({key[0] for key in rates if key[2] == snapshots})
    labels = [label for label in SOURCE_NAMES if any(key[1] == label and key[2] == snapshots for key in rates)]
    if not widths or not labels:
        return False
    fig, axes = plt.subplots(len(widths), len(labels), figsize=(3.2 * len(labels), 2.6 * len(widths) + 0.6), squeeze=False, sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for r, width in enumerate(widths):
        for c, label in enumerate(labels):
            ax = axes[r][c]
            _style(ax)
            for i, method in enumerate(METHODS):
                y = rates.get((width, label, snapshots, method))
                if y is not None:
                    # One 2 px line per method, in its fixed color; NaN leaves a gap.
                    ax.plot(SNRS, y, color=SERIES[i], linewidth=LINE_PT, solid_joinstyle="round", solid_capstyle="round", zorder=2)
            _reference(ax, THRESHOLD_RATE, "5 % (threshold rule)")
            ax.set_ylim(0.0, 1.0)
            ax.set_xlim(SNRS[0], SNRS[-1])
            ax.set_title(f"Center within +/-{width:g} deg, {SOURCE_NAMES[label]}", fontsize=7.5, color=INK, loc="left")
            if r == len(widths) - 1:
                ax.set_xlabel("SNR per source and element (dB)", fontsize=7, color=INK_2)
            if c == 0:
                ax.set_ylabel("Outlier rate", fontsize=7, color=INK_2)
    fig.suptitle(f"Study 1: outlier rate against SNR, {snapshots} snapshots, perfect array (6 oracle equals 3 ML here); values in analysis.md", fontsize=8.5, color=INK, x=0.01, ha="left")
    _legend(fig, plt)
    # Room at the bottom for the legend and at the top for the title.
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return True


def study2_ratios(analysis: dict, label: str, key: str) -> dict:
    """Study 2 ratios (key 'oracle_ratio' or 'bound_ratio') for all error types by (snr, method): a list over SCALES."""
    cells = analysis["cells"]
    out = {}
    for snr in STUDY2_SNRS:
        for method in METHODS:
            values = []
            for scale in SCALES:
                # Scale 0 is the perfect array (errors 'none'); the others are all error types at that scale.
                errors = "none" if scale == 0 else "all"
                cell_id = f"s2_{errors}_x{scale:.1f}_{label}_snr{snr:+03d}"
                values.append(cells[cell_id]["methods"][method][key] if cell_id in cells else math.nan)
            out[(snr, method)] = values
    return out


def _finite_positive(values) -> list:
    """The values usable on a log axis (finite and positive)."""
    return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v) and v > 0]


def figure2(analysis: dict, label: str, path: Path, plt) -> bool:
    """Figure 2 for one source set: RMSE ratios against the error scale; False (nothing written) without Study 2 cells."""
    if not any(c["factors"]["study"] == 2 for c in analysis["cells"].values()):
        return False
    panels = (("oracle_ratio", "RMSE / oracle's RMSE", "1 = oracle"), ("bound_ratio", "RMSE / calibration-limited bound", "1 = bound"))
    fig, axes = plt.subplots(len(STUDY2_SNRS), 2, figsize=(7.0, 2.4 * len(STUDY2_SNRS) + 0.6), squeeze=False, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for c, (key, ylabel, ref_text) in enumerate(panels):
        ratios = study2_ratios(analysis, label, key)
        for r, snr in enumerate(STUDY2_SNRS):
            ax = axes[r][c]
            _style(ax, log_y=True)
            plotted = []
            for i, method in enumerate(METHODS):
                # The oracle over itself is 1 by definition: left out of the left column.
                if key == "oracle_ratio" and method == "oracle":
                    continue
                y = ratios[(snr, method)]
                plotted += _finite_positive(y)
                # Lines with markers at the four scales; the white edge is the 2 px surface ring.
                ax.plot(SCALES, [v if v and v > 0 else math.nan for v in y], color=SERIES[i], linewidth=LINE_PT, marker="o", markersize=4.5, markeredgecolor=SURFACE, markeredgewidth=0.9, zorder=2)
            _reference(ax, 1.0, ref_text)
            if key == "bound_ratio":
                _reference(ax, GATE_RMSE_RATIO, "gate limit 1.5 (5b at scale 1)")
            if plotted:
                # Room around the data and the reference lines on the log axis.
                low = min(plotted + [1.0]) / 1.3
                high = max(plotted + [GATE_RMSE_RATIO]) * 1.3
                ax.set_ylim(low, high)
            ax.set_xticks(SCALES)
            ax.set_title(f"SNR {snr:+d} dB", fontsize=7.5, color=INK, loc="left")
            if r == len(STUDY2_SNRS) - 1:
                ax.set_xlabel("Array-error scale (0 = perfect array)", fontsize=7, color=INK_2)
            ax.set_ylabel(ylabel, fontsize=7, color=INK_2)
    fig.suptitle(f"Study 2: RMSE against the array-error scale, all error types, {SOURCE_NAMES[label]}, 100 snapshots; values in analysis.md", fontsize=8.5, color=INK, x=0.01, ha="left")
    _legend(fig, plt)
    fig.tight_layout(rect=(0, 0.06, 1, 0.95))
    fig.savefig(path, dpi=DPI, facecolor=SURFACE)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    """Command-line entry point: 0 when the figures were written, 2 when an existing file would be overwritten."""
    parser = argparse.ArgumentParser(description="Draw the D2 figures (plan section 5.7) from analysis.json.")
    parser.add_argument("analysis", type=Path, help="analysis.json of python -m radar_sim.doa_analysis")
    parser.add_argument("--output", type=Path, required=True, help="folder for the PNG files (created if missing)")
    args = parser.parse_args(argv)
    # The four files this script may write.
    names = ["fig1_outlier_rate_k020.png", "fig1_outlier_rate_k200.png", "fig2_rmse_ratio_one.png", "fig2_rmse_ratio_two12.8.png"]
    for name in names:
        if (args.output / name).exists():
            print(f"error: {args.output / name} exists; figures are never overwritten", file=sys.stderr)
            return 2
    analysis = load_analysis(args.analysis)
    # A file-only backend: no window, the same output on every system.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Arial", "sans-serif"]
    args.output.mkdir(parents=True, exist_ok=True)
    written = []
    for snapshots, name in ((20, names[0]), (200, names[1])):
        if figure1(analysis, snapshots, args.output / name, plt):
            written.append(name)
    for label, name in (("one", names[2]), ("two12.8", names[3])):
        if figure2(analysis, label, args.output / name, plt):
            written.append(name)
    print(f"Wrote {len(written)} figures to {args.output}: {', '.join(written) if written else 'none (no matching cells)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
