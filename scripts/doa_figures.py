"""Draw the two figures of plan section 5.7 and the README's lead figure from a D2 analysis.json, as PNG files.

    python scripts/doa_figures.py C:/scratch/d2-analysis/analysis.json --output C:/scratch/d2-figures

Figure 1: outlier rate against SNR (Study 1). One row of panels per center-angle distribution, one column
per source set, one file per snapshot count: fig1_outlier_rate_k020.png and fig1_outlier_rate_k200.png.

Figure 2: RMSE against the array-error scale (Study 2, all error types; scale 0 is the perfect array).
Left column relative to the oracle's RMSE, right column relative to the calibration-limited bound, one
row per SNR, one file per source set: fig2_rmse_ratio_one.png and fig2_rmse_ratio_two12.8.png.

Lead figure of the README: one panel, two sources 12.8 degrees apart at SNR 20 dB, the RMSE in degrees
against the error scale for MUSIC and maximum likelihood without calibration, calibrated maximum
likelihood (5b) and the calibration-limited bound, each line named where it ends; large text, so that it
reads on a phone: d2_readme_two12.8_snr+20.png.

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
# The README's lead figure: its file, source set and SNR (dB).
README_NAME = "d2_readme_two12.8_snr+20.png"
README_SOURCES = "two12.8"
README_SNR = 20
# Its three methods: the name a visitor reads, the color and the marker diameter (points). This figure shows
# three methods only, so it uses the first three validated palette slots (the bound is a gray reference
# line, not a series). Without calibration MUSIC and maximum likelihood nearly coincide, so MUSIC's larger
# markers, drawn first, show as a ring around the other's.
README_LINES = (("music", "MUSIC,\nno calibration", SERIES[1], 11.0), ("ml", "Maximum likelihood, no calibration", SERIES[2], 7.0), ("ml_reg", "Calibrated maximum likelihood", SERIES[0], 8.0))
README_BOUND_NAME = "Best accuracy the\ncalibration data allows"
# Where each name sits relative to the right end of its line: points above (+) or below (-).
README_OFFSETS = {"music": -10.0, "ml": 7.0, "ml_reg": 7.0, "bound": -7.0}
# Size (inches) and resolution, text size (points), line width and reference width (points).
README_SIZE = (5.6, 4.4)
README_DPI = 200
README_FONT = 14.0
README_LINE_PT = 2.5
README_REF_PT = 2.0
# Plain tick values of the log axis (deg), and its range.
README_YTICKS = (0.05, 0.1, 0.2, 0.5, 1.0, 2.0)
README_YLIM = (0.025, 3.5)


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


def readme_series(analysis: dict) -> dict:
    """The lead figure's four lines over SCALES: the RMSE (deg) of music, ml and ml_reg, and the bound (deg).

    The bound is the root-mean-square calibration-limited bound of the cell's trials. analysis.json holds
    it as ml_reg's RMSE over ml_reg's bound ratio, which is the bound over all trials only when ml_reg kept
    every trial, so a cell where it did not is refused. A missing cell gives NaN in every line.

    Parameters
    ----------
    analysis : dict
        The content of analysis.json.
    """
    cells = analysis["cells"]
    out = {"music": [], "ml": [], "ml_reg": [], "bound": []}
    for scale in SCALES:
        # Scale 0 is the perfect array (errors 'none'); the others have every error type at that scale.
        errors = "none" if scale == 0 else "all"
        cell_id = f"s2_{errors}_x{scale:.1f}_{README_SOURCES}_snr{README_SNR:+03d}"
        if cell_id not in cells:
            for values in out.values():
                values.append(math.nan)
            continue
        methods = cells[cell_id]["methods"]
        # RMSE over each method's own non-outlier trials, in degrees.
        for method in ("music", "ml", "ml_reg"):
            out[method].append(methods[method]["rmse_deg"])
        reg = methods["ml_reg"]
        if reg["kept"] != reg["trials"]:
            raise ValueError(f"{cell_id}: ml_reg has outliers there, so its ratio does not give the bound over all trials")
        # sqrt(sum e^2 / n) over sqrt(sum e^2 / sum B) is sqrt(sum B / n): the RMS bound in degrees.
        out["bound"].append(reg["rmse_deg"] / reg["bound_ratio"])
    return out


def readme_figure(analysis: dict, path: Path, plt) -> bool:
    """The README's lead figure, one panel readable on a phone; False (nothing written) without its cells.

    Parameters
    ----------
    analysis : dict
        The content of analysis.json.
    path : Path
        The PNG file to write.
    plt : module
        matplotlib.pyplot, already set to a file backend.
    """
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    series = readme_series(analysis)
    if not _finite_positive(series["bound"]):
        return False
    fig, ax = plt.subplots(figsize=README_SIZE)
    fig.patch.set_facecolor(SURFACE)
    _style(ax, log_y=True)
    # Large tick labels for a small screen.
    ax.tick_params(labelsize=README_FONT, length=4)
    # The bound: a dashed gray reference line under the data, thicker than in the other figures.
    ax.plot(SCALES, series["bound"], color=INK_2, linewidth=README_REF_PT, linestyle=(0, REF_DASH), zorder=1)
    for method, _, color, marker_pt in README_LINES:
        # One thick line per method, with a marker at each of the four scales (white edge: the surface ring).
        ax.plot(SCALES, series[method], color=color, linewidth=README_LINE_PT, marker="o", markersize=marker_pt, markeredgecolor=SURFACE, markeredgewidth=1.5, solid_joinstyle="round", solid_capstyle="round", zorder=2)
    # Each line's name at its right end, in primary ink: above the line for positive offsets, below otherwise.
    names = [(method, text) for method, text, _, _ in README_LINES] + [("bound", README_BOUND_NAME)]
    for key, text in names:
        offset = README_OFFSETS[key]
        ax.annotate(text, xy=(SCALES[-1], series[key][-1]), xytext=(0.0, offset), textcoords="offset points", ha="right", va="bottom" if offset > 0 else "top", fontsize=README_FONT, color=INK, linespacing=1.05)
    # Plain numbers on both axes: the four scales, and fixed round values on the log axis (no minor ticks).
    ax.set_xticks(SCALES)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_major_locator(FixedLocator(README_YTICKS))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.set_ylim(*README_YLIM)
    ax.set_xlim(SCALES[0] - 0.08, SCALES[-1] + 0.08)
    ax.set_xlabel("Array errors (0 = none, 1 = expected size)", fontsize=README_FONT, color=INK_2)
    ax.set_ylabel("RMS direction error (degrees)", fontsize=README_FONT, color=INK_2)
    ax.set_title("Two sources 12.8\N{DEGREE SIGN} apart, SNR 20 dB", fontsize=README_FONT + 1.0, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=README_DPI, facecolor=SURFACE)
    plt.close(fig)
    return True


def main(argv=None) -> int:
    """Command-line entry point: 0 when the figures were written, 2 when an existing file would be overwritten."""
    parser = argparse.ArgumentParser(description="Draw the D2 figures (plan section 5.7) from analysis.json.")
    parser.add_argument("analysis", type=Path, help="analysis.json of python -m radar_sim.doa_analysis")
    parser.add_argument("--output", type=Path, required=True, help="folder for the PNG files (created if missing)")
    args = parser.parse_args(argv)
    # The five files this script may write.
    names = ["fig1_outlier_rate_k020.png", "fig1_outlier_rate_k200.png", "fig2_rmse_ratio_one.png", "fig2_rmse_ratio_two12.8.png", README_NAME]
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
    # The README's lead figure.
    if readme_figure(analysis, args.output / names[4], plt):
        written.append(names[4])
    print(f"Wrote {len(written)} figures to {args.output}: {', '.join(written) if written else 'none (no matching cells)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
