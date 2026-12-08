"""Publication-ready matplotlib/seaborn styling (Okabe-Ito colorblind-safe) and vector/raster export."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

# Okabe-Ito colorblind-safe palette with semantic keys
OKABE_ITO: dict[str, str] = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "vermilion": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#1A1A1A",
    "slate": "#4D5B6A",
    "grey": "#7F8C8D",
    "light_grey": "#E5E8EC",
    "pale_blue": "#EBF4FA",
    "pale_orange": "#FDF3E1",
    "pale_green": "#E6F5F0",
    "pale_red": "#FCEAE3",
    "pale_purple": "#F9ECF3",
}

OKABE_ITO_CYCLE: tuple[str, ...] = (
    OKABE_ITO["blue"],
    OKABE_ITO["vermilion"],
    OKABE_ITO["green"],
    OKABE_ITO["orange"],
    OKABE_ITO["purple"],
    OKABE_ITO["sky"],
    OKABE_ITO["slate"],
)

DEFAULT_EXPORT_FORMATS: tuple[str, ...] = ("png", "pdf", "svg")


def apply_publication_style(font_scale: float = 1.0) -> None:
    """Configure global Matplotlib rcParams for crisp *Briefings in Bioinformatics* journal figures."""
    s = float(font_scale)
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.edgecolor": "white",
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica", "Liberation Sans"],
            "font.size": 8.5 * s,
            "axes.titlesize": 9.5 * s,
            "axes.titleweight": "bold",
            "axes.titlepad": 7.0,
            "axes.labelsize": 8.5 * s,
            "axes.labelweight": "normal",
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#E2E6EA",
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "xtick.labelsize": 7.5 * s,
            "ytick.labelsize": 7.5 * s,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3.5,
            "ytick.major.size": 3.5,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "legend.fontsize": 7.5 * s,
            "legend.title_fontsize": 8.0 * s,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#D5D9DF",
            "legend.framealpha": 0.92,
            "lines.linewidth": 1.6,
            "lines.markersize": 5.5,
            "patch.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.prop_cycle": plt.cycler(color=list(OKABE_ITO_CYCLE)),
        }
    )


def style_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    """Apply clean publication spines and single-axis subtle gridlines."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#333333")
    ax.spines["bottom"].set_color("#333333")
    if grid_axis in ("x", "y", "both"):
        ax.grid(True, axis=grid_axis, color="#E5E8EC", linewidth=0.6, linestyle="-")
        if grid_axis == "y":
            ax.grid(False, axis="x")
        elif grid_axis == "x":
            ax.grid(False, axis="y")
    else:
        ax.grid(False)


def add_panel_label(
    ax: plt.Axes,
    letter: str,
    *,
    x: float = -0.11,
    y: float = 1.07,
    fontsize: float = 11.5,
) -> None:
    """Place a bold uppercase panel label cleanly in the upper-left corner outside the plot frame."""
    ax.text(
        x,
        y,
        str(letter).strip(),
        transform=ax.transAxes,
        fontsize=fontsize,
        fontweight="bold",
        color=OKABE_ITO["black"],
        va="bottom",
        ha="left",
    )


def save_figure(
    fig: plt.Figure,
    out_dir: str | Path,
    stem: str,
    *,
    formats: Sequence[str] = DEFAULT_EXPORT_FORMATS,
    dpi: int = 300,
    media_png_dir: str | Path | None = None,
    close: bool = True,
) -> dict[str, Path]:
    """Save figure to 300 DPI PNG + vector PDF/SVG without label clipping."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for fmt in formats:
        ext = str(fmt).strip().lower().lstrip(".")
        target = out_path / f"{stem}.{ext}"
        save_kw = {"bbox_inches": "tight", "pad_inches": 0.14, "facecolor": "white"}
        if ext == "png":
            save_kw["dpi"] = int(dpi)
        fig.savefig(target, format=ext, **save_kw)
        written[ext] = target

    if media_png_dir is not None:
        m_dir = Path(media_png_dir)
        m_dir.mkdir(parents=True, exist_ok=True)
        m_target = m_dir / f"{stem}.png"
        fig.savefig(
            m_target,
            format="png",
            dpi=int(dpi),
            bbox_inches="tight",
            pad_inches=0.14,
            facecolor="white",
        )
        written["media_png"] = m_target

    if close:
        plt.close(fig)
    return written
