"""Shared matplotlib style for the Phase 1 report figures (static PNG, light mode, print/PDF).

Categorical colours follow a fixed order (never cycled) from the validated reference palette of
the ``dataviz`` guidelines; sequential maps use a single blue ramp; text stays in neutral inks.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from coilgen.data.config import REPO_ROOT  # noqa: E402

FIG_DIR = REPO_ROOT / "docs" / "reports" / "figures" / "fase1"

CATEGORICAL = (
    "#257de0",  # blue
    "#f47230",  # orange
    "#00b894",  # aqua
    "#f2a600",  # yellow
    "#ee7fac",  # magenta
    "#008a17",  # green
    "#6a4ce2",  # violet
    "#ec4647",  # red
)
STRATUM_COLORS = {"tight": "#1757ac", "medium": "#519ced", "loose": "#b6d5f8"}
"""Sequential blue steps: darker = harder (tight)."""
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def setup() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT_2,
            "axes.titlecolor": TEXT,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "lines.linewidth": 2,
            "axes.prop_cycle": matplotlib.cycler(color=list(CATEGORICAL)),
        }
    )


def save(fig, name: str) -> Path:
    """Save ``fig`` as ``docs/reports/figures/fase1/<name>.png`` and close it."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / f"{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path
