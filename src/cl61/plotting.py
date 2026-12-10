"""Small helpers shared by the figure scripts."""

import string

import numpy as np

from cl61.config import FIRMWARE_COLORS, IMG_DIR


def add_panel_labels(axes, x=0.0, y=1.05, size=12, labels=None):
    """Write "(a)", "(b)", ... in the upper-left corner of each axis."""
    labels = labels or string.ascii_lowercase
    for ax, label in zip(np.ravel(axes), labels):
        ax.text(x, y, f"({label})", transform=ax.transAxes, size=size)


def shade_firmware_periods(ax, periods, alpha=0.2):
    """Shade firmware periods ``[(start, end, version), ...]`` on a time axis."""
    for start, end, version in periods:
        ax.axvspan(
            start, end, color=FIRMWARE_COLORS[version], alpha=alpha, label=version
        )


def save_figure(fig, name, dpi=600, bbox_inches="tight"):
    """Save ``fig`` as ``name`` in the image folder of the data root."""
    fig.savefig(IMG_DIR / name, dpi=dpi, bbox_inches=bbox_inches)
