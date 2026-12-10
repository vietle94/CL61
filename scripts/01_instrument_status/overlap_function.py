"""Overlap function stored in the raw files of each site.

The Lindenberg reference files (2024-10-11) contain no ``overlap_function``
variable, so Lindenberg is not in the figure.

Output: ``img/overlap_function.png``
"""

# %%
import matplotlib.pyplot as plt

from cl61.io import open_overlap
from cl61.plotting import save_figure

SITES = ["vehmasmaki", "hyytiala", "kenttarova"]

# %%
fig, ax = plt.subplots(figsize=(4, 3), constrained_layout=True)
for site in SITES:
    overlap = open_overlap(site)
    ax.plot(overlap, overlap.range, label=site.capitalize())
ax.set_ylim(0, 600)
ax.legend()
ax.grid()
ax.set_xlabel("Overlap function")
ax.set_ylabel("Range [m]")
save_figure(fig, "overlap_function.png")
