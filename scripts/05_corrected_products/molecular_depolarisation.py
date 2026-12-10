"""Profile of the molecular depolarisation ratio from ECMWF humidity.

Kenttärova, 2024-03-26 08-12 UTC.

Output: ``img/molecular_depo_20240326.png`` (previously ``./20240326.png`` in
the working directory)
"""

# %%
import matplotlib.pyplot as plt
import xarray as xr

from cl61 import retrieval
from cl61.config import glob_files, studycase_dir
from cl61.plotting import save_figure

date = "20240326"
time_slice = slice("2024-03-26T08:00", "2024-03-26T12:00")

model = xr.open_dataset(
    glob_files(studycase_dir("kenttarova", date) / "weather", "*ecmwf.nc")[0]
)
model = model.sel(time=time_slice).mean(dim="time")
model = model.swap_dims({"level": "height"})
model = model[["temperature", "pressure", "q"]]
model = model.drop_vars("level")

depo_mol = retrieval.molecular_depo(model["q"])

# %%
fig, ax = plt.subplots()
ax.plot(depo_mol, depo_mol.height)
ax.set_ylim(0, 15000)
ax.set_title(
    f"{time_slice.start.replace('T', ' ')} → {time_slice.stop.replace('T', ' ')}"
)
save_figure(fig, f"molecular_depo_{date}.png")
