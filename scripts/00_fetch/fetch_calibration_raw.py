"""Download the raw files of every instrumental-calibration period.

Periods are read from ``<data root>/calibration/calibration.txt``; files are
saved to ``<data root>/calibration/<site>/``.
"""

import pandas as pd

from cl61.config import CALIBRATION_DIR
from cl61.fetch.cloudnet import fetch_raw

df = pd.read_csv(CALIBRATION_DIR / "calibration.txt")

for _, row in df.iterrows():
    save_path = f"{CALIBRATION_DIR}/{row['site']}/"
    date_from = pd.to_datetime(str(row["date1"])).strftime("%Y-%m-%d")
    date_to = pd.to_datetime(str(row["date2"])).strftime("%Y-%m-%d")
    print(str(row["date1"]))
    fetch_raw(row["site"], date_from, date_to, save_path)
