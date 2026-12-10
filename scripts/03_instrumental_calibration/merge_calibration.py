"""Merge the raw files of each calibration period (all sites).

Input: ``calibration/calibration.txt`` and the raw files downloaded by
``scripts/00_fetch/fetch_calibration_raw.py``.
Output: ``calibration/<site>/merged/<YYYYMMDD>.nc``
"""

from cl61.calibration.merge import merge_calibration, read_calibration_periods

calibration = read_calibration_periods()
for site in calibration["site"].unique():
    merge_calibration(site, calibration)
