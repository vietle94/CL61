"""Project-wide paths and site metadata.

All data live outside the repository. The root folder defaults to the
external drive used during the study and can be overridden with the
``CL61_DATA_ROOT`` environment variable::

    export CL61_DATA_ROOT=/path/to/CL61

Expected layout below the root::

    <root>/
    ├── <site>/{Diag,Noise,Integration,Cloud,sw}/*.csv   per-file processed data
    ├── calibration/
    │   ├── calibration.txt                             calibration periods
    │   ├── <site>/*.nc, <site>/merged/*.nc             raw / merged files
    │   └── result/<site>/calibration_{mean,std,count}.nc
    ├── cloud_calibration/cloud_calibration_<site>.csv
    ├── studycase/<site>/<YYYYMMDD>/*.nc (+ weather/*.nc)
    └── img/                                            output figures
"""

import glob
import os
from pathlib import Path

DATA_ROOT = Path(os.environ.get("CL61_DATA_ROOT", "/media/viet/CL61"))
IMG_DIR = DATA_ROOT / "img"
CALIBRATION_DIR = DATA_ROOT / "calibration"
STUDYCASE_DIR = DATA_ROOT / "studycase"
CLOUD_CALIBRATION_DIR = DATA_ROOT / "cloud_calibration"

# Repository-local, version-controlled data
REPO_DATA_DIR = Path(__file__).resolve().parents[2] / "data"

SITES = ("vehmasmaki", "hyytiala", "kenttarova", "lindenberg")

# Local time zone of each site (used to select night-time hours)
SITE_TIMEZONES = {
    "vehmasmaki": "Europe/Helsinki",
    "hyytiala": "Europe/Helsinki",
    "kenttarova": "Europe/Helsinki",
    "lindenberg": "Europe/Berlin",
}

# Firmware periods shaded in the time-series figures: (start, end, version)
FIRMWARE_PERIODS = {
    "vehmasmaki": [
        ("2022-06-15", "2023-04-27", "1.1.10"),
        ("2023-04-28", "2025-01-01", "1.2.7"),
    ],
    "hyytiala": [
        ("2022-11-21", "2023-11-22", "1.1.10"),
        ("2023-11-23", "2025-01-01", "1.2.7"),
    ],
    "kenttarova": [
        ("2023-06-21", "2025-01-01", "1.2.7"),
    ],
    "lindenberg": [
        ("2023-07-01", "2025-01-01", "1.1.10"),
    ],
}
FIRMWARE_COLORS = {"1.1.10": "tab:brown", "1.2.7": "tab:purple"}

# Raw file (YYYYMMDD study-case folder) whose ``overlap_function`` is used
OVERLAP_REFERENCE_DATES = {
    "vehmasmaki": "20241027",
    "hyytiala": "20240808",
    "kenttarova": "20240915",
    "lindenberg": "20241011",
}

# CL61 wavelength [nm]
WAVELENGTH_NM = 910.55


def site_dir(site: str, kind: str) -> Path:
    """Folder of processed per-file data, e.g. ``site_dir("hyytiala", "Diag")``."""
    return DATA_ROOT / site / kind


def studycase_dir(site: str, date: str) -> Path:
    """Folder of raw files for one study-case day (``date`` as YYYYMMDD)."""
    return STUDYCASE_DIR / site / date


def merged_calibration_dir(site: str) -> Path:
    """Folder of merged instrumental-calibration files of a site."""
    return CALIBRATION_DIR / site / "merged"


def calibration_result_dir(site: str) -> Path:
    """Folder of the temperature-binned calibration reference of a site."""
    return CALIBRATION_DIR / "result" / site


def glob_files(folder: Path | str, pattern: str = "*") -> list[str]:
    """List files matching ``pattern`` in ``folder``.

    The list is intentionally *not* sorted: it keeps the file-system order of
    :func:`glob.glob`, which some scripts rely on (``files[0]``, colour per
    file) to reproduce the published figures.
    """
    return glob.glob(os.path.join(str(folder), pattern))
