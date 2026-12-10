"""Download CL61 raw files and model files from the Cloudnet API."""

import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from itertools import repeat

import pandas as pd
import requests

API_URL = "https://cloudnet.fmi.fi/api"
INSTRUMENT = "cl61d"
MIN_FILE_SIZE = 100000  # [bytes] smaller "live" files are skipped
MAX_RETRIES = 50


def query_raw_files(site: str, date_from: str, date_to: str) -> list[dict]:
    """Metadata of the raw CL61 files of a site between two dates (YYYY-MM-DD)."""
    params = {
        "dateFrom": date_from,
        "dateTo": date_to,
        "site": site,
        "instrument": INSTRUMENT,
    }
    return requests.get(f"{API_URL}/raw-files", params).json()


def download_with_retry(row: dict, handle):
    """Download the "live" raw file of ``row`` and apply ``handle(response)``.

    Small files are skipped. Decoding errors (ValueError) are retried up to
    ``MAX_RETRIES`` times; unreadable files (OSError, KeyError) are skipped.
    Returns the result of ``handle`` or None.
    """
    if "live" not in row["filename"] or int(row["size"]) < MIN_FILE_SIZE:
        return None
    n_retry = 0
    while True:
        try:
            print(row["filename"])
            return handle(requests.get(row["downloadUrl"]))
        except ValueError as error:
            n_retry += 1
            print(n_retry)
            if n_retry > MAX_RETRIES:
                print("skip")
                return None
            print(error)
            time.sleep(1)
        except (OSError, KeyError):
            print("Bad file")
            return None


def process_files(metadata: list[dict], func) -> pd.DataFrame:
    """Apply ``func(response)`` to every file in parallel and concatenate."""
    with ProcessPoolExecutor() as exe:
        result = exe.map(download_with_retry, metadata, repeat(func))
    return pd.concat(result, ignore_index=True)


def _save_response(res, row, save_path):
    with open(save_path + "/" + row["filename"], "wb") as f:
        f.write(res.content)


def _save_raw(row, save_path):
    download_with_retry(row, partial(_save_response, row=row, save_path=save_path))


def _save_file(row, save_path):
    _save_response(requests.get(row["downloadUrl"]), row, save_path)


def fetch_raw(site, start_date, end_date, save_path):
    """Download the raw "live" files of a site to ``save_path``."""
    params = {
        "dateFrom": start_date,
        "dateTo": end_date,
        "site": site,
        "instrument": INSTRUMENT,
    }
    print(params)
    metadata = query_raw_files(site, start_date, end_date)
    with ThreadPoolExecutor() as exe:
        exe.map(_save_raw, metadata, repeat(save_path))


def fetch_model(site, start_date, end_date, save_path):
    """Download the model (ECMWF) files of a site to ``save_path``."""
    params = {"dateFrom": start_date, "dateTo": end_date, "site": site}
    print(params)
    metadata = requests.get(f"{API_URL}/model-files", params).json()
    with ThreadPoolExecutor() as exe:
        exe.map(_save_file, metadata, repeat(save_path))


def fetch_daily(site, start_date, end_date, save_path):
    """Download the daily processed CL61 files of a site to ``save_path``."""
    params = {
        "dateFrom": start_date,
        "dateTo": end_date,
        "site": site,
        "instrument": INSTRUMENT,
    }
    print(params)
    metadata = requests.get(f"{API_URL}/files", params).json()
    with ThreadPoolExecutor() as exe:
        exe.map(_save_file, metadata, repeat(save_path))
