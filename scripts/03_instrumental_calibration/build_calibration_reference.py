"""Temperature-binned calibration reference of each site.

Input: ``calibration/<site>/merged/*.nc``
Output: ``calibration/result/<site>/calibration_{mean,std,count}.nc``, used by
``scripts/05_corrected_products``.
"""

from cl61.calibration.temperature import temperature_calibration
from cl61.config import calibration_result_dir, merged_calibration_dir

for site in ["vehmasmaki", "hyytiala", "kenttarova"]:
    out = calibration_result_dir(site)
    out.mkdir(parents=True, exist_ok=True)
    temperature_calibration(merged_calibration_dir(site), out)
