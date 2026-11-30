"""Offline Astropy reference for the independent browser floating-mean LS solver."""
import json
from pathlib import Path
import numpy as np
from astropy.timeseries import LombScargle

time = np.array([i * 0.07 + 0.01 * np.sin(i * 1.7) for i in range(350) if not 110 < i < 160])
flux = 10 + 0.03 * np.sin(2 * np.pi * time / 2.7) + 0.005 * np.cos(time * 13)
errors = 0.005 + 0.003 * (1 + np.sin(time))
minimum, maximum, factor = 0.7, 7.0, 1.0
step = factor / (5 * (time[-1] - time[0]))
count = 1 + int(np.floor((1 / minimum - 1 / maximum) / step))
period = 1 / (1 / minimum - step * np.arange(count))
power = LombScargle(time, flux, errors, fit_mean=True, center_data=True).power(1 / period, method="slow", normalization="standard")
Path(__file__).with_name("period-search-reference.json").write_text(json.dumps({"time": time.tolist(), "flux": flux.tolist(), "fluxError": errors.tolist(), "minimumPeriod": minimum, "maximumPeriod": maximum, "frequencyFactor": factor, "period": period.tolist(), "power": power.tolist()}, indent=2) + "\n")
