"""Метрики ошибки локализации (в пикселях; при известном разрешении — в метрах)."""
import numpy as np


def error_stats(err, thresholds=(32, 64, 128), gsd=None) -> dict:
    err = np.asarray(err, dtype=np.float64)
    out = {"n": int(err.size), "mean_px": float(err.mean()), "median_px": float(np.median(err)),
           "rmse_px": float(np.sqrt((err ** 2).mean()))}
    for t in thresholds:
        out[f"frac_lt_{t}px"] = float((err < t).mean())
    if gsd:
        out.update(mean_m=out["mean_px"] * gsd, median_m=out["median_px"] * gsd, rmse_m=out["rmse_px"] * gsd)
    return out
