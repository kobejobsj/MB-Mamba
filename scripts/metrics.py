import math
import numpy as np


def metrics(rows):
    if not rows:
        raise ValueError("No predictions")
    target = np.array([row["y"] for row in rows], dtype=float)
    prediction = np.array([row["soh"] for row in rows], dtype=float)
    error = (prediction - target) * 100
    if not np.isfinite(error).all() or np.any(target <= 0):
        raise ValueError("Invalid predictions or targets")
    return {
        "n": len(rows),
        "mae_pp": float(np.abs(error).mean()),
        "rmse_pp": math.sqrt(float(np.square(error).mean())),
        "mape_pct": float(np.mean(np.abs(error) / target)),
    }


def cell_metrics(rows):
    return {
        cell: metrics([row for row in rows if row["cell"] == cell])
        for cell in sorted({row["cell"] for row in rows})
    }
