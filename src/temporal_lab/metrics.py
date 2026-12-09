import numpy as np


def forecast_metrics(y, q, mase_scale):
    y, q = np.asarray(y, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if q.shape != (*y.shape, 3) or not np.isfinite(q).all():
        raise ValueError("Invalid quantile predictions")
    if np.any(q[..., 0] > q[..., 1]) or np.any(q[..., 1] > q[..., 2]):
        raise ValueError("Crossing quantiles")
    if not np.isfinite(mase_scale) or mase_scale <= 0:
        raise ValueError("Invalid MASE scale")
    err = y - q[..., 1]
    r = y[..., None] - q
    tau = np.array([.1, .5, .9])
    pinball = np.maximum(tau*r, (tau-1)*r)
    return {"mae": float(np.abs(err).mean()), "rmse": float(np.sqrt((err**2).mean())),
            "mase": float(np.abs(err).mean()/mase_scale), "pinball": float(pinball.mean()),
            "coverage_80": float(((q[..., 0] <= y) & (y <= q[..., 2])).mean()),
            "interval_width": float((q[..., 2]-q[..., 0]).mean())}


def mase_denominator(values, season):
    if len(values) <= season or season < 1:
        raise ValueError("Insufficient training data for MASE")
    d = np.mean(np.abs(np.asarray(values[season:])-np.asarray(values[:-season])))
    if not np.isfinite(d) or d <= 0:
        raise ValueError("MASE undefined for constant seasonal differences")
    return float(d)


def circular_block_interval(day_differences, seed=55, replicates=2000, block=3):
    """Descriptive moving-block bootstrap over paired, nonoverlapping origins."""
    d = np.asarray(day_differences, dtype=float)
    n = len(d)
    if d.ndim != 1 or not np.isfinite(d).all() or not 1 <= block <= n or replicates < 1:
        raise ValueError("Invalid bootstrap inputs")
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(replicates, int(np.ceil(n/block))))
    indices = ((starts[..., None] + np.arange(block)) % n).reshape(replicates, -1)[:, :n]
    lo, hi = np.quantile(d[indices].mean(axis=1), [.025, .975])
    return {"difference_mae": float(d.mean()), "lo": float(lo), "hi": float(hi),
            "block_origins": block, "origins": n, "replicates": replicates}
