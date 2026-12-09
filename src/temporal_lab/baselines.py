"""Reference point models; empirical validation residuals form their intervals."""
import numpy as np
from sklearn.linear_model import Ridge


def seasonal(x, horizon, season):
    if not horizon <= season <= x.shape[1]:
        raise ValueError("Season must be within the observed context")
    return x[:, x.shape[1]-season:x.shape[1]-season+horizon].copy()


def point_baseline(name, train, cfg):
    if name == "persistence":
        return lambda x: np.repeat(x[:, -1:], cfg.horizon, axis=1)
    if name == "daily_naive":
        return lambda x: seasonal(x, cfg.horizon, cfg.horizon)
    if name == "seasonal_naive":
        return lambda x: seasonal(x, cfg.horizon, cfg.season)
    if name == "ridge":
        x, y = train.x, train.y
        mu, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True).clip(min=1e-6)
        model = Ridge(alpha=10.)
        model.fit((x-mu)/sd, (y-seasonal(x, cfg.horizon, cfg.season))/sd)

        def predict(x):
            mu, sd = x.mean(1, keepdims=True), x.std(1, keepdims=True).clip(min=1e-6)
            return seasonal(x, cfg.horizon, cfg.season) + sd*model.predict((x-mu)/sd)
        return predict
    raise ValueError(f"Unknown baseline {name}")


def calibrated_baseline(name, train, val, test, cfg):
    fn = point_baseline(name, train, cfg)
    # Pooled empirical residuals from validation only; no coverage guarantee.
    resid = val.y - fn(val.x)
    lower, upper = np.quantile(resid, [0.1, 0.9])
    lower, upper = min(0., lower), max(0., upper)
    point = fn(test.x)
    return np.stack([point+lower, point, point+upper], axis=-1)
