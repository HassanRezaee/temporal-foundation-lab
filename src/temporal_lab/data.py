"""Time-indexed source data, chronological windows and nested label budgets.

No network calls are made by the reference loader. Public archival data are
loaded from the datasets bundled in pmdarima and statsmodels.
"""
from dataclasses import dataclass
import hashlib
from typing import Sequence
import numpy as np
import pandas as pd

from .config import Config

CUTOFF = pd.Timestamp("2000-06-05")


@dataclass(frozen=True)
class Series:
    name: str
    dates: pd.DatetimeIndex
    values: np.ndarray
    unit: str
    source: str

    def __post_init__(self):
        if len(self.dates) != len(self.values) or self.values.ndim != 1:
            raise ValueError(f"{self.name}: inconsistent series dimensions")
        if not self.dates.is_monotonic_increasing or not self.dates.is_unique:
            raise ValueError(f"{self.name}: dates must increase strictly")
        if not len(self.values) or not np.isfinite(self.values).all():
            raise ValueError(f"{self.name}: missing or non-finite values")

    def fingerprint(self):
        digest = hashlib.sha256()
        digest.update(self.dates.to_numpy(dtype="datetime64[ns]").astype("<i8").tobytes())
        digest.update(self.values.astype("<f8").tobytes())
        return digest.hexdigest()


def load_reference_data():
    from pmdarima.datasets import load_msft, load_sunspots, load_taylor
    from statsmodels.datasets.co2 import load_pandas

    msft = load_msft().copy()
    msft["Date"] = pd.to_datetime(msft["Date"])
    msft = msft.sort_values("Date").loc[lambda x: x.Date < CUTOFF]
    stock_dates = pd.DatetimeIndex(msft.Date)
    kaggle = "Kaggle Huge Stock Market Dataset, MSFT subset (pmdarima.load_msft)"
    # Price ratios are invariant to a common multiplicative split adjustment.
    # Volume uses a log1p transform. Rows are trading sessions, not calendar days.
    sources = [
        Series("MSFT log return", stock_dates[1:],
               np.diff(np.log(msft.Close.to_numpy(dtype=float))), "log return", kaggle),
        Series("MSFT log range", stock_dates,
               np.log(msft.High.to_numpy(dtype=float) / msft.Low.to_numpy(dtype=float)),
               "log(high/low)", kaggle),
        Series("MSFT log volume", stock_dates, np.log1p(msft.Volume.to_numpy(dtype=float)),
               "log(1+volume)", kaggle),
    ]
    co2 = load_pandas().data["co2"].loc[lambda x: x.index < CUTOFF].ffill().dropna()
    sources.append(Series("Mauna Loa CO2", pd.DatetimeIndex(co2.index),
                          co2.to_numpy(dtype=float), "ppm", "statsmodels Mauna Loa weekly CO2"))
    spots = load_sunspots()
    sources.append(Series("Monthly sunspots", pd.date_range("1749-01-01", periods=len(spots), freq="MS"),
                          np.asarray(spots, dtype=float), "sunspot number", "pmdarima.load_sunspots"))
    target = load_taylor()
    taylor = Series("Taylor electricity demand", pd.date_range(CUTOFF, periods=len(target), freq="30min"),
                    np.asarray(target, dtype=float), "MW", "Taylor (2003), pmdarima.load_taylor")
    if any(s.dates[-1] >= taylor.dates[0] for s in sources):
        raise ValueError("Pretraining data must precede the target series")
    return sources, taylor


@dataclass(frozen=True)
class Windows:
    x: np.ndarray
    y: np.ndarray
    origin: np.ndarray  # index of first future value

    def __len__(self):
        return len(self.origin)

    def take(self, indices):
        return Windows(self.x[indices], self.y[indices], self.origin[indices])


def forecast_windows(values, start: int, end: int, context: int, horizon: int, stride: int):
    """All targets lie in [start, end); history may precede start, never origin."""
    values = np.asarray(values)
    if not 0 <= start < end <= len(values) or min(context, horizon, stride) <= 0:
        raise ValueError("Invalid window specification")
    origins = np.arange(max(start, context), end - horizon + 1, stride, dtype=int)
    if len(origins) == 0:
        raise ValueError("No eligible windows")
    x = np.stack([values[i-context:i] for i in origins]).astype(np.float32)
    y = np.stack([values[i:i+horizon] for i in origins]).astype(np.float32)
    return Windows(x, y, origins)


def target_splits(series: Series, cfg: Config):
    n = len(series.values)
    # Align boundaries to horizon multiples; reference horizon = a day.
    train_end = round(n * cfg.target_train_fraction / cfg.horizon) * cfg.horizon
    val_end = round(n * (cfg.target_train_fraction + cfg.target_val_fraction) / cfg.horizon) * cfg.horizon
    bounds = [(0, train_end), (train_end, val_end), (val_end, n)]
    windows = [forecast_windows(series.values, a, b, cfg.context, cfg.horizon,
                                cfg.train_stride if i == 0 else cfg.eval_stride)
               for i, (a, b) in enumerate(bounds)]
    return windows, bounds


def patch_windows(values, context: int, stride: int):
    if len(values) < context:
        raise ValueError("Source partition shorter than context")
    return np.stack([values[i:i+context] for i in range(0, len(values)-context+1, stride)]).astype(np.float32)


def source_splits(sources: Sequence[Series], cfg: Config):
    """Within-source split before windowing: no shared train/validation samples."""
    train, val, rows = [], [], []
    for series in sources:
        end = int(len(series.values) * cfg.source_train_fraction)
        a = patch_windows(series.values[:end], cfg.context, cfg.source_stride)
        b = patch_windows(series.values[end:], cfg.context, cfg.source_stride)
        train.append(a)
        val.append(b)
        rows.append({"series": series.name, "source": series.source, "unit": series.unit,
                     "observations": len(series.values), "first": str(series.dates[0]),
                     "last": str(series.dates[-1]), "sha256": series.fingerprint(),
                     "train_end_exclusive": str(series.dates[end]), "train_windows": len(a),
                     "val_windows": len(b)})
    return np.concatenate(train), np.concatenate(val), rows


def label_subset(windows: Windows, fraction: float, seed: int):
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    rng = np.random.default_rng(seed)
    count = max(1, round(fraction * len(windows)))
    # Fractions are nested for the same seed, for paired comparisons.
    return windows.take(np.sort(rng.permutation(len(windows))[:count]))
