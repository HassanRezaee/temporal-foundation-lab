# Data lineage

The reference run uses real archival observations bundled with `pmdarima` 2.1.1 and
`statsmodels` 0.14.6. It does not require an API key or a dataset download after
installing these packages. The original data are not separately bundled in this
repository. Plots, one reconstructed source window, and held-out forecast records
are retained as experimental evidence. The software license does not supersede
third-party data terms. Review those terms before public redistribution.

## Source corpus (pretraining only)

All source dates precede 2000-06-05, the first timestamp of the downstream series.
Each univariate channel is independently windowed, after a chronological 75/25
source split. Channels from the same stock are correlated, not three independent
assets. Each row of the table is a channel, not a unique physical measurement.

| Source | Transformation | Observations | Train windows | Validation windows |
|---|---|---:|---:|---:|
| MSFT close | difference of natural log adjusted close | 3,593 | 295 | 71 |
| MSFT high/low | log(high/low) | 3,594 | 295 | 71 |
| MSFT volume | log(1 + volume) | 3,594 | 295 | 71 |
| Mauna Loa weekly CO₂ | forward-fill missing weekly samples from the past | 2,202 | 165 | 27 |
| Monthly sunspots | original values | 2,820 | 223 | 47 |
| Total | | 15,803 | 1,273 | 287 |

- The MSFT series is the subset distributed with [`pmdarima.datasets.load_msft`](https://alkaline-ml.com/pmdarima/2.0.3/modules/generated/pmdarima.datasets.load_msft.html), originally from Boris Marjanovic's [Huge Stock Market Dataset](https://www.kaggle.com/borismarjanovic/price-volume-data-for-all-us-stocks-etfs/), labelled CC0. The subset covers trading sessions before June 5, 2000. These are retrospectively adjusted archival observations, not point-in-time financial data. The experiment does not predict securities or make trading recommendations.
- Mauna Loa CO₂ data: [statsmodels dataset documentation](https://www.statsmodels.org/stable/datasets/generated/co2.html); public domain. Keeling, C.D. and T.P. Whorf (2004), *Atmospheric CO2 concentrations derived from flask air samples at sites in the SIO network*. Carbon Dioxide Information Analysis Center, Oak Ridge National Laboratory.
- Sunspots: [`pmdarima.datasets.load_sunspots`](https://alkaline-ml.com/pmdarima/modules/generated/pmdarima.datasets.load_sunspots.html), monthly mean relative sunspot numbers, Jan 1749–Dec 1983. Original R `sunspots` series. The archived package's source and license terms apply.

The dates describe observations, not historical publication availability. Each patch spans the same number of **observations**, not the same physical duration. Source windows are pooled in proportion to their count. There is no interpolation between source partitions or synchronization across sources. The source validation set measures reconstruction on later windows of the same source channels, not held-out domains.

## Target (never used during pretraining)

Taylor, J. W. (2003). Short-term electricity demand forecasting using double seasonal exponential smoothing. *Journal of the Operational Research Society*, 54, 799–805. [`pmdarima.datasets.load_taylor`](https://alkaline-ml.com/pmdarima/2.0.2/modules/generated/pmdarima.datasets.load_taylor.html).

The 4,032 half-hourly demand observations (MW) run from June 5 to August 27, 2000. The 84-day sequence is split at daily boundaries:

| Partition | Dates | Raw observations | Forecast origins |
|---|---|---:|---:|
| Train | Jun 5–Jul 30 | 2,688 | 577 (stride 4) |
| Validation | Jul 31–Aug 13 | 672 | 14 (stride 48) |
| Test | Aug 14–Aug 27 | 672 | 14 (stride 48) |

Each origin uses the previous 336 samples (7 days) and predicts the next 48 (24 hours). Target intervals do not cross partitions. Validation/test history may include observations already available at the current origin, including earlier test days. Model parameters are frozen throughout test. This is rolling-origin evaluation, not a single two-week recursive forecast.

`reports/reference/manifest.json` contains per-channel hashes over timestamp int64 values and little-endian float64 transformed values, split bounds and exact dependency versions. The target fingerprint is checked when regenerating report figures. A full raw copy of the Taylor data is deliberately omitted; the package loader reconstructs it. A separate explicit redistribution license for the Taylor series was not established in this review. Check original source terms before publicly distributing the forecast records and derived plots.
