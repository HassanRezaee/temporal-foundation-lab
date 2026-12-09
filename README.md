# Temporal Foundation Lab

A controlled study of masked time-series pretraining and probabilistic day-ahead forecasting. A small PyTorch patch Transformer is pretrained on real archival measurements from three source domains, then transferred to an electricity-demand series excluded entirely from pretraining. The benchmark compares full fine-tuning, frozen representations, random initialization, and strong statistical baselines under matched training-window budgets.

**Reference run:** CPU · 3 seeds · 36 neural forecasting fits · 72 evaluated model/budget/seed combinations · 48,384 held-out prediction records. This is a foundation-model **prototype and experimental laboratory**, not a general-purpose pretrained forecaster.

## Training evidence

### Stage 1 — Masked-patch pretraining

![Measured pretraining train and validation loss across 20 epochs](reports/reference/figures/02_pretraining_loss.png)

Training and validation curves are means across seeds; shaded regions show ±1 seed standard deviation. The best source-validation masked mean squared error (MSE), averaged across the three checkpoints, is **1.0259**, compared with **1.0997** for the visible-mean predictor and **1.2044** for linear interpolation (pooled across source windows). Interpolation is nevertheless stronger on the smooth CO₂ and sunspot channels individually; see [per-series results](reports/reference/source_reconstruction.csv).

![Actual masked reconstruction on the first Mauna Loa CO2 validation window](reports/reference/figures/03_masked_reconstruction.png)

Hidden regions are shaded; the orange line is the model's reconstruction in those regions only. This is the first CO₂ validation window, not the best-performing example. The model sees neither the hidden values nor statistics computed from them.

### Stage 2 — Downstream fine-tuning

![Measured forecasting train and validation pinball loss for scratch, frozen, fine-tuned and LSTM models](reports/reference/figures/04_finetuning_loss.png)

All curves are measured from actual optimizer runs. The upper row is training loss and the lower row is validation loss. The columns correspond to 58, 144 and 577 labeled training windows (10%, 25%, 100%). The lowest validation-loss checkpoint is evaluated on test. The target loss is normalized three-quantile pinball loss; it is not comparable numerically with the masked reconstruction objective.

## Results

Held-out mean absolute error (MAE) in megawatts, averaged across three training seeds. The test set comprises 14 non-overlapping daily forecasts (672 half-hourly observations). Lower is better.

| Model | 10% labels | 25% labels | 100% labels |
|---|---:|---:|---:|
| Pretrained + full fine-tuning | 711.3 | 585.3 | 571.0 |
| Scratch Transformer | 740.7 | 602.4 | 557.2 |
| Pretrained + frozen encoder | 893.1 | 723.0 | 670.5 |
| LSTM | 646.8 | 574.2 | 527.7 |
| Ridge | 701.9 | 596.4 | 552.8 |
| Weekly seasonal naive | **513.9** | **513.9** | **513.9** |
| Daily seasonal naive | 1,923.0 | 1,923.0 | 1,923.0 |
| Persistence | 5,696.9 | 5,696.9 | 5,696.9 |

![Held-out MAE versus training-window budget](reports/reference/figures/05_sample_efficiency.png)

**Interpretation.** Full fine-tuning reduces MAE relative to the scratch Transformer by 4.0% at the smallest budget and 2.8% at 25% labels. At the full budget, it is 2.5% worse than scratch. Frozen representations underperform. Weekly seasonal naive outperforms every learned model in this experiment. These results do not establish a general benefit from pretraining.

The reference full-budget fine-tuned model achieves 85.0% empirical coverage for its nominal 80% prediction interval, versus 84.4% for scratch and 93.3% for weekly naive. Coverage alone is insufficient; interval widths are reported alongside it.

![Forecast distributions and observations on the first four test days](reports/reference/figures/06_heldout_forecasts.png)

These four examples are fixed by chronological order (seed 17, full training budget). The model parameters remain fixed throughout the two-week test period. At each daily origin the available history, including earlier realized test observations, is used to forecast the next day.

![Held-out coverage versus prediction interval width](reports/reference/figures/07_coverage_width.png)

The full [benchmark report](reports/reference/report.html), [all run metrics](reports/reference/metrics.csv), [epoch-level histories](reports/reference/history.csv), [prediction records](reports/reference/predictions.csv), and [paired block-bootstrap results](reports/reference/paired_bootstrap.csv) are included. The bootstrap is descriptive, not confirmatory, because there are only 14 test origins.

## Data and split design

The datasets are loaded directly from the public archival datasets bundled in `pmdarima` and `statsmodels`. Installation requires package access, but the experiments do not require a Kaggle token, dataset download, API key, or cloud service.

| Dataset | Actual observations used | Role |
|---|---:|---|
| Kaggle MSFT historical data | 10,781 derived values (three correlated channels) | Source |
| Mauna Loa weekly CO₂ | 2,202 | Source |
| Monthly sunspot numbers | 2,820 | Source |
| Taylor half-hourly electricity demand | 4,032 | Target only |

The Kaggle data comprise log returns, log high/low ranges and log volume from the [Huge Stock Market Dataset](https://www.kaggle.com/borismarjanovic/price-volume-data-for-all-us-stocks-etfs/). All source dates precede the target study start on June 5, 2000. The source corpus is split before window construction (1,273 train windows and 287 later validation windows). Sources are archival observations and are not a point-in-time financial database.

![Real electricity demand and chronological train/validation/test boundaries](reports/reference/figures/01_target_split.png)

The electricity series uses 56 training days, 14 validation days, and 14 test days. Each example consists of 336 past half-hourly values (seven days) and the next 48 values (one day). Train windows overlap; validation and test target windows do not. See [data provenance, transformations and dataset terms](docs/data.md).

## Architecture

![Source-only pretraining and three controlled downstream arms](docs/architecture.svg)

The encoder projects 21 non-overlapping patches of length 16 into 48-dimensional embeddings, followed by two Transformer encoder layers with four attention heads. The encoder has 39,888 parameters.

**Pretraining:** with masked position set `M`, minimize

$$
\mathcal L_{\mathrm{mask}} = \frac{1}{|M|}\sum_{t\in M}(\widetilde{x}_t-\widehat{x}_t)^2.
$$

Here the normalization of `x` uses only visible positions. The patch projection is applied after hidden values are removed, and a learned mask embedding replaces hidden patches. This is a small implementation inspired by PatchTST, not a reproduction of its model or benchmark.

**Forecasting:** initialize the encoder from the pretrained checkpoint or random weights. Predict a correction to the weekly seasonal reference, with three ordered quantiles (0.1, 0.5, 0.9). Train with pinball loss, $\rho_\tau(u)=\max(\tau u,(\tau-1)u)$, where $u=y-q_\tau$. All models use the same historical context; the frozen encoder also disables dropout. Classical prediction intervals use validation residuals only.

See [experimental protocol](docs/methodology.md) for matched arms, metrics and limitations.

## Run locally

Python 3.10+; the reference environment was Linux, Python 3.13.5, CPU PyTorch 2.10.0, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, pmdarima 2.1.1, and statsmodels 0.14.6. Exact recorded versions are in [manifest.json](reports/reference/manifest.json). Use Python 3.11 or newer if possible; package availability varies by platform.

From the extracted repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
pytest -q
```

Smoke experiment (two epochs, one seed, one label budget):

```bash
temporal-lab run --config configs/smoke.json --out reports/smoke
```

Full reference experiment (20 pretraining and 24 downstream epochs per fit):

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 temporal-lab run \
  --config configs/reference.json --out reports/reproduction
```

The output directory must be new or empty. Open the resulting `report.html` in a browser. The complete reference training/evaluation took 67 seconds in the recorded CPU environment, excluding package installation and plotting; this is a measured historical runtime, not a promise for other hardware. Hardware, library versions and thread settings affect runtime and numerical reproducibility.

Regenerate the reference figures without retraining (re-loads and verifies the original target fingerprint):

```bash
temporal-lab report --run-dir reports/reference
```

### Load a trained checkpoint

```python
from pathlib import Path
import torch
from temporal_lab.config import Config
from temporal_lab.data import load_reference_data, target_splits
from temporal_lab.models import PatchForecaster, predict

root = Path("reports/reference")
cfg = Config.from_json(root / "config.json")
weights = torch.load(root / "finetuned_forecaster.pt", map_location="cpu", weights_only=True)
model = PatchForecaster(cfg).eval()
model.load_state_dict(weights["model"])
_, target = load_reference_data()
(_, _, test), _ = target_splits(target, cfg)
quantiles_mw = predict(model, torch.tensor(test.x[:1]))
print(quantiles_mw.shape)  # (1, 48, 3): q10, q50, q90
```

The included `pretrained_encoder.pt` contains seed-17 encoder and reconstruction weights; `finetuned_forecaster.pt` contains its full-budget downstream checkpoint. Load only checkpoints you trust.

## Repository map

```text
src/temporal_lab/
  config.py       Validated experiment configuration
  data.py         Real-data loaders, splits and label budgets
  models.py       Shared encoder, masking, quantiles, LSTM
  training.py     Optimization, validation and checkpoints
  baselines.py    Seasonal, persistence and ridge references
  metrics.py      Forecast scores and paired block bootstrap
  experiment.py   Paired execution and evidence logging
  report.py       Figures and self-contained HTML report
  cli.py          Run/report entry points
configs/          Reference and smoke configurations
tests/            Leakage, masking, training, metrics and artifact tests
docs/             Data provenance, architecture and methodology
reports/reference/ Actual curves, predictions, checkpoints and report
```

## Validation and limitations

- Temporal leakage: source partitions are constructed before windowing; all future targets remain inside their designated splits. Tests mutate future observations and masked values to verify they cannot affect historical inputs or normalization.
- Reproducibility: fixed validation masks, seed-matched label subsets, best validation checkpoints, exact data hashes, recorded dependencies, and prediction-level evidence. Every reference metric is recalculated in the regression suite.
- The experiment is small, uses a single target dataset and 14 held-out forecast origins, and pools source channels of differing frequencies. The 10% and 25% budgets refer to overlapping labeled windows, not independent observations. The results are not a generalization claim. Neither classification nor anomaly detection, larger public models, GPU/distributed training, or a broad cross-dataset benchmark is implemented in this release.
- Docker and GitHub Actions are provided but have not been run on their target infrastructure. See [methodology](docs/methodology.md) for scientific caveats and [validation record](docs/validation.md) for executed checks.

## References

1. Nie et al. (2023), [A Time Series is Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730), ICLR.
2. Taylor (2003), *Short-term electricity demand forecasting using double seasonal exponential smoothing*, Journal of the Operational Research Society, 54, 799–805. [Dataset documentation](https://alkaline-ml.com/pmdarima/2.0.2/modules/generated/pmdarima.datasets.load_taylor.html).
3. Hyndman and Koehler (2006), *Another look at measures of forecast accuracy*, International Journal of Forecasting, 22(4), 679–688.
4. [Data source citations and usage terms](docs/data.md).

The proposed MIT license covers the original software, not upstream datasets. Verify third-party dataset redistribution terms, especially for the Taylor benchmark, before public release.
