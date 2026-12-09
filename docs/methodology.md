# Experimental protocol

## Hypothesis

A shared patch encoder trained with a masked reconstruction objective on
unrelated archival series may provide a useful initialization for day-ahead
electricity forecasting when labeled windows are scarce. The reference run is a
small transfer-learning experiment, **not** a trained general-purpose foundation
model or a claim of state-of-the-art forecasting.

## Architecture

A univariate history of 336 values is represented by 21 non-overlapping patches
of length 16. A shared linear projection embeds each patch in 48 dimensions.
Learned positional embeddings, two pre-normalized Transformer encoder layers
(four attention heads, 96-dimensional feed-forward layer), and final layer
normalization produce the encoder representation (39,888 parameters).

The masking objective uses eight of 21 patches, sampled without replacement.
The visible-only context mean and population standard deviation are used for
normalization; hidden values are never used to calculate either statistic. The
masked patch values are replaced by a learned mask token, and the reconstruction
head predicts the samples in each patch. Mean squared error is evaluated on
masked positions alone. Training masks change per batch, while validation masks
are fixed across epochs and seeds. The checkpoint minimizes held-out source
reconstruction error.

The downstream forecaster replaces the reconstruction head with a direct
multi-horizon quantile head. Context normalization uses all observed historical
values, and the output is transformed back to MW. A common weekly seasonal
reference makes the prediction a residual correction of last week's same
48-step demand profile. For raw outputs `m`, `a`, and `b`, the quantiles are
`q10 = m - softplus(a)`, `q50 = m`, `q90 = m + softplus(b)`. The residual
reference is added to all three. This prevents quantile crossing by design.

## Controlled arms

- Scratch: randomly initialized patch encoder and forecast head.
- Frozen: initialize from the source checkpoint, keep the encoder in evaluation
  mode, train only the forecast head (145,296 trainable parameters).
- Fine-tune: initialize from the same source checkpoint, train encoder and head
  (185,184 parameters). The unused mask token is counted but not used downstream.
- LSTM: same normalized historical patches and weekly residual reference,
  recurrent encoder and probabilistic forecast head (38,544 parameters).
- Ridge: direct multi-output regression on context-normalized lag features,
  predicting the weekly-reference residual, alpha 10.
- Persistence, previous-day seasonal naive, previous-week seasonal naive.

The seed, nested labeled-window subset, forecast head initialization for the
three transformer arms, batch ordering, optimizer settings, and validation/test
origins are matched within each seed and budget. AdamW, constant learning rate
0.001, weight decay 0.0001, gradient-norm clipping at 1, and 24 forecast epochs
are fixed in `configs/reference.json`. Source pretraining uses 20 epochs. The
checkpoint with minimum validation loss is evaluated; all epochs are recorded.

The 10%, 25%, and 100% budgets correspond to 58, 144 and 577 rolling training
windows. Overlapping training windows mean the fractions are not fractions of
independent labeled observations. The fixed epoch count also means smaller
budgets entail fewer optimizer updates. Validation uses the same 14 full
forecast days regardless of label budget, so this is not a total-label-cost study.
No hyperparameter search was conducted. The baseline weekly reference is
specified in advance based on the documented weekly seasonality of the dataset.

## Metrics

For residual `u = y - q_tau`, the pinball loss is `max(tau*u, (tau-1)*u)`.
Training uses normalized targets; reported held-out pinball loss is in MW.
Point MAE and RMSE use the predicted median. Mean absolute scaled error (MASE)
uses the mean absolute seasonal difference (lag 336) in the training partition
only. Central 80% interval coverage is the fraction of observations between the
10th and 90th percentiles; width is the mean difference between those quantiles.
Classical prediction intervals use pooled validation residual quantiles,
clamped to include the point prediction. They are empirical, not conformal
intervals or a nominal coverage guarantee. The reported mean pinball loss is a
three-quantile score, not an exact continuous ranked probability score (CRPS).

Each metric is first calculated on a single run, then averaged across seeds;
error bars are standard deviations across seeds, not confidence intervals.
`paired_bootstrap.csv` records descriptive paired differences in MAE for
fine-tune versus scratch and fine-tune versus weekly naive. For each held-out
origin, average the per-step absolute-error difference over seeds, then perform
2,000 circular moving-block resamples (block length three forecast days). With
only 14 test origins, these intervals are fragile: they omit selection and
cross-dataset uncertainty, and should not be interpreted as confirmatory tests.

## Limitations and next steps

- The pretraining corpus is small and contains correlated financial channels;
  the different observation frequencies are not explicitly encoded. Source
  validation domains overlap with source training domains.
- The target is a single electricity series with only 14 validation and 14 test
  days. Forecasts can benefit from the very strong weekly seasonal signal; the
  weekly baseline is superior on the reference split.
- The validation set is small; seed-specific best epochs can be noisy. There
  was no nested tuning, target-dataset replication, or multi-target experiment.
- The low-data advantage over scratch is modest and reverses at the full budget.
  Frozen features underperform. The negative results are retained.
- Future work: multiple ETT/Monash/GIFT-Eval series with disjoint source and
  target identities, source-domain weighting and cadence embeddings, context
  length and mask-ratio ablations, classification and anomaly tasks, compare
  larger public pretrained forecasters. None of these are claimed as completed.
- No GPUs or distributed jobs were used for the reference run. The optional
  CUDA path, Docker image, and hosted CI require separate validation.

## References

Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023). [A Time Series is
Worth 64 Words: Long-term Forecasting with Transformers](https://arxiv.org/abs/2211.14730).
ICLR. This project implements a small patch-based encoder inspired by the paper,
not a reproduction of the published PatchTST benchmark or codebase.

Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast
accuracy. *International Journal of Forecasting*, 22(4), 679–688.

Taylor, J. W. (2003). Short-term electricity demand forecasting using double
seasonal exponential smoothing. *Journal of the Operational Research Society*,
54, 799–805.
