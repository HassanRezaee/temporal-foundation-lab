# Validation record

Reference benchmark completed locally on Linux with CPU PyTorch (2.10.0+cpu,
Python 3.13.5). The run trained three masked encoders and 36 neural forecasting
models, evaluated 36 statistical baseline configurations, and produced 48,384
held-out prediction records. Total recorded experiment time: 67.02 seconds.

The automated test suite passed 49 tests with 94% statement coverage over
`src/temporal_lab` (coverage invocation excludes the upload helper). The CLI
entry point was independently exercised with `configs/smoke.json`, producing
all seven figures, metrics and the HTML report. Figures were regenerated from
the final reference artifacts and visually inspected. Saved checkpoint replay
agreed with the recorded seed-17 full-budget fine-tune predictions to within
0.02 MW. Each of the 72 run-level metric rows was recomputed from saved
predictions during tests.

The test suite includes masked-value invariance, chronological split and
future mutation checks, deterministic masks and pretraining, ordered
quantiles, frozen encoder weights, baseline independence from test labels,
known-metric examples, artifact checks, and end-to-end training and reporting.

Not validated: macOS installation, CUDA execution, Docker build, hosted CI,
authenticated GitHub upload, or additional real datasets. The reference
experiment used the archival package datasets, not a fresh Kaggle download.
