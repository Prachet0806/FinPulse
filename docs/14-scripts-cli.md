# 14 — Scripts and CLI

All commands run from the repository root and accept `--log-level` unless noted.

| Command | Purpose |
|---|---|
| `python scripts/run_pipeline.py --mode train [--data-path PATH]` | Train on labeled data; publish a bundle and held-out evaluation. This is the default CLI mode. |
| `python scripts/run_pipeline.py --mode inference --data-path PATH` | Score an unlabeled cohort with the stored bundle. |
| `python scripts/score_customers.py --data-path PATH [--checkpoint-dir PATH]` | Explicit inference command; optionally save scored Parquet output. |
| `python scripts/run_churn_drivers.py [--data-path PATH] [--output PATH] [--min-customers N]` | Print the largest churn gaps between customer groups and write them to `data/processed/churn_drivers.csv`. |
| `python scripts/run_ingestion.py` | Inspect loading and validation. |

`run_pipeline.py` also prints sample rows, scenario economics, and the strategy breakdown. Training replaces the active bundle. Production-style training and inference use `pipeline/model_bundle.py`, which fits preprocessing only on the training cohort.
