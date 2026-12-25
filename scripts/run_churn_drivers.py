# scripts/run_churn_drivers.py
"""Churn rate by contract, payment method, internet service, tech support and tenure.

Runs on the full labeled dataset after validation (quarantined rows excluded)
and writes a CSV you can open in Excel or Google Sheets.
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[1]))

from configs.settings import PROCESSED_DIR, RAW_DATA_PATH, ensure_dirs, setup_logging

logger = logging.getLogger(__name__)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-path", default=str(RAW_DATA_PATH))
    p.add_argument("--output", default=str(Path(PROCESSED_DIR) / "churn_drivers.csv"))
    p.add_argument("--min-customers", type=int, default=50)
    p.add_argument("--log-level", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    setup_logging(args.log_level)
    ensure_dirs()
    from ingestion.loader import load_data
    from ingestion.validator import validate_data
    from intelligence.insights.churn_drivers import churn_labels, driver_ranking, driver_table, findings

    try:
        df, _, report = validate_data(load_data(args.data_path), return_report=True)
        table = driver_table(df)
        ranking = driver_ranking(table, min_customers=args.min_customers)
    except Exception:
        logger.exception("Fatal churn-driver error")
        sys.exit(1)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    overall = churn_labels(df).mean()
    print(f"Customers analysed: {report['n_output']:,} (quarantined: {report['n_quarantined']})")
    print(f"Overall churn rate: {overall:.1%}\n")
    print("Largest gaps (descriptive, not causal):")
    for line in findings(ranking):
        print(f"- {line}")
    print(f"\nFull table -> {out}")


if __name__ == "__main__":
    main()
