# 15 — Testing

Run `pytest -q`. CI runs the suite on Python 3.11 and requires `pip-audit` to pass. It upgrades the runner's `setuptools` to 84.2.1 before installing project dependencies because the runner's older 79.0.1 release is reported as vulnerable. Streamlit 1.66.1 accepts Pillow 13, which addresses the earlier Pillow advisories without waiving the audit gate.

`tests/test_training_inference_workflow.py` checks unlabeled inference, stable scoring across different batch compositions, non-finite and conflicting input quarantine, rejection of a mixed model/feature bundle, rejection of input that lacks a trained column, and churn probabilities that match the observed rate. `tests/test_allocator.py` includes a case where exact assignment beats greedy density selection. `tests/test_simulator_parity.py` checks that the simulator total matches the allocator objective. `tests/test_dashboard.py` runs the dashboard on a small trained model: the token gate, the filters, and an empty view. Other tests cover the validator, feature engineering, CLV, eligibility, and ROI.

The bundled Telco file has no observation timestamps or treatment outcomes. Tests establish code behavior, not temporal prediction quality, causal effectiveness, production security, or financial validity. Those require representative dated data and deployment-specific checks.
