"""Summary tables as an Excel workbook, without customer IDs or other row-level data."""

from __future__ import annotations

import io

import pandas as pd

from intelligence.insights.churn_drivers import churn_labels, driver_ranking, driver_table
from intelligence.insights.model_tradeoff import outreach_curve
from intelligence.segmentation.segment_insights import segment_profile
from simulation.strategy_breakdown import strategy_impact_breakdown

SHEET_NAME_LIMIT = 31  # Excel's hard limit


def summary_workbook(df: pd.DataFrame, run_id: str) -> bytes:
    """Every summary table for the scored test customers."""
    drivers = driver_table(df)
    return to_xlsx_bytes({
        "Churn drivers": drivers,
        "Driver ranking": driver_ranking(drivers, min_customers=30),
        "Segment profiles": segment_profile(df),
        "Offers": strategy_impact_breakdown(df),
        "Outreach curve": outreach_curve(churn_labels(df), df["churn_probability"]),
    }, notes=[
        f"Model run {run_id}, {len(df):,} test customers from a public telecom dataset.",
        "Churn drivers show what happened. They are differences between groups, not causes.",
        "Offer effects are assumptions. Values are estimates, not measured results.",
    ])


def to_xlsx_bytes(sheets: dict[str, pd.DataFrame], notes: list[str] | None = None) -> bytes:
    """One workbook, one sheet per table, plus an optional 'About' sheet."""
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        if notes:
            pd.DataFrame({"About this export": notes}).to_excel(writer, sheet_name="About", index=False)
        for name, frame in sheets.items():
            sheet = name[:SHEET_NAME_LIMIT]
            frame.to_excel(writer, sheet_name=sheet, index=False)
            ws = writer.sheets[sheet]
            for row in ws.iter_rows():
                for cell in row:
                    if cell.data_type == "f":  # text from the data must never run as a formula
                        cell.data_type = "s"
            for idx, col in enumerate(frame.columns, start=1):
                width = max(len(str(col)), *(len(str(v)) for v in frame[col].head(200))) if len(frame) else len(str(col))
                ws.column_dimensions[ws.cell(row=1, column=idx).column_letter].width = min(width + 2, 50)
    return buffer.getvalue()
