"""Loading and cleaning the real Telecom Churn Rate dataset, and mapping its columns
onto the original design (see docs/ARCHITECTURE.md)."""
import logging

import numpy as np
import pandas as pd

log = logging.getLogger("churnguard")

# Mapping of dataset columns onto original design fields
COLUMN_MAP = {
    "customerID": "id",
    "tenure": "tenure_months",          # months with the operator (direct match)
    "numTechTickets": "call_drops",     # proxy: technical/network fault tickets
    "numAdminTickets": "complaints",    # administrative complaint tickets
}
SEGMENT_COL = "Contract"                # stands in for 'region' (no region column)


def load_telco(path):
    """Read the Excel/CSV file; raise FileNotFoundError if absent."""
    if str(path).lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def audit(df):
    """Return a dict describing data-quality problems found in the raw file."""
    tc_text = df["TotalCharges"].astype(str).str.strip()
    blank_tc = int((tc_text == "").sum())
    tc = pd.to_numeric(df["TotalCharges"], errors="coerce")
    expected = df["MonthlyCharges"] * df["tenure"]
    ratio = tc / expected.replace(0, np.nan)
    return {
        "rows": len(df), "columns": df.shape[1],
        "duplicate_rows": int(df.duplicated().sum()),
        "duplicate_ids": int(df["customerID"].duplicated().sum()),
        "blank_TotalCharges": blank_tc,
        "TotalCharges_stored_as_text": df["TotalCharges"].dtype == object or str(df["TotalCharges"].dtype) == "str",
        "tenure_zero_rows": int((df["tenure"] == 0).sum()),
        "TotalCharges_off_by_>25pct": int(((ratio < 0.75) | (ratio > 1.25)).sum()),
        "no_service_levels": int(df.isin(["No internet service", "No phone service"]).any(axis=1).sum()),
        "churn_rate_pct": round(100 * (df["Churn"] == "Yes").mean(), 2),
        "tenure_range": (int(df.tenure.min()), int(df.tenure.max())),
        "tech_tickets_range": (int(df.numTechTickets.min()), int(df.numTechTickets.max())),
        "admin_tickets_range": (int(df.numAdminTickets.min()), int(df.numAdminTickets.max())),
    }


def clean_telco(df):
    """Fix types, remove duplicates/invalid rows, impute, harmonise categories.
    Returns (clean_df, log_rows)."""
    df = df.copy()
    issues = []
    before = len(df)
    df = df.drop_duplicates(subset="customerID", keep="first")
    if len(df) < before:
        issues.append(("dataset", f"removed {before - len(df)} duplicate IDs"))

    # range checks from the design brief
    bad = (df.tenure < 0) | (df.tenure > 600) | (df.numTechTickets < 0) | \
          (df.numTechTickets > 500) | (df.numAdminTickets < 0) | (df.numAdminTickets > 50)
    for cid in df.loc[bad, "customerID"]:
        issues.append((cid, "value outside valid range - removed"))
    df = df[~bad]

    # TotalCharges: text -> number. Blanks are brand-new customers (tenure 0), so the
    # logically correct value is 0 (nothing billed yet); the median would be wrong here.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip()
                                       .replace("", np.nan), errors="coerce")
    for cid in df.loc[df.TotalCharges.isna(), "customerID"]:
        issues.append((cid, "blank TotalCharges (tenure 0) - filled with 0"))
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # any other numeric gaps -> median (none in this file, kept for robustness)
    for col in ["tenure", "MonthlyCharges", "numTechTickets", "numAdminTickets"]:
        if df[col].isna().any():
            med = df[col].median()
            issues.append((col, f"{df[col].isna().sum()} missing filled with median {med}"))
            df[col] = df[col].fillna(med)

    # harmonise inconsistent category levels
    df = df.replace({"No internet service": "No", "No phone service": "No"})
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"})
    df["label"] = df["Churn"].map({"Yes": "C", "No": "S"})
    return df.reset_index(drop=True), issues
