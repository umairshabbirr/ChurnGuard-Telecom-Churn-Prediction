"""Validation, imputation and group-by summaries."""
import numpy as np
import pandas as pd

from .models import CALL_DROPS_RANGE, TENURE_RANGE, COMPLAINTS_RANGE

RANGES = {"call_drops": CALL_DROPS_RANGE,
          "tenure_months": TENURE_RANGE,
          "complaints": COMPLAINTS_RANGE}


def validate(df, id_col="id"):
    """Return (clean_df, rejected_df). Removes duplicate IDs and out-of-range values;
    missing values are kept for imputation."""
    df = df.copy()
    reasons = pd.Series("", index=df.index)
    dup = df[id_col].duplicated(keep="first")
    reasons[dup] = "duplicate ID"
    for col, (lo, hi) in RANGES.items():
        if col in df:
            bad = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            reasons[bad & (reasons == "")] = f"{col} outside {lo}-{hi}"
    rejected = df[reasons != ""].assign(reason=reasons[reasons != ""])
    return df[reasons == ""].reset_index(drop=True), rejected.reset_index(drop=True)


def impute_median(df, cols):
    """Fill missing values with the column median. Returns (df, stats)."""
    df = df.copy()
    stats = {}
    for col in cols:
        known = df[col].dropna()
        stats[col] = {"mean": float(np.mean(known)), "median": float(np.median(known))}
        df[col] = df[col].fillna(stats[col]["median"])
    return df, stats


def group_summary(df, by, cols):
    return df.groupby(by)[cols].mean().round(2)


def churn_percentage(df, label_col="label", churn_value="C"):
    return round(100.0 * (df[label_col] == churn_value).mean(), 2)


class DataCleaner:
    """Object-oriented wrapper used by the pipeline (matches the UML class diagram)."""

    def __init__(self, ranges=None):
        self.__ranges = dict(ranges or RANGES)    # private: valid ranges cannot be changed from outside

    @property
    def ranges(self):
        return dict(self.__ranges)

    def validate(self, df, id_col="id"):
        return validate(df, id_col)

    def impute_median(self, df, cols):
        return impute_median(df, cols)

    def group_summary(self, df, by="label", cols=("call_drops", "tenure_months", "complaints")):
        return group_summary(df, by, list(cols))
