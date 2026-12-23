"""ChurnGuard entry point: load -> validate -> clean -> analyse -> visualise -> model -> report.
Run:  python main.py   (outputs are written to ./outputs)"""
import json
import logging
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # find the churnguard package next to this file

from churnguard.loaders import CSVLoader, JSONLoader
from churnguard.cleaning import DataCleaner, churn_percentage
from churnguard.rules import check_subscriber, count_results
from churnguard import telco, viz, ml

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "outputs")
PLOTS = os.path.join(OUT, "plots")
os.makedirs(PLOTS, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(OUT, "error_log.txt"), mode="w"),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger("churnguard")


def run_sample():
    log.info("=== Small worked sample ===")
    loader = CSVLoader(os.path.join(DATA, "sample_subscribers.csv"))
    subs = loader.load()
    df = pd.DataFrame([s.to_dict() for s in subs])
    cleaner = DataCleaner()
    df, stats = cleaner.impute_median(df, ["call_drops", "tenure_months"])
    print(df.to_string(index=False))
    print("mean/median:", stats)
    print(cleaner.group_summary(df))
    print("churn %:", churn_percentage(df))
    print("counts:", count_results(df[["call_drops", "tenure_months", "complaints"]].itertuples(index=False)))
    df.to_csv(os.path.join(OUT, "sample_cleaned.csv"), index=False)
    df.to_json(os.path.join(OUT, "sample_cleaned.json"), orient="records", indent=1)
    viz.sample_scatter(df, PLOTS)

    jl = JSONLoader(os.path.join(DATA, "sample_malformed.jsonl"))
    jl.load()
    log.info("JSON loader skipped %d record(s)", len(jl.errors))
    return df


def run_real_dataset():
    log.info("=== Telecom Churn Rate dataset ===")
    path = os.path.join(DATA, "Telecom Churn Rate Dataset.xlsx")
    try:
        raw = telco.load_telco(path)
    except FileNotFoundError:
        log.error("dataset not found: %s (see data/README.md for how to get it)", path)
        return
    audit = telco.audit(raw)
    log.info("audit: %s", audit)
    df, issues = telco.clean_telco(raw)
    for ref, why in issues:
        log.warning("%s: %s", ref, why)
    df.to_csv(os.path.join(OUT, "cleaned_dataset.csv"), index=False)
    df.to_json(os.path.join(OUT, "cleaned_dataset.json"), orient="records")

    summ = DataCleaner().group_summary(df, "label", ["tenure", "MonthlyCharges", "numTechTickets", "numAdminTickets"])
    seg = df.assign(churn=(df.label == "C")).groupby(telco.SEGMENT_COL).agg(
        customers=("customerID", "count"), mean_tenure=("tenure", "mean"),
        mean_tech_tickets=("numTechTickets", "mean"), churn_rate=("churn", "mean")).round(3)
    summ.to_csv(os.path.join(OUT, "group_summary_by_label.csv"))
    seg.to_csv(os.path.join(OUT, "group_summary_by_contract.csv"))
    print(summ); print(seg)

    viz.distributions(df, PLOTS)
    viz.heatmap(df, PLOTS)
    viz.scatter(df, PLOTS)
    viz.churn_by_segment(df, "Contract", PLOTS, "04_churn_by_contract.png",
                         "Churn rate by contract type (segment used in place of region)")
    viz.churn_by_segment(df, "PaymentMethod", PLOTS, "05_churn_by_payment.png",
                         "Churn rate by payment method")

    table, cms, fitted, (X_tr, X_te, y_tr, y_te) = ml.compare(df)
    print(table.to_string(index=False))
    table.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
    viz.confusion(cms, PLOTS)
    report = ml.churn_report(df, fitted["Logistic regression"], X_te.index)
    report.to_csv(os.path.join(OUT, "churn_report.csv"), index=False)
    report.head(100).to_json(os.path.join(OUT, "churn_report_top100.json"), orient="records", indent=1)
    table.to_json(os.path.join(OUT, "model_comparison.json"), orient="records", indent=1)
    with open(os.path.join(OUT, "data_quality.json"), "w") as fh:
        json.dump({k: (list(v) if isinstance(v, tuple) else v) for k, v in audit.items()},
                  fh, indent=2, default=str)
    log.info("done: %d subscribers ranked", len(report))


if __name__ == "__main__":
    run_sample()
    run_real_dataset()
