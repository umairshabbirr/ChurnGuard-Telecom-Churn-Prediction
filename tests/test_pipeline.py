"""Oracle tests: the code must reproduce the hand-worked calculations. Run: python -m pytest"""
import json
import os
import tempfile

import pandas as pd

from churnguard.loaders import CSVLoader, JSONLoader
from churnguard.cleaning import impute_median, group_summary, churn_percentage, validate
from churnguard.models import UsageRecord, ComplaintRecord
from churnguard.rules import check_subscriber, count_results, rule1, rule2
from churnguard.evaluation import evaluate
from churnguard.cleaning import DataCleaner
from churnguard.churn_model import ChurnModel
from churnguard.loaders import DataLoader

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root


def sample():
    subs = CSVLoader(os.path.join(HERE, "data", "sample_subscribers.csv")).load()
    return pd.DataFrame([s.to_dict() for s in subs])


def test_task1_cleaning():
    loader = CSVLoader(os.path.join(HERE, "data", "sample_subscribers.csv"))
    df = pd.DataFrame([s.to_dict() for s in loader.load()])
    assert list(df.id) == [f"C{i:02d}" for i in range(1, 11)]
    reasons = dict(loader.errors)
    assert "duplicate" in reasons["C10"] and "outside" in reasons["C11"]
    # pandas validate() gives the same result
    raw = pd.read_csv(os.path.join(HERE, "data", "sample_subscribers.csv"))
    clean, rej = validate(raw)
    assert len(clean) == 10 and len(rej) == 2


def test_task2_imputation():
    df, st = impute_median(sample(), ["call_drops", "tenure_months"])
    assert round(st["call_drops"]["mean"], 2) == 18.33 and st["call_drops"]["median"] == 15
    assert round(st["tenure_months"]["mean"], 2) == 18.89 and st["tenure_months"]["median"] == 14
    assert df.loc[df.id == "C03", "call_drops"].item() == 15
    assert df.loc[df.id == "C02", "tenure_months"].item() == 14


def test_task3_groupby():
    df, _ = impute_median(sample(), ["call_drops", "tenure_months"])
    g = group_summary(df, "label", ["call_drops", "tenure_months", "complaints"])
    assert list(g.loc["C"]) == [27.8, 6.8, 2.6]
    assert list(g.loc["S"]) == [8.2, 30.0, 1.2]
    assert churn_percentage(df) == 50.0


def test_task4_dry_run():
    assert check_subscriber(24, 14, 1) == "WATCH"
    assert check_subscriber(16, 10, 3) == "RETAIN"
    assert check_subscriber(-5, 10, 1) == "INVALID"
    df, _ = impute_median(sample(), ["call_drops", "tenure_months"])
    recs = df[["call_drops", "tenure_months", "complaints"]].itertuples(index=False)
    assert count_results(recs) == {"NORMAL": 5, "WATCH": 1, "RETAIN": 4}


def test_task5_rules():
    df, _ = impute_median(sample(), ["call_drops", "tenure_months"])
    r1 = evaluate(df.label, [rule1(v) for v in df.call_drops])
    r2 = evaluate(df.label, [rule2(v) for v in df.tenure_months])
    assert r1["accuracy"] == 0.9 and r2["accuracy"] == 0.9
    assert r1["missed_churners"] == 1 and r2["missed_churners"] == 1


def test_task6_models():
    actual = list("CCCCCCSSSS")
    a = evaluate(actual, list("CCCCCSCCSS"))
    b = evaluate(actual, list("CCCCSSSSSS"))
    assert (a["accuracy"], a["missed_churners"], a["unneeded_discounts"]) == (0.7, 1, 2)
    assert (b["accuracy"], b["missed_churners"], b["unneeded_discounts"]) == (0.8, 2, 0)


def test_boundary_cases():
    # thresholds: values exactly on a threshold do NOT trigger (strict > / <)
    assert check_subscriber(20, 12, 2) == "NORMAL"      # TC-07
    assert check_subscriber(21, 11, 3) == "RETAIN"      # TC-08
    assert check_subscriber(12, 12, 2) == "NORMAL"
    assert check_subscriber(13, 12, 2) == "NORMAL"      # score 1
    assert check_subscriber(13, 12, 3) == "WATCH"       # score 2
    assert check_subscriber(0, 600, 0) == "NORMAL"      # lower/upper limits valid
    assert check_subscriber(500, 0, 50) == "RETAIN"
    assert check_subscriber(501, 10, 1) == "INVALID"
    for bad in (-5, 501):
        try:
            UsageRecord(bad, 10); raise AssertionError("accepted invalid value")
        except ValueError:
            pass
    try:
        ComplaintRecord(51); raise AssertionError
    except ValueError:
        pass
    assert UsageRecord(None, 10).call_drops is None     # missing kept for imputation


def test_file_errors():
    try:
        CSVLoader("no_such_file.csv").load(); raise AssertionError
    except FileNotFoundError:
        pass
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        empty = fh.name
    try:
        CSVLoader(empty).load(); raise AssertionError
    except ValueError:
        pass
    jl = JSONLoader(os.path.join(HERE, "data", "sample_malformed.jsonl"))
    subs = jl.load()
    assert [s.subscriber_id for s in subs] == ["J01", "J02", "J04"]
    assert any("malformed" in e[1] for e in jl.errors)


def test_oop_design():
    # inheritance + overriding
    assert issubclass(CSVLoader, DataLoader) and issubclass(JSONLoader, DataLoader)
    assert CSVLoader.load is not DataLoader.load and JSONLoader.load is not DataLoader.load
    try:
        DataLoader("x").load(); raise AssertionError
    except NotImplementedError:
        pass
    # encapsulation: private attributes are name-mangled, setters validate
    u = UsageRecord(10, 10)
    assert not hasattr(u, "__call_drops") and hasattr(u, "_UsageRecord__call_drops")
    try:
        u.call_drops = -1; raise AssertionError
    except ValueError:
        pass
    subs = CSVLoader(os.path.join(HERE, "data", "sample_subscribers.csv")).load()
    try:
        subs[0].subscriber_id = "X"; raise AssertionError("ID must be read-only")
    except AttributeError:
        pass
    # DataCleaner and ChurnModel classes reproduce the same numbers
    df, st = DataCleaner().impute_median(sample(), ["call_drops", "tenure_months"])
    assert st["tenure_months"]["median"] == 14
    assert ChurnModel.check_subscriber(24, 14, 1) == "WATCH"


def test_malformed_csv_row():
    with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as fh:
        fh.write("id,call_drops,tenure_months,complaints,label\nA1,abc,10,1,S\nA2,5,10,1,S\n")
        name = fh.name
    loader = CSVLoader(name)
    subs = loader.load()
    assert [s.subscriber_id for s in subs] == ["A2"] and len(loader.errors) == 1


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS  {t.__name__}")
    print(f"\nAll {len(tests)} test groups passed.")
