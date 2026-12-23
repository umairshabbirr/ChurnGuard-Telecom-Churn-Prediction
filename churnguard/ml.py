"""Rule baselines and scikit-learn classifiers on one 80/20 split."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .evaluation import evaluate
from .churn_model import ChurnModel
from .rules import check_subscriber

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "numTechTickets", "numAdminTickets"]
CATEGORICAL = ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling",
               "SeniorCitizen", "Partner", "Dependents", "OnlineSecurity", "TechSupport"]
SEED = 42


def split(df):
    X, y = df[NUMERIC + CATEGORICAL], (df.label == "C").astype(int)
    return train_test_split(X, y, test_size=0.20, random_state=SEED, stratify=y)


def _pre():
    return ColumnTransformer([("num", StandardScaler(), NUMERIC),
                              ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])


def build_models():
    return {
        "Logistic regression": Pipeline([("pre", _pre()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced"))]),
        "Decision tree": Pipeline([("pre", _pre()),
            ("clf", DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=SEED))]),
    }


def _row(name, y_true, y_pred):
    lab = lambda v: ["C" if x else "S" for x in v]
    e = evaluate(lab(y_true), lab(y_pred))
    return {"Model": name, "Accuracy": round(e["accuracy"], 4),
            "Recall (churn)": round(recall_score(y_true, y_pred), 4),
            "Precision (churn)": round(precision_score(y_true, y_pred, zero_division=0), 4),
            "Missed churners (FN)": e["missed_churners"],
            "Unneeded discounts (FP)": e["unneeded_discounts"]}


def compare(df):
    X_tr, X_te, y_tr, y_te = split(df)
    rows, cms, fitted = [], {}, {}
    # rule baselines (no training; thresholds adapted to dataset scale, see README)
    r1 = (X_te.numTechTickets > 0).astype(int)
    r2 = (X_te.tenure < 12).astype(int)
    # check_subscriber() exactly as in the original design, on the mapped columns; WATCH/RETAIN = Churn
    cs = X_te.apply(lambda r: check_subscriber(r.numTechTickets, r.tenure, r.numAdminTickets), axis=1)
    cs = cs.isin(["WATCH", "RETAIN"]).astype(int)
    for name, pred in [("check_subscriber() (WATCH/RETAIN = C)", cs),
                       ("Rule 1: tech tickets > 0", r1), ("Rule 2: tenure < 12", r2)]:
        rows.append(_row(name, y_te, pred)); cms[name] = confusion_matrix(y_te, pred)
    for name, est in build_models().items():
        model = ChurnModel(est).fit(X_tr, y_tr)
        pred = model.predict(X_te)
        row = _row(name, y_te, pred)
        row["ROC-AUC"] = round(roc_auc_score(y_te, model.predict_proba(X_te)), 4)
        rows.append(row); cms[name] = confusion_matrix(y_te, pred)
        fitted[name] = model
    return pd.DataFrame(rows), cms, fitted, (X_tr, X_te, y_tr, y_te)


def churn_report(df, model, test_index):
    proba = model.predict_proba(df[NUMERIC + CATEGORICAL])
    rep = df[["customerID", "tenure", "MonthlyCharges", "Contract", "numTechTickets",
              "numAdminTickets", "label"]].copy()
    rep["churn_probability"] = proba.round(4)
    rep["risk_band"] = pd.cut(proba, [-0.01, 0.4, 0.7, 1.0], labels=["Low", "Medium", "High"])
    rep["in_test_set"] = rep.index.isin(test_index)
    rep = rep.sort_values("churn_probability", ascending=False).reset_index(drop=True)
    rep.insert(0, "rank", rep.index + 1)
    return rep
