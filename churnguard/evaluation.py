"""Accuracy and the two business errors."""


def evaluate(actual, predicted, churn="C"):
    pairs = list(zip(actual, predicted))
    correct = sum(a == p for a, p in pairs)
    missed = sum(a == churn and p != churn for a, p in pairs)       # leave with no offer (FN)
    wasted = sum(a != churn and p == churn for a, p in pairs)       # loyal given discount (FP)
    return {"accuracy": correct / len(pairs), "correct": correct, "n": len(pairs),
            "missed_churners": missed, "unneeded_discounts": wasted}
