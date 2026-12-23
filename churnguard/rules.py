"""check_subscriber() exactly as given in the design brief, plus the two rule baselines."""


def check_subscriber(call_drops, tenure_months, complaints):
    if call_drops < 0 or call_drops > 500:
        return "INVALID"
    score = 0
    if call_drops > 20:
        score += 2
    elif call_drops > 12:
        score += 1
    if tenure_months < 12:
        score += 1
    if complaints > 2:
        score += 1
    if score >= 3:
        return "RETAIN"
    elif score == 2:
        return "WATCH"
    else:
        return "NORMAL"


def count_results(records):
    """records: iterable of (call_drops, tenure, complaints). Returns counts dict."""
    counts = {}
    for r in records:
        result = check_subscriber(*r)
        counts[result] = counts.get(result, 0) + 1
    return counts


def rule1(call_drops, threshold=20):
    """Rule 1: Churn if dropped calls per month > threshold."""
    return "C" if call_drops > threshold else "S"


def rule2(tenure_months, threshold=12):
    """Rule 2: Churn if months with the operator < threshold."""
    return "C" if tenure_months < threshold else "S"
