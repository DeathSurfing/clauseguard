"""Metrics with raw counts and intervals. Plain numpy, no model code."""

import numpy as np

DECISIONS = ("accept", "redline", "escalate")


def rate(hits, total, z=1.959964):
    """A proportion with its counts and 95% Wilson interval."""
    if total == 0:
        return {"count": 0, "total": 0, "rate": None, "low": None, "high": None}
    p = hits / total
    scale = 1 + z * z / total
    middle = (p + z * z / (2 * total)) / scale
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return {"count": int(hits), "total": int(total), "rate": p,
            "low": float(max(0.0, middle - half)), "high": float(min(1.0, middle + half))}


def macro_f1(gold, predicted, labels=None):
    """Mean F1 over the labels that occur in `gold`, plus F1 and support per label.

    A label the data never contains has no F1, so it is left out of the mean and
    must be reported as untested.
    """
    labels = sorted(set(gold)) if labels is None else list(labels)
    per_label = {}
    for label in labels:
        true = sum(g == label and p == label for g, p in zip(gold, predicted))
        support = sum(g == label for g in gold)
        guessed = sum(p == label for p in predicted)
        f1 = 2 * true / (support + guessed) if support + guessed else 0.0
        per_label[label] = {"f1": f1, "support": support, "predicted": guessed, "correct": true}
    seen = [entry["f1"] for entry in per_label.values() if entry["support"]]
    return (float(np.mean(seen)) if seen else None), per_label


def confusion(gold, predicted, labels):
    table = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, predicted):
        table[g][p] += 1
    return table


def calibration_error(confidence, correct, bins=10):
    """Expected calibration error over equal-width bins."""
    confidence, correct = np.asarray(confidence, float), np.asarray(correct, float)
    if not len(confidence):
        return None
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(abs(confidence[index == b].mean() - correct[index == b].mean()) * (index == b).mean()
                     for b in range(bins) if (index == b).any()))


def bootstrap(statistic, clusters, resamples=1000, seed=0):
    """95% interval of `statistic(indices)`, resampling whole clusters.

    Rows written from the same template are near copies, so resampling rows one
    by one would make the interval far too narrow.
    """
    groups = {}
    for index, cluster in enumerate(clusters):
        groups.setdefault(cluster, []).append(index)
    groups = [np.array(members) for members in groups.values()]
    if len(groups) < 2:
        return {"low": None, "high": None, "clusters": len(groups)}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(resamples):
        picked = rng.integers(0, len(groups), len(groups))
        value = statistic(np.concatenate([groups[i] for i in picked]))
        if value is not None:
            values.append(value)
    if not values:
        return {"low": None, "high": None, "clusters": len(groups)}
    low, high = np.percentile(values, [2.5, 97.5])
    return {"low": float(low), "high": float(high), "clusters": len(groups)}


def route(probabilities, run_threshold, min_confidence, other="other"):
    """The policy in `crates/api/src/clause_type.rs`: `(status, matched types)`."""
    ranked = sorted(probabilities.items(), key=lambda entry: -entry[1])
    selected = [(name, p) for name, p in ranked if p >= run_threshold]
    matched = [name for name, _ in selected if name != other]
    if not sum(p for _, p in selected) >= min_confidence:
        return "uncertain", matched
    return ("covered" if matched else "not_covered"), matched


def routing_outcome(gold, status, matched, other="other"):
    """What routing did to a clause whose true types are `gold` (a name or a list).

    - `missed`: a right rule did not run and nobody was told. The worst case.
    - `flagged`: a lawyer is asked to read it.
    - `extra_rule`: the right outcome, plus a rule for some other type.
    - `right`: exactly the right rule, or correctly reported as not covered.
    """
    if status == "uncertain":
        return "flagged"
    wanted = {gold} if isinstance(gold, str) else set(gold)
    wanted.discard(other)
    if not wanted <= set(matched):
        return "missed"
    return "extra_rule" if set(matched) - wanted else "right"


ROUTING_OUTCOMES = ("right", "extra_rule", "flagged", "missed")


def end_to_end(status, matched, clause_type, gold, decision, review):
    """Where the full flow (find the type, then run its rule) leaves a clause whose
    own rule should answer `gold`. `decision` and `review` are the model's answers to
    that rule. As in `crates/api/src/audit.rs`, a clause is flagged when its type is
    uncertain, when the rule escalates, or when the review answer is yes.
    """
    flagged = status == "uncertain"
    if clause_type not in matched:
        if flagged:
            return "flagged"
        if matched:
            return "unscored"  # only rules for other types ran, and those were never asked
        return "not_checked" if gold == "accept" else "silent_miss"
    if decision == gold:
        return "right"
    if flagged or decision == "escalate" or review:
        return "flagged"
    return "silent_accept" if decision == "accept" else "wrong_redline"


END_TO_END = ("right", "flagged", "silent_accept", "silent_miss", "wrong_redline", "not_checked", "unscored")
