import numpy as np
import pytest

from cgtrain import metrics


def test_wilson_interval_matches_a_known_value():
    result = metrics.rate(8, 10)
    assert (result["count"], result["total"]) == (8, 10)
    assert result["low"] == pytest.approx(0.4901, abs=1e-3)
    assert result["high"] == pytest.approx(0.9433, abs=1e-3)
    assert metrics.rate(0, 0)["rate"] is None


def test_macro_f1_skips_labels_the_data_never_contains():
    f1, per_label = metrics.macro_f1(["a", "a", "b"], ["a", "b", "b"], labels=["a", "b", "c"])
    assert f1 == pytest.approx(2 / 3)
    assert per_label["c"]["support"] == 0


def test_calibration_error():
    assert metrics.calibration_error([0.95] * 10, [1] * 5 + [0] * 5) == pytest.approx(0.45)
    assert metrics.calibration_error([1.0, 1.0], [1, 1]) == 0


def test_bootstrap_resamples_templates_not_rows():
    correct = [1] * 50 + [0] * 50
    by_row = metrics.bootstrap(lambda i: float(sum(correct[j] for j in i) / len(i)), range(100))
    by_template = metrics.bootstrap(lambda i: float(sum(correct[j] for j in i) / len(i)), ["x"] * 50 + ["y"] * 50)
    assert by_row["high"] - by_row["low"] < 0.25
    assert (by_template["low"], by_template["high"]) == (0.0, 1.0)


# The cases from the unit tests in crates/api/src/clause_type.rs.
@pytest.mark.parametrize(("probabilities", "expected"), [
    ({"liability": 0.08, "payment": 0.9, "other": 0.02}, ("covered", ["payment"])),
    ({"payment": 0.5, "liability": 0.42, "other": 0.08}, ("covered", ["payment", "liability"])),
    ({"payment": 0.3, "liability": 0.2, "other": 0.2}, ("uncertain", ["payment"])),
    ({"other": 0.95, "payment": 0.05}, ("not_covered", [])),
    ({"other": 0.6, "payment": 0.35}, ("covered", ["payment"])),
    ({}, ("uncertain", [])),
])
def test_routing_matches_the_rust_policy(probabilities, expected):
    assert metrics.route(probabilities, 0.25, 0.6) == expected


def test_routing_outcomes():
    assert metrics.routing_outcome("payment", "covered", ["liability"]) == "missed"
    assert metrics.routing_outcome("payment", "not_covered", []) == "missed"
    assert metrics.routing_outcome("payment", "uncertain", ["liability"]) == "flagged"
    assert metrics.routing_outcome("payment", "covered", ["payment", "liability"]) == "extra_rule"
    assert metrics.routing_outcome("other", "covered", ["liability"]) == "extra_rule"
    assert metrics.routing_outcome("other", "not_covered", []) == "right"
    both = ["payment", "liability"]
    assert metrics.routing_outcome(both, "covered", ["liability", "payment"]) == "right"
    assert metrics.routing_outcome(both, "covered", ["payment"]) == "missed"
    assert metrics.routing_outcome(both, "uncertain", ["payment"]) == "flagged"


@pytest.mark.parametrize(("status", "matched", "gold", "decision", "review", "expected"), [
    ("covered", ["payment"], "redline", "redline", False, "right"),
    ("covered", ["payment"], "accept", "accept", False, "right"),
    ("uncertain", ["payment"], "redline", "redline", False, "right"),
    ("covered", ["payment"], "redline", "accept", False, "silent_accept"),
    ("covered", ["payment"], "redline", "accept", True, "flagged"),
    ("uncertain", ["payment"], "redline", "accept", False, "flagged"),
    ("covered", ["payment"], "accept", "escalate", False, "flagged"),
    ("covered", ["payment"], "accept", "redline", False, "wrong_redline"),
    ("not_covered", [], "escalate", "escalate", True, "silent_miss"),
    ("not_covered", [], "accept", "accept", False, "not_checked"),
    ("covered", ["liability"], "escalate", "escalate", True, "unscored"),
    ("uncertain", ["liability"], "escalate", "accept", False, "flagged"),
])
def test_the_two_steps_together(status, matched, gold, decision, review, expected):
    assert metrics.end_to_end(status, matched, "payment", gold, decision, review) == expected
    assert expected in metrics.END_TO_END
