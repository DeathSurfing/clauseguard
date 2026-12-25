import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import numpy as np  # noqa: E402

from cgtrain import calibrate, train  # noqa: E402
from laya.train import TrainConfig, optimizer_updates  # noqa: E402


@pytest.mark.parametrize("questions", [300, 1500, 6000, 40_000])
def test_small_data_gets_enough_updates_without_more_epochs(questions):
    grad_accum = train.plan_grad_accum(questions, 4)
    updates = optimizer_updates(questions, 8, grad_accum, 4)
    assert updates >= train.REFERENCE_UPDATES or grad_accum == 1
    assert grad_accum == 8 or optimizer_updates(questions, 8, grad_accum * 2, 4) < train.REFERENCE_UPDATES


def test_every_deviation_is_recorded():
    assert train.deviations(TrainConfig()) == {}
    assert train.deviations(TrainConfig(grad_accum=2)) == {"grad_accum": {"laya_default": 8, "used": 2}}


def test_the_documented_settings_are_layas_defaults():
    config = TrainConfig()
    assert (config.epochs, config.encoder_lr, config.head_lr, config.micro_batch) == (4, 2.5e-5, 1e-4, 8)


def answer(question, options, gold, logits, source="s", qtype=0):
    return {"question": question, "options": options, "gold": gold, "logits": logits, "source": source,
            "qtype": qtype, "id": 0, "clause_types": [gold], "target": [float(name == gold) for name in options]}


def test_collapse_is_detected():
    flat = [answer("clause_type", ["a", "b"], "a", [0.0, 0.0])] * 20
    sharp = [answer("clause_type", ["a", "b"], "a", [4.0, 0.0])] * 20
    assert train.collapse(flat)
    assert not train.collapse(sharp)


def test_overconfident_answers_get_a_higher_temperature():
    rng = np.random.default_rng(0)
    rows = [answer("decision", ["x", "y", "z"], "xyz"[i % 3], list(np.eye(3)[i % 3 if rng.random() < 0.6 else 0] * 9))
            for i in range(90)]
    _, buckets, counts = calibrate.fit_temperatures(rows)
    assert buckets["choice:3-5"] > 2
    assert counts == {"choice:3-5": 90}


def test_thresholds_avoid_clauses_nobody_is_told_about():
    """The shipped thresholds call this payment clause "not covered". Tuning must
    find a pair that runs its rule or flags it."""
    names = ["payment", "liability", "other"]
    sure = answer("clause_type", names, "payment", [5.0, 0.0, 0.0])
    unsure = answer("clause_type", names, "payment", list(np.log([0.2, 0.2, 0.6])))
    result = calibrate.tune_thresholds([sure, unsure] * 10, {})
    assert result["with_shipped"]["outcomes"]["missed"] == 10
    assert result["outcomes"]["missed"] == 0


def test_model_selection_gives_every_source_the_same_weight():
    small = [answer("clause_type", ["a", "b"], "a", [-3.0, 3.0], "indian")]
    large = [answer("clause_type", ["a", "b"], "a", [3.0, -3.0], "outside")] * 500
    loss, groups = calibrate.macro_loss(small + large, fit=False)
    assert loss == pytest.approx(np.mean(list(groups.values())))
    assert loss > 2.5
