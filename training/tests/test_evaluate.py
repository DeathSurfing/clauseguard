"""The report: which rows are counted where, and what is kept. No model is loaded."""

import json

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from cgtrain import evaluate, playbook  # noqa: E402

PLAIN = {"temperature": [1, 1, 1], "temperature_by_options": {}}
PAIRS = {"shipped": (0.25, 0.6), "tuned": (0.25, 0.95)}
TYPES = ["payment", "liability", "other"]
DECISIONS = ["accept", "redline", "escalate"]


def answer(row, question, options, p, gold, **extra):
    """A raw answer as `predict.records` gives it. `gold` lists every right option."""
    return {"id": row, "question": question, "qtype": {"review": 2}.get(question, 0), "options": options,
            "logits": [float(np.log(x)) for x in p], "target": [float(o in gold) / len(gold) for o in options],
            "gold": gold[0] if len(gold) == 1 else None,
            "clause_types": gold if question == "clause_type" else ["payment"],
            "source": "s", "template": row.split(":")[0], "language": "en", "rule": None, "clause_type": "payment",
            "needs_lawyer_review": False, "state": "the clause itself", **extra}


def clause(name, types, decision, gold, review="false"):
    """The type row and the rule row of one payment clause."""
    sharp = [0.9 if o == decision else 0.05 for o in DECISIONS]
    reviewed = [0.9, 0.1] if review == "false" else [0.1, 0.9]
    return [answer(f"{name}:type", "clause_type", TYPES, types, ["payment"]),
            answer(f"{name}:payment", "decision", DECISIONS, sharp, [gold]),
            answer(f"{name}:payment", "review", ["false", "true"], reviewed, [review])]


def test_the_test_split_is_claimed_once(tmp_path):
    (tmp_path / "test.jsonl").write_text("{}\n")
    evaluate.claim_final(tmp_path, tmp_path / "reports", ["base"])
    with pytest.raises(SystemExit):
        evaluate.claim_final(tmp_path, tmp_path / "reports", ["base"])
    evaluate.claim_final(tmp_path, tmp_path / "reports", ["base"], reason="fixed a bug in the report")
    log = (tmp_path / "reports" / evaluate.READ_LOG).read_text().splitlines()
    assert [json.loads(line)["reason"] for line in log] == ["final evaluation", "fixed a bug in the report"]


def test_the_shipped_thresholds_come_from_the_playbook():
    types = playbook.load()["clause_types"]
    assert evaluate.shipped_thresholds() == (types["run_threshold"], types["min_confidence"])


def test_decision_counts():
    rows = [{"id": i, "gold": gold, "predicted": predicted, "correct": gold == predicted, "confidence": 0.9,
             "raw_confidence": 0.9, "cluster": f"t{i}"}
            for i, (gold, predicted) in enumerate([("redline", "accept"), ("escalate", "accept"),
                                                   ("escalate", "redline"), ("accept", "accept")], 1)]
    result = evaluate.decision_metrics(rows, {1: "true", 2: "false"})
    assert (result["problem_clauses_accepted"]["count"], result["problem_clauses_accepted"]["total"]) == (2, 3)
    assert result["problem_clauses_accepted_without_review_flag"]["count"] == 1
    assert (result["false_redlines"]["count"], result["false_redlines"]["total"]) == (1, 3)
    assert result["confusion"]["escalate"] == {"accept": 1, "redline": 1, "escalate": 0}


def test_two_topic_clauses_are_reported_apart_and_at_both_pairs():
    both = ["payment", "liability"]
    entries = evaluate.add_answers([
        answer("1:type", "clause_type", TYPES, [0.6, 0.3, 0.1], both),
        answer("2:type", "clause_type", TYPES, [0.9, 0.05, 0.05], both),
        answer("3:type", "clause_type", TYPES, [0.5, 0.25, 0.25], both),
        answer("4:type", "clause_type", TYPES, [0.9, 0.05, 0.05], ["payment"])], PLAIN, PAIRS)
    result = evaluate.summarise(entries)

    def counts(pair):
        return {name: entry["count"] for name, entry in result["two_topics"]["routing"][pair].items()}

    assert counts("shipped") == {"all_ran": 2, "some_ran": 1, "none_ran": 0, "flagged": 0}
    assert counts("tuned") == {"all_ran": 1, "some_ran": 0, "none_ran": 0, "flagged": 2}
    assert result["clause_type"]["rows"] == 1
    assert result["clause_type"]["routing"]["shipped"]["right"]["count"] == 1
    assert result["clause_type"]["routing"]["tuned"]["flagged"]["count"] == 1


def test_a_clause_is_followed_through_both_steps():
    entries = evaluate.add_answers([
        *clause("fine", [0.98, 0.01, 0.01], "redline", "redline"),
        *clause("accepted", [0.9, 0.05, 0.05], "accept", "redline"),
        *clause("reviewed", [0.98, 0.01, 0.01], "accept", "redline", review="true"),
        *clause("uncovered", [0.01, 0.01, 0.98], "redline", "redline"),
        *clause("wrong-rule", [0.01, 0.98, 0.01], "redline", "redline"),
        answer("alone:payment", "decision", DECISIONS, [0.9, 0.05, 0.05], ["accept"])], PLAIN, PAIRS)
    result = evaluate.summarise(entries)["end_to_end"]
    assert (result["clauses"], result["without_a_type_answer"]) == (5, 1)
    shipped, tuned = result["pairs"]["shipped"], result["pairs"]["tuned"]
    assert {k: shipped[k]["count"] for k in ("right", "flagged", "silent_accept", "silent_miss", "unscored")} == {
        "right": 1, "flagged": 1, "silent_accept": 1, "silent_miss": 1, "unscored": 1}
    assert shipped["problems_nobody_was_told_about"]["count"] == 2
    assert shipped["unscored_ids"] == ["wrong-rule:payment"]
    # The stricter pair flags the clause that was accepted in silence.
    assert (tuned["silent_accept"]["count"], tuned["flagged"]["count"]) == (0, 2)


@pytest.fixture()
def fake_model(tmp_path, monkeypatch):
    """Two models whose answers are fixed, so the command runs without weights."""
    rows = [*clause("a", [0.9, 0.05, 0.05], "accept", "redline"), *clause("b", [0.98, 0.01, 0.01], "accept", "accept")]
    data = tmp_path / "eval"
    data.mkdir()
    for split in ("val", "test"):
        (data / f"{split}.jsonl").write_text("".join(
            json.dumps({"id": r["id"], "source": "s", "template": r["template"]}) + "\n" for r in rows))
    monkeypatch.setattr(evaluate, "settings", lambda *_: (PLAIN, PAIRS))
    monkeypatch.setattr(evaluate, "predict_rows", lambda *_: (rows, {}))
    return data, tmp_path / "out"


def run(monkeypatch, data, out, *extra):
    monkeypatch.setattr("sys.argv", ["evaluate", "--models", "one", "two", "--eval-dir", str(data),
                                     "--out", str(out), *extra])
    evaluate.main()


def test_every_answer_is_kept_without_the_clause(fake_model, monkeypatch):
    data, out = fake_model
    run(monkeypatch, data, out)
    text = (out / "validation-answers.jsonl").read_text(encoding="utf-8")
    kept = [json.loads(line) for line in text.splitlines()]
    assert len(kept) == 12 and {k["model"] for k in kept} == {"one", "two"}
    assert "the clause itself" not in text
    first = kept[0]
    assert set(first["routes"]) == {"shipped", "tuned"}
    assert first["options"] == TYPES and len(first["logits"]) == 3 and first["gold"] == "payment"
    assert first["probabilities"]["payment"] == pytest.approx(0.9)
    # The report can be made again from the saved answers alone.
    report = json.loads((out / "validation.json").read_text(encoding="utf-8"))
    again = evaluate.summarise([k for k in kept if k["model"] == "one"])
    assert json.loads(json.dumps(again)) == {k: report["splits"]["val"]["models"]["one"][k] for k in again}
    page = (out / "validation.md").read_text(encoding="utf-8")
    assert "Both steps together" in page and "| Right rule skipped, nobody told | tuned |" in page


def test_a_second_final_read_keeps_the_first_answers(fake_model, monkeypatch):
    data, out = fake_model
    run(monkeypatch, data, out, "--final")
    first = (out / "final-answers.jsonl").read_bytes()
    with pytest.raises(SystemExit):
        run(monkeypatch, data, out, "--final")
    run(monkeypatch, data, out, "--final", "--reread", "a reason")
    assert (out / "final-answers.jsonl").read_bytes() == first
    assert (out / "final-2-answers.jsonl").is_file()


def test_a_calibration_copied_from_another_model_is_not_used(tmp_path, monkeypatch):
    folder, val = tmp_path / "export", tmp_path / "val.jsonl"
    (folder / "tokenizer").mkdir(parents=True)
    (folder / "tokenizer" / "tokenizer.json").write_text("{}")
    (folder / "rl_agent_config.json").write_text(json.dumps({"temperature": [9, 9, 9], "max_len": 512}))
    (folder / "model.onnx").write_bytes(b"graph")
    (folder / "model.onnx.data").write_bytes(b"weights")
    # What `shrink vocab` leaves behind: the calibration of the model it trimmed.
    (folder / "calibration.json").write_text(json.dumps({"temperature": [9, 9, 9], "fitted_for": "another model"}))
    val.write_text("{}\n")
    calls = []

    def calibrate(name, *_):
        calls.append(name)
        return {"temperature": [1, 1, 1], "temperature_by_options": {}, "routing": None}

    monkeypatch.setattr(evaluate, "calibrate", calibrate)
    assert evaluate.settings(str(folder), val, "cpu")[0]["temperature"] == [1, 1, 1]
    evaluate.settings(str(folder), val, "cpu")
    assert len(calls) == 1
    (folder / "model.onnx.data").write_bytes(b"int8 weights")
    evaluate.settings(str(folder), val, "cpu")
    assert len(calls) == 2
    with pytest.raises(SystemExit):
        evaluate.settings(f"{folder}@2", val, "cpu")
