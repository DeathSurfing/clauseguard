"""Checks on the mapping and the built data. The build tests skip until
`python -m cgtrain.data` has run."""

import json
from collections import Counter

import pytest

from cgtrain import data as D
from cgtrain import playbook as P
from cgtrain import synthetic

PB = P.load()
MAPPING = D.load_mapping()
TYPES = {option["id"] for option in PB["clause_types"]["options"]}
TRANSFER = "distill/transfer.jsonl"
RULES = {rule["id"]: rule for rule in PB["rules"]}


@pytest.fixture(scope="module")
def built():
    if not (D.OUT / "manifest.json").is_file():
        pytest.skip("run `python -m cgtrain.data` first")
    files = {
        str(path.relative_to(D.OUT).as_posix()): [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]
        for path in D.OUT.glob("*/*.jsonl")
        if path.parent.name != "distill"
    }
    return json.loads((D.OUT / "manifest.json").read_text(encoding="utf-8")), files


# --- mapping ----------------------------------------------------------------


def entries():
    for issue, entry in MAPPING["issues"].items():
        for template in [None, *entry.get("templates", {})]:
            yield issue, D.label(MAPPING, issue, template)


def test_the_mapping_uses_real_types_and_rules():
    assert len(MAPPING["issues"]) == 61
    for issue, entry in entries():
        assert entry["clause_type"] in TYPES, issue
        assert entry["reason"], issue
        assert isinstance(entry["needs_lawyer_review"], bool), issue
        assert (entry["rule"] is None) == (entry["decision"] is None), issue
        if entry["rule"]:
            assert RULES[entry["rule"]]["clause_type"] == entry["clause_type"], issue


def test_decisions_follow_the_dataset_action():
    allowed = {
        "accept": {None, "accept"},
        "replace": {None, "redline", "escalate"},
        "negotiate": {None, "escalate"},
        "delete": {None, "redline", "escalate"},
        "add": {None},
    }
    for issue, entry in entries():
        assert entry["decision"] in allowed[entry["action"]], issue


def test_every_dataset_issue_is_mapped(built):
    path = D.download("redline", "redline/src/registry.py")
    issues = {i for i, _, _ in D.registry_templates(path.read_text(encoding="utf-8"))}
    assert issues == set(MAPPING["issues"])


# --- synthetic clauses ------------------------------------------------------


def test_synthetic_wordings_are_split_and_marked():
    clauses = synthetic.clauses(PB)
    assert clauses == synthetic.clauses(PB), "the same seed gives the same clauses"
    for clause in clauses:
        assert clause.source in {"synthetic", "playbook_fallback"}
        assert "{" not in clause.text
        assert clause.language in PB["supported_languages"]
        if clause.types:
            assert clause.rule is None and len(set(clause.types)) == 2
            assert set(clause.types) <= TYPES - {"other"}
        else:
            assert clause.rule in RULES
    for splits in [*synthetic.CELLS.values(), synthetic.MIXED]:
        assert set(splits) == {"train", "validation", "heldout"}
    train = [D.trigrams(c.text) for c in clauses if c.split != "heldout"]
    for clause in clauses:
        if clause.split == "heldout":
            grams = D.trigrams(clause.text)
            assert max(D.overlap(grams, other) for other in train) < D.NEAR_DUPLICATE, clause


# --- built files ------------------------------------------------------------


def text_of(row):
    return row["state"].split("): ", 1)[1] if row["task"] == "clause_type" else None


def test_files_match_the_manifest(built):
    manifest, files = built
    assert set(manifest["files"]) == {*files, TRANSFER}
    for name, info in manifest["files"].items():
        if name == TRANSFER:
            continue
        assert D.hashlib.sha256((D.OUT / name).read_bytes()).hexdigest() == info["sha256"], name
        assert len(files[name]) == info["rows"]
    assert manifest["playbook_version"] == PB["version"], "rebuild after a playbook change"


def test_rows_ask_the_playbook_questions(built):
    types, rules = P.type_questions(PB), P.rule_questions(PB)
    risks = PB["output_contract"]["risk"]["levels"]
    for name, rows in built[1].items():
        ids = Counter(row["id"] for row in rows)
        assert max(ids.values()) == 1, name
        for row in rows:
            assert "[No clause" not in row["state"] and "[The Agreement" not in row["state"]
            if row["task"] == "clause_type":
                assert row["questions"] == types and row["rule"] is None
                topics = row["clause_types"]
                assert topics[0] == row["clause_type"]
                if len(topics) == 1:
                    assert row["expected"] == {"clause_type": topics[0]} and "gold" not in row
                else:
                    shares = {topic: 0.5 for topic in topics}
                    assert row["gold"] == {"clause_type": {"probabilities": shares}}
                    assert "expected" not in row
                continue
            assert row["questions"] == rules
            rule, answer = RULES[row["rule"]], row["expected"]
            assert rule["clause_type"] == row["clause_type"]
            risk = rule["risk"][answer["decision"]]
            assert risks[answer["risk"]] == risk
            assert answer["review"] == (
                answer["decision"] == "escalate" or risk in ("high", "critical")
            )


def test_external_rows_teach_the_clause_type_only(built):
    for name, rows in built[1].items():
        for row in rows:
            if row["source"] in D.ARMS["core_cuad_alea_ledgar"]:
                assert row["task"] == "clause_type"
                arm = name.split("/")[0]
                assert arm == "eval" or row["source"] in D.ARMS[arm], name


def test_no_test_clause_leaks_into_training(built):
    files = built[1]
    grams = {
        name: [(row["id"], D.trigrams(text_of(row))) for row in rows if text_of(row)]
        for name, rows in files.items()
    }
    sealed = [x for name in grams if name.startswith("eval/") and name != "eval/val.jsonl" for x in grams[name]]
    for arm in D.ARMS:
        train, val = grams[f"{arm}/train.jsonl"], grams[f"{arm}/val.jsonl"]
        for left, right in ((train, sealed), (val, sealed), (train, val)):
            for left_id, a in left:
                for right_id, b in right:
                    assert D.overlap(a, b) < D.NEAR_DUPLICATE, (arm, left_id, right_id)


def test_the_benchmark_contract_stays_unseen(built):
    bench = D.benchmark_clauses()
    assert len(bench) == 40
    for arm in D.ARMS:
        for part in ("train", "val"):
            for row in built[1][f"{arm}/{part}.jsonl"]:
                if text_of(row):
                    grams = D.trigrams(text_of(row))
                    near = [c.id for c in bench if D.overlap(grams, c.grams) >= D.NEAR_DUPLICATE]
                    assert not near, (arm, row["id"], near)


def test_two_topic_clauses_reach_every_arm(built):
    files = built[1]
    ids = {}
    for name, rows in files.items():
        ids[name] = {row["id"] for row in rows if len(row["clause_types"]) == 2}
    for arm in D.ARMS:
        assert len(ids[f"{arm}/train.jsonl"]) >= 40
        assert ids[f"{arm}/train.jsonl"] == ids["core/train.jsonl"]
        assert ids[f"{arm}/val.jsonl"] == ids["eval/val.jsonl"]
    assert ids["eval/val.jsonl"] and ids["eval/heldout_synthetic.jsonl"]
    assert not ids["eval/test.jsonl"] and not ids["eval/external_type_test.jsonl"]


def test_laya_reads_two_topic_rows_as_an_even_split(built):
    train = pytest.importorskip("laya.train")
    question = train.to_internal("clause_type", P.type_questions(PB)["clause_type"])
    labels = list(question["crit"])
    seen = 0
    for row in built[1]["core/train.jsonl"]:
        if len(row["clause_types"]) == 2:
            target = train.target_from_gold(question, row["gold"]["clause_type"])
            assert {k: v for k, v in zip(labels, target) if v} == dict.fromkeys(
                row["clause_types"], 0.5
            )
            seen += 1
    assert seen


def test_dataset_splits_and_wordings_never_mix(built):
    files = built[1]
    split_of = {"train": set(), "val": set(), "test": set(), "heldout_synthetic": set()}
    for name, rows in files.items():
        part = name.split("/")[1].removesuffix(".jsonl")
        if part in split_of:
            split_of[part] |= {
                row["template"] for row in rows if row["source"] not in D.ARMS["core_cuad_alea_ledgar"]
            }
    parts = list(split_of.values())
    for i, a in enumerate(parts):
        for b in parts[i + 1 :]:
            assert not a & b


def test_every_rule_and_decision_has_training_rows(built):
    cells = {
        (row["rule"], row["expected"]["decision"])
        for row in built[1]["core/train.jsonl"]
        if row["task"] == "rule"
    }
    assert cells == {(rule, d) for rule in RULES for d in ("accept", "redline", "escalate")}


# --- transfer set -----------------------------------------------------------


@pytest.fixture(scope="module")
def transfer(built):
    raw = (D.OUT / TRANSFER).read_bytes()
    info = built[0]["files"][TRANSFER]
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    assert D.hashlib.sha256(raw).hexdigest() == info["sha256"] and len(rows) == info["rows"]
    return rows


def test_transfer_rows_carry_no_answers(built, transfer):
    types, rules = P.type_questions(PB), P.rule_questions(PB)
    tasks = Counter(row["task"] for row in transfer)
    assert tasks["clause_type"] == tasks["rule"] and 4_000 <= tasks["rule"] <= 6_000
    assert len({row["id"] for row in transfer}) == len(transfer)
    keys = set(built[1]["core/train.jsonl"][0]) - {"expected", "gold"}
    for row in transfer:
        assert set(row) == keys
        assert row["source"] != "ledgar"
        assert row["questions"] == (rules if row["rule"] else types)
        if row["rule"] and row["clause_type"] not in (None, "other"):
            assert RULES[row["rule"]]["clause_type"] in row["clause_types"]


def test_transfer_clauses_are_unseen_by_every_evaluation(built, transfer):
    held_out = [
        D.Clause("x", "", "", "", text_of(row), None, grams=D.trigrams(text_of(row)))
        for name, rows in built[1].items()
        if not name.endswith("train.jsonl")
        for row in rows
        if text_of(row)
    ]
    index = D.NearIndex([*held_out, *D.benchmark_clauses()])
    ours, kept = {"redline_clause", "redline_agreement", "synthetic", "playbook_fallback"}, D.NearIndex()
    clauses = [
        D.Clause(row["id"], row["source"], "", "", text_of(row), None, grams=D.trigrams(text_of(row)))
        for row in transfer
        if text_of(row)
    ]
    for clause in sorted(clauses, key=lambda c: c.source not in ours):
        assert not index.has(clause), clause.id
        assert clause.source in ours or not kept.has(clause), clause.id
        kept.add(clause)


def test_the_near_copy_index_agrees_with_a_full_comparison(built):
    rows = [row for row in built[1]["core/train.jsonl"] if text_of(row)][:150]
    clauses = [D.Clause("x", "", "", "", text_of(r), None, grams=D.trigrams(text_of(r))) for r in rows]
    for i, clause in enumerate(clauses):
        others = clauses[:i]
        full = any(D.overlap(clause.grams, o.grams) >= D.NEAR_DUPLICATE for o in others)
        assert D.NearIndex(others).has(clause) == full
