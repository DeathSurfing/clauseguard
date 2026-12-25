"""The training side of the prompt parity check. See crates/api/tests/prompt_parity.rs."""

import json

import pytest

from cgtrain import playbook as P

FIXTURE = json.loads(
    (P.REPO / "training" / "fixtures" / "prompt_parity.json").read_text(encoding="utf-8")
)
MODEL = P.REPO / "models" / "multilingual"
PB = P.load()


def as_fixture(questions):
    out = []
    for qid, q in questions.items():
        criteria = q.get("criteria")
        if q["type"] == "choice":
            criteria = [list(pair) for pair in criteria.items()]
        elif q["type"] == "noul":
            criteria = criteria or [None, None]
        out.append(
            {"id": qid, "type": q["type"], "instructions": q["instructions"], "criteria": criteria}
        )
    return out


def render(case):
    if case["rule"] is None:
        return P.render_type_prompt(PB, case["clause"], case["language"])
    return P.render_prompt(PB, case["rule"], case["clause"], case["language"])


def test_questions_match_the_service():
    assert as_fixture(P.type_questions(PB)) == FIXTURE["type_questions"]
    assert as_fixture(P.rule_questions(PB)) == FIXTURE["rule_questions"]


def test_every_prompt_matches_the_service():
    cases = FIXTURE["prompts"]
    covered = {(case["language"], case["rule"]) for case in cases}
    rules = [None] + [rule["id"] for rule in PB["rules"]]
    assert covered == {(lang, r) for lang in PB["supported_languages"] for r in rules}
    for case in cases:
        assert render(case) == case["prompt"]


def test_token_ids_match_the_service():
    """What the model receives, built by Laya's Python training code."""
    train = pytest.importorskip("laya.train")
    common = pytest.importorskip("laya.common")
    if not (MODEL / "tokenizer" / "tokenizer.json").is_file():
        pytest.skip("models/multilingual is absent")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL / "tokenizer"))
    cfg = json.loads((MODEL / "rl_agent_config.json").read_text(encoding="utf-8"))
    truncated = 0
    for case in FIXTURE["prompts"]:
        questions = P.type_questions(PB) if case["rule"] is None else P.rule_questions(PB)
        built = []
        for qid, question in questions.items():
            ids, markers = common.build_sequence(
                tok,
                render(case),
                train.to_internal(qid, question),
                max_len=cfg["max_len"],
                head_max_len=cfg["head_max_len"],
            )
            digest = 0xCBF29CE484222325
            for token in ids:
                digest = ((digest ^ token) * 0x100000001B3) % 2**64
            truncated += len(ids) == cfg["max_len"]
            built.append(
                {"question": qid, "tokens": len(ids), "markers": markers, "ids": f"{digest:016x}"}
            )
        assert built == case["sequences"], (case["language"], case["rule"])
    assert truncated, "no prompt is long enough to compare truncation"
