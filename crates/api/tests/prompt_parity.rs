//! Training and serving must ask the model exactly the same thing.
//!
//! `training/fixtures/prompt_parity.json` holds the questions, prompts and token
//! sequences this service builds. This test fails when the service or the
//! playbook moves away from it; `training/tests/test_playbook.py` fails when the
//! training code does. After an intended change, regenerate it and retrain:
//!
//! ```text
//! UPDATE_PROMPT_FIXTURE=1 cargo test -p clauseguard-runner --test prompt_parity
//! ```

use std::path::PathBuf;

use clauseguard_runner::{local::LocalInference, playbook::Playbook};
use laya::{Question, QuestionSet, SequenceBuilder};
use serde_json::{json, Value};

/// Invented clauses. The first carries text that looks like template
/// placeholders and the tokenizer's own mask token.
const CLAUSES: [(&str, &str); 4] = [
    (
        "en",
        "1. PAYMENT\nCustomer shall pay {clause} within 45 days; see {language_label} and <mask>.",
    ),
    (
        "hi",
        "ग्राहक प्रत्येक चालान का भुगतान पैंतालीस (45) दिनों के भीतर करेगा।",
    ),
    (
        "hi-en",
        "Customer har invoice ka payment forty-five (45) days ke andar karega.",
    ),
    ("en", "LONG"),
];

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Criteria are written as a list of pairs because their order reaches the model.
fn questions(set: &QuestionSet) -> Value {
    set.iter()
        .map(|(id, question)| match question {
            Question::Choice(choice) => json!({
                "id": id, "type": "choice", "instructions": choice.instructions(),
                "criteria": choice.options(),
            }),
            Question::Score(score) => json!({
                "id": id, "type": "score", "instructions": score.instructions(),
                "criteria": score.levels(),
            }),
            Question::Noul(noul) => json!({
                "id": id, "type": "noul", "instructions": noul.instructions(),
                "criteria": [noul.if_false(), noul.if_true()],
            }),
        })
        .collect()
}

/// FNV-1a over the ids, so the fixture stays readable without storing them.
fn digest(ids: &[u32]) -> String {
    let hash = ids.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, id| {
        (hash ^ u64::from(*id)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    format!("{hash:016x}")
}

fn sequences(model: &LocalInference, prompt: &str, set: &QuestionSet) -> Value {
    set.iter()
        .map(|(id, question)| {
            let (ids, markers) = SequenceBuilder::build(
                &model.tokenizer,
                &Value::String(prompt.to_string()),
                question,
                model.config.max_len,
                model.config.head_max_len,
                false,
            )
            .expect("sequence should build");
            json!({ "question": id, "tokens": ids.len(), "markers": markers, "ids": digest(&ids) })
        })
        .collect()
}

/// `model` is `None` when no checkpoint is present; the sequences are then null.
fn fixture(playbook: &Playbook, model: Option<&LocalInference>) -> Value {
    let types = playbook.build_type_questions().expect("type question");
    let rules = playbook.build_questions().expect("rule questions");
    let mut prompts = Vec::new();
    for (language, clause) in CLAUSES {
        // Longer than the model's window, so truncation is compared too.
        let long = clause == "LONG";
        let clause = if long {
            "Customer shall pay each invoice on time. ".repeat(200)
        } else {
            clause.to_string()
        };
        let mut push = |rule: Option<&str>, prompt: String, set: &QuestionSet| {
            prompts.push(json!({
                "language": language, "rule": rule, "clause": clause, "prompt": prompt,
                "sequences": model.map(|model| sequences(model, &prompt, set)),
            }));
        };
        let prompt = playbook.render_type_prompt(&clause, language);
        push(None, prompt.expect("type prompt"), &types);
        let shown = if long { 1 } else { playbook.rules.len() };
        for rule in &playbook.rules[..shown] {
            let prompt = playbook.render_prompt(rule, &clause, language);
            push(Some(&rule.id), prompt.expect("rule prompt"), &rules);
        }
    }
    json!({
        "type_questions": questions(&types),
        "rule_questions": questions(&rules),
        "prompts": prompts,
    })
}

#[test]
fn the_service_matches_the_training_fixture() {
    let playbook =
        Playbook::load(&root().join("playbooks/indic_legal.yaml")).expect("playbook should load");
    let path = root().join("training/fixtures/prompt_parity.json");
    // The tokenizer comes with the checkpoint, which is never in git.
    let model_dir = root().join("models/multilingual");
    let model = model_dir
        .join("tokenizer/tokenizer.json")
        .is_file()
        .then(|| LocalInference::load(&model_dir).expect("local checkpoint should load"));
    let built = fixture(&playbook, model.as_ref());

    if std::env::var_os("UPDATE_PROMPT_FIXTURE").is_some() {
        assert!(
            model.is_some(),
            "regenerating needs the tokenizer in models/multilingual"
        );
        let text = serde_json::to_string_pretty(&built).expect("fixture should serialize");
        std::fs::write(&path, text + "\n").expect("fixture should be written");
        return;
    }

    let mut saved: Value =
        serde_json::from_str(&std::fs::read_to_string(&path).expect("fixture should be readable"))
            .expect("fixture should be JSON");
    if model.is_none() {
        eprintln!("models/multilingual is absent; comparing text but not token ids");
        for prompt in saved["prompts"].as_array_mut().expect("prompts") {
            prompt["sequences"] = Value::Null;
        }
    }
    for key in ["type_questions", "rule_questions"] {
        assert_eq!(built[key], saved[key], "{key} changed; see the module docs");
    }
    let (built, saved) = (&built["prompts"], &saved["prompts"]);
    assert_eq!(
        built.as_array().map(Vec::len),
        saved.as_array().map(Vec::len),
        "the fixture covers a different set of prompts"
    );
    for (built, saved) in built
        .as_array()
        .into_iter()
        .flatten()
        .zip(saved.as_array().into_iter().flatten())
    {
        assert_eq!(built, saved, "a prompt changed; see the module docs");
    }
}
