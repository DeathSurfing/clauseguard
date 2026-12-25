//! The clause-type step, end to end through the audit.

use std::{path::PathBuf, sync::Arc, time::Instant};

use clauseguard_runner::{
    audit::{run, run_with_observer, AuditPhase, AuditProgress, AuditRequest, AuditResponse},
    clause_type::ClauseTypeStatus,
    config::{Config, InferenceBackend},
    documents::DocumentStore,
    inference::{FakeInference, Inference, InferenceError, ModelAnswer},
    jobs::JobStore,
    local::LocalBatchStore,
    playbook::Playbook,
    state::AppState,
};
use laya::QuestionSet;

const PAYMENT: &str = "Customer shall pay each undisputed invoice within ninety days of receipt.";
const MIXED: &str = "Late payment bears interest, and Supplier's liability is unlimited.";
const UNCERTAIN: &str = "The ambiguous arrangement continues as agreed.";
const NOT_COVERED: &str = "This Agreement may be executed in counterparts.";

fn state_with(inference: Arc<dyn Inference>) -> AppState {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../playbooks/indic_legal.yaml");
    let mut playbook = Playbook::load(&path).expect("project playbook should be valid");
    // Retuning the shipped thresholds must not change what these tests mean.
    playbook.clause_types.run_threshold = 0.25;
    playbook.clause_types.min_confidence = 0.6;
    AppState {
        inference: Some(inference),
        questions: Arc::new(playbook.build_questions().expect("questions should build")),
        type_questions: Arc::new(
            playbook
                .build_type_questions()
                .expect("type question should build"),
        ),
        playbook: Arc::new(playbook),
        config: Arc::new(Config {
            bind_addr: "127.0.0.1:0".parse().expect("valid socket address"),
            inference_backend: InferenceBackend::Fake,
            model_dir: PathBuf::from("/nonexistent/model"),
            model_label: "fake-inference".to_string(),
            model_checkpoint: "multilingual".to_string(),
            playbook_path: path,
            model_required: false,
            device: "cpu".to_string(),
            engine_threads: None,
            max_clauses: 200,
            max_clause_chars: 12_000,
            max_body_bytes: 5 * 1024 * 1024,
            max_upload_bytes: 25 * 1024 * 1024,
            pdfium_library_path: None,
        }),
        documents: Arc::new(DocumentStore::new()),
        jobs: Arc::new(JobStore::new()),
        local: None,
        local_batches: Arc::new(LocalBatchStore::new()),
        pdfium: None,
        model_error: None,
        started: Instant::now(),
    }
}

fn state() -> AppState {
    state_with(Arc::new(FakeInference::new()))
}

fn request(clauses: &[&str], rules: Option<&[&str]>) -> AuditRequest {
    AuditRequest {
        text: None,
        clauses: Some(clauses.iter().map(|clause| clause.to_string()).collect()),
        language: Some("en".to_string()),
        rules: rules.map(|ids| ids.iter().map(|id| id.to_string()).collect()),
    }
}

fn audit(clauses: &[&str]) -> AuditResponse {
    run(&state(), request(clauses, None)).expect("audit should succeed")
}

fn rule_ids(response: &AuditResponse, clause: usize) -> Vec<&str> {
    response.clauses[clause]
        .findings
        .iter()
        .map(|finding| finding.rule_id.as_str())
        .collect()
}

/// The real classifier with every rule answering `redline`, so a rule that
/// runs on the wrong clause always leaves wrong wording behind.
struct AlwaysRedline(FakeInference);

impl Inference for AlwaysRedline {
    fn classify(
        &self,
        prompt: &str,
        questions: &QuestionSet,
        clause: &str,
    ) -> Result<Vec<(String, f64)>, InferenceError> {
        self.0.classify(prompt, questions, clause)
    }

    fn predict(&self, _: &str, _: &QuestionSet, _: &str) -> Result<ModelAnswer, InferenceError> {
        Ok(answer("redline"))
    }

    fn model_name(&self) -> &str {
        "always-redline"
    }
}

/// Every rule answers `accept` with no review: the case where an uncertain
/// clause could slip through.
struct AlwaysAccept(Vec<(String, f64)>);

impl Inference for AlwaysAccept {
    fn classify(
        &self,
        _: &str,
        _: &QuestionSet,
        _: &str,
    ) -> Result<Vec<(String, f64)>, InferenceError> {
        Ok(self.0.clone())
    }

    fn predict(&self, _: &str, _: &QuestionSet, _: &str) -> Result<ModelAnswer, InferenceError> {
        Ok(answer("accept"))
    }

    fn model_name(&self) -> &str {
        "always-accept"
    }
}

fn answer(decision: &str) -> ModelAnswer {
    ModelAnswer {
        decision: decision.to_string(),
        risk: "low".to_string(),
        risk_score: 0.0,
        review: false,
        review_probability: 0.0,
        confidence: 0.9,
        action_probability: 0.9,
    }
}

#[test]
fn a_payment_clause_never_gets_a_liability_redline() {
    let state = state_with(Arc::new(AlwaysRedline(FakeInference::new())));
    let response = run(&state, request(&[PAYMENT], None)).expect("audit should succeed");
    let payment = state.playbook.rule("payment").expect("payment rule");

    assert_eq!(rule_ids(&response, 0), ["payment"]);
    assert_eq!(response.redlines.len(), 1);
    assert_eq!(response.redlines[0].replacement, payment.fallback["en"]);
}

#[test]
fn a_mixed_clause_runs_both_rules() {
    let response = audit(&[MIXED]);
    assert_eq!(rule_ids(&response, 0), ["liability_cap", "payment"]);
    let typing = response.clauses[0].clause_type.as_ref().expect("a type");
    assert_eq!(typing.status, ClauseTypeStatus::Covered);
    assert_eq!(typing.matched.len(), 2);
    assert!(!typing.requires_review);
}

#[test]
fn an_uncertain_clause_is_flagged_and_never_silently_accepted() {
    let response = audit(&[UNCERTAIN]);
    let typing = response.clauses[0].clause_type.as_ref().expect("a type");
    assert_eq!(typing.status, ClauseTypeStatus::Uncertain);
    assert!(response.clauses[0].requires_review);
    assert_eq!(response.summary.uncertain, 1);
    assert_eq!(response.summary.clauses_requiring_review, 1);
    assert_eq!(response.summary.accept, 0);

    // One plausible type passes the threshold and its rule says accept. The
    // clause must stay flagged.
    let backend = AlwaysAccept(vec![
        ("payment".to_string(), 0.4),
        ("liability".to_string(), 0.2),
        ("other".to_string(), 0.2),
    ]);
    let response = run(&state_with(Arc::new(backend)), request(&[PAYMENT], None))
        .expect("audit should succeed");
    assert_eq!(response.clauses[0].findings[0].decision, "accept");
    assert!(response.clauses[0].requires_review);
    assert_eq!(response.summary.clauses_requiring_review, 1);
}

#[test]
fn a_clause_outside_the_playbook_is_reported_as_not_covered() {
    let response = audit(&[NOT_COVERED]);
    let typing = response.clauses[0].clause_type.as_ref().expect("a type");
    assert_eq!(typing.status, ClauseTypeStatus::NotCovered);
    assert_eq!(typing.id, "other");
    assert!(response.clauses[0].findings.is_empty());
    assert_eq!(response.summary.not_covered, 1);
    assert_eq!(response.summary.accept, 0);
    assert_eq!(response.summary.highest_risk, None);
}

#[test]
fn named_rules_run_on_every_clause_without_a_type() {
    let named = ["indemnity", "termination"];
    let response = run(
        &state(),
        request(&[PAYMENT, UNCERTAIN, NOT_COVERED], Some(&named)),
    )
    .expect("audit should succeed");
    for clause in 0..3 {
        assert_eq!(rule_ids(&response, clause), named);
        assert!(response.clauses[clause].clause_type.is_none());
    }
    assert_eq!(response.summary.model_calls, 6);
}

#[test]
fn progress_never_goes_back_and_ends_on_the_exact_total() {
    let clauses = [PAYMENT, MIXED, UNCERTAIN, NOT_COVERED];
    let mut seen: Vec<AuditProgress> = Vec::new();
    let response = run_with_observer(&state(), request(&clauses, None), &mut |progress| {
        seen.push(progress);
        true
    })
    .expect("audit should succeed");

    // Four types, then one payment rule and two for the mixed clause.
    assert_eq!(response.summary.model_calls, 7);
    assert_eq!(seen.len(), 7, "one checkpoint before each model call");
    for (index, progress) in seen.iter().enumerate() {
        assert_eq!(progress.done, index);
        assert!(progress.done < progress.total);
    }
    let (types, rules) = seen.split_at(4);
    assert!(types.iter().all(|p| p.phase == AuditPhase::Classify));
    assert!(rules
        .iter()
        .all(|p| p.phase == AuditPhase::Rules && p.total == 7));
}

#[test]
fn cancelling_stops_either_step() {
    let clauses = [PAYMENT, MIXED];
    for stop_after in [1, 3] {
        let mut calls = 0;
        let error = run_with_observer(&state(), request(&clauses, None), &mut |_| {
            calls += 1;
            calls <= stop_after
        })
        .expect_err("a cancelled audit returns no result");
        assert!(error.is_cancelled());
        assert_eq!(calls, stop_after + 1);
    }
}
