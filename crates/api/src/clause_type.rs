//! Turns clause-type probabilities into the rules a clause is checked against.
//!
//! Both inference paths call [`route`], so the server and the browser cannot
//! disagree about which rules run or which clauses need a lawyer.

use serde::{Deserialize, Serialize};

use crate::playbook::{Playbook, Rule};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClauseTypeStatus {
    /// At least one playbook rule applies.
    Covered,
    /// The clause is about something no playbook rule covers.
    NotCovered,
    /// The model could not settle on a type; a lawyer must read the clause.
    Uncertain,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypeMatch {
    pub id: String,
    pub title: String,
    pub probability: f64,
}

/// What the clause-type step decided about one clause.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClauseTyping {
    pub status: ClauseTypeStatus,
    /// The most likely type.
    pub id: String,
    pub title: String,
    /// Probability of `id`. This is model confidence, not accuracy.
    pub confidence: f64,
    /// Covered types whose rules ran, most likely first.
    pub matched: Vec<TypeMatch>,
    pub requires_review: bool,
}

/// Apply the playbook policy to one probability per clause type.
///
/// A type the playbook does not define is ignored, which lowers the selected
/// total and so pushes the clause towards `Uncertain`, never towards accepted.
pub fn route(playbook: &Playbook, probabilities: &[(String, f64)]) -> ClauseTyping {
    let policy = &playbook.clause_types;
    let mut ranked: Vec<TypeMatch> = probabilities
        .iter()
        .filter_map(|(id, probability)| {
            playbook.clause_type(id).map(|option| TypeMatch {
                id: option.id.clone(),
                title: option.title.clone(),
                probability: *probability,
            })
        })
        .collect();
    // The sort is stable, so ties keep playbook order on both paths.
    ranked.sort_by(|a, b| b.probability.total_cmp(&a.probability));

    let selected: Vec<TypeMatch> = ranked
        .iter()
        .filter(|entry| entry.probability >= policy.run_threshold)
        .cloned()
        .collect();
    let total: f64 = selected.iter().map(|entry| entry.probability).sum();
    let matched: Vec<TypeMatch> = selected
        .into_iter()
        .filter(|entry| entry.id != policy.other)
        .collect();

    // A NaN total must not read as certain, so test for "enough" and negate.
    let certain = total >= policy.min_confidence;
    let status = if !certain {
        ClauseTypeStatus::Uncertain
    } else if matched.is_empty() {
        ClauseTypeStatus::NotCovered
    } else {
        ClauseTypeStatus::Covered
    };
    let (id, title, confidence) = ranked
        .into_iter()
        .next()
        .map(|top| (top.id, top.title, top.probability))
        .unwrap_or_default();

    ClauseTyping {
        status,
        id,
        title,
        confidence,
        matched,
        requires_review: status == ClauseTypeStatus::Uncertain,
    }
}

/// The rules for a routed clause, in playbook order.
pub fn rules_for<'a>(playbook: &'a Playbook, typing: &ClauseTyping) -> Vec<&'a Rule> {
    playbook
        .rules
        .iter()
        .filter(|rule| {
            typing
                .matched
                .iter()
                .any(|entry| entry.id == rule.clause_type)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn playbook() -> Playbook {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../playbooks/indic_legal.yaml");
        let mut playbook = Playbook::load(&path).expect("project playbook should be valid");
        // Tuning the shipped thresholds must not change what these tests mean.
        playbook.clause_types.run_threshold = 0.25;
        playbook.clause_types.min_confidence = 0.6;
        playbook
    }

    fn routed(entries: &[(&str, f64)]) -> (ClauseTyping, Vec<String>) {
        let playbook = playbook();
        let probabilities: Vec<_> = entries
            .iter()
            .map(|(id, probability)| (id.to_string(), *probability))
            .collect();
        let typing = route(&playbook, &probabilities);
        let rules = rules_for(&playbook, &typing)
            .into_iter()
            .map(|rule| rule.id.clone())
            .collect();
        (typing, rules)
    }

    #[test]
    fn a_clear_type_runs_only_its_own_rule() {
        let (typing, rules) = routed(&[("liability", 0.08), ("payment", 0.9), ("other", 0.02)]);
        assert_eq!(typing.status, ClauseTypeStatus::Covered);
        assert_eq!(typing.id, "payment");
        assert_eq!(rules, ["payment"]);
        assert!(!typing.requires_review);
    }

    #[test]
    fn two_likely_types_run_both_rules_without_a_flag() {
        let (typing, rules) = routed(&[("payment", 0.5), ("liability", 0.42), ("other", 0.08)]);
        assert_eq!(typing.status, ClauseTypeStatus::Covered);
        assert_eq!(rules, ["liability_cap", "payment"]);
    }

    #[test]
    fn a_spread_out_answer_is_uncertain_and_needs_review() {
        let (typing, rules) = routed(&[("payment", 0.3), ("liability", 0.2), ("other", 0.2)]);
        assert_eq!(typing.status, ClauseTypeStatus::Uncertain);
        assert!(typing.requires_review);
        // The plausible rule still runs; the flag stands whatever it answers.
        assert_eq!(rules, ["payment"]);
    }

    #[test]
    fn other_is_not_covered_and_runs_nothing() {
        let (typing, rules) = routed(&[("other", 0.95), ("payment", 0.05)]);
        assert_eq!(typing.status, ClauseTypeStatus::NotCovered);
        assert_eq!(typing.id, "other");
        assert!(rules.is_empty());
        assert!(!typing.requires_review);
    }

    #[test]
    fn a_covered_type_beside_other_still_runs() {
        let (typing, rules) = routed(&[("other", 0.6), ("payment", 0.35)]);
        assert_eq!(typing.status, ClauseTypeStatus::Covered);
        assert_eq!(rules, ["payment"]);
    }

    #[test]
    fn unusable_answers_are_uncertain() {
        for entries in [
            &[][..],
            &[("payment", f64::NAN)][..],
            &[("not_a_type", 1.0)][..],
        ] {
            let (typing, rules) = routed(entries);
            assert_eq!(typing.status, ClauseTypeStatus::Uncertain, "{entries:?}");
            assert!(typing.requires_review);
            assert!(rules.is_empty());
        }
    }
}
