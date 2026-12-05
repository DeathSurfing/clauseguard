use std::collections::{HashMap, HashSet};

use anyhow::{bail, Context, Result};
use laya::{Question, QuestionSet};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const DECISION_QUESTION: &str =
    "Does the clause meet the playbook requirement, and can the pre-approved fallback fix it?";
pub const RISK_QUESTION: &str = "How much legal risk does this clause create for the Customer?";
pub const REVIEW_QUESTION: &str =
    "Does this clause require review by an Indian-qualified lawyer before signature?";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Playbook {
    pub version: u32,
    pub jurisdiction: String,
    pub primary_language: String,
    pub supported_languages: Vec<String>,
    pub language_labels: HashMap<String, String>,
    pub prompt_template: String,
    pub output_contract: OutputContract,
    pub redline_policy: HashMap<String, String>,
    pub disclaimer: String,
    pub rules: Vec<Rule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OutputContract {
    pub decision: DecisionContract,
    pub risk: RiskContract,
    pub review: ReviewContract,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionContract {
    #[serde(rename = "type")]
    pub kind: String,
    pub labels: Vec<String>,
    pub meaning: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskContract {
    #[serde(rename = "type")]
    pub kind: String,
    pub levels: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReviewContract {
    #[serde(rename = "type")]
    pub kind: String,
    pub meaning: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Rule {
    pub id: String,
    pub title: String,
    pub issue: String,
    pub basis: String,
    pub severity: String,
    pub risk: HashMap<String, String>,
    pub requirement: Requirement,
    pub fallback: HashMap<String, String>,
    pub citations: Vec<Citation>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Requirement {
    pub en: String,
    pub hi: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Citation {
    pub instrument: String,
    pub provision: String,
    pub note: String,
}

impl Playbook {
    pub fn load(path: &std::path::Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read playbook {}", path.display()))?;
        let playbook: Self = serde_yaml::from_str(&raw)
            .with_context(|| format!("parse playbook YAML {}", path.display()))?;
        playbook.validate()?;
        Ok(playbook)
    }

    pub fn validate(&self) -> Result<()> {
        if self.supported_languages.is_empty() {
            bail!("supported_languages must not be empty");
        }
        for language in &self.supported_languages {
            if !self.language_labels.contains_key(language) {
                bail!("language_labels is missing a label for '{language}'");
            }
        }

        let decision = &self.output_contract.decision;
        if decision.kind != "choice" {
            bail!("output_contract.decision.type must be 'choice'");
        }
        if decision.labels != ["accept", "redline", "escalate"] {
            bail!("output_contract.decision.labels must be [accept, redline, escalate]");
        }
        for label in &decision.labels {
            if decision
                .meaning
                .get(label)
                .map(String::is_empty)
                .unwrap_or(true)
            {
                bail!("output_contract.decision.meaning is missing '{label}'");
            }
        }

        let risk = &self.output_contract.risk;
        if risk.kind != "score" {
            bail!("output_contract.risk.type must be 'score'");
        }
        if risk.levels != ["low", "medium", "high", "critical"] {
            bail!("output_contract.risk.levels must be [low, medium, high, critical]");
        }
        if self.output_contract.review.kind != "noul" {
            bail!("output_contract.review.type must be 'noul'");
        }

        for placeholder in [
            "{rule_id}",
            "{requirement_en}",
            "{requirement_hi}",
            "{language_label}",
            "{clause}",
        ] {
            if !self.prompt_template.contains(placeholder) {
                bail!("prompt_template is missing {placeholder}");
            }
        }

        if self.rules.is_empty() {
            bail!("playbook must define at least one rule");
        }
        let mut seen = HashSet::new();
        for rule in &self.rules {
            if !seen.insert(rule.id.as_str()) {
                bail!("duplicate rule id '{}'", rule.id);
            }
            if rule.requirement.en.trim().is_empty() || rule.requirement.hi.trim().is_empty() {
                bail!(
                    "rule '{}' needs both requirement.en and requirement.hi",
                    rule.id
                );
            }
            for label in &decision.labels {
                if !rule.risk.contains_key(label) {
                    bail!(
                        "rule '{}' risk map is missing decision label '{}'",
                        rule.id,
                        label
                    );
                }
            }
            for language in &self.supported_languages {
                if !rule.fallback.contains_key(language) {
                    bail!(
                        "rule '{}' fallback is missing language '{}'",
                        rule.id,
                        language
                    );
                }
            }
            if rule.citations.is_empty() {
                bail!("rule '{}' must include at least one citation", rule.id);
            }
        }

        Ok(())
    }

    pub fn build_questions(&self) -> Result<QuestionSet> {
        let meaning = &self.output_contract.decision.meaning;
        let options: Vec<(String, Value)> = self
            .output_contract
            .decision
            .labels
            .iter()
            .map(|label| {
                (
                    label.clone(),
                    Value::String(meaning.get(label).cloned().unwrap_or_default()),
                )
            })
            .collect();
        let decision =
            Question::choice(DECISION_QUESTION, options).context("build decision question")?;

        let levels: Vec<Value> = self
            .output_contract
            .risk
            .levels
            .iter()
            .map(|level| Value::String(level.clone()))
            .collect();
        let risk = Question::score(RISK_QUESTION, levels).context("build risk question")?;

        let review = Question::noul(REVIEW_QUESTION, Value::Null, Value::Null);

        QuestionSet::new()
            .with("decision", decision)?
            .with("risk", risk)?
            .with("review", review)
            .context("build question set")
    }

    pub fn render_prompt(&self, rule: &Rule, clause: &str, language: &str) -> Result<String> {
        let label = self
            .language_labels
            .get(language)
            .with_context(|| format!("unsupported language '{language}'"))?;
        let mut prompt = self
            .prompt_template
            .replace("{rule_id}", &rule.id)
            .replace("{requirement_en}", &rule.requirement.en)
            .replace("{requirement_hi}", &rule.requirement.hi)
            .replace("{language_label}", label);
        // Insert the clause last so placeholder-looking text inside a contract cannot be
        // substituted as part of the playbook template.
        prompt = prompt.replace("{clause}", clause);
        Ok(prompt)
    }

    pub fn rule(&self, id: &str) -> Option<&Rule> {
        self.rules.iter().find(|rule| rule.id == id)
    }

    pub fn fallback<'a>(&self, rule: &'a Rule, language: &str) -> Result<&'a str> {
        rule.fallback
            .get(language)
            .map(String::as_str)
            .with_context(|| {
                format!(
                    "rule '{}' has no fallback for language '{language}'",
                    rule.id
                )
            })
    }
}

#[cfg(test)]
mod tests {
    use super::Playbook;
    use std::path::Path;

    fn project_playbook() -> Playbook {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../playbooks/indic_legal.yaml");
        Playbook::load(&path).expect("project playbook should be valid")
    }

    #[test]
    fn project_playbook_loads_and_builds_questions() {
        let playbook = project_playbook();
        assert_eq!(playbook.rules.len(), 8);
        let questions = playbook.build_questions().expect("questions should build");
        for id in ["decision", "risk", "review"] {
            assert!(questions.get(id).is_some(), "missing question {id}");
        }
    }

    #[test]
    fn prompt_inserts_clause_last_without_placeholders() {
        let playbook = project_playbook();
        let rule = &playbook.rules[0];
        let prompt = playbook
            .render_prompt(rule, "The clause text.", "hi")
            .expect("prompt should render");
        assert!(prompt.contains("The clause text."));
        assert!(!prompt.contains("{clause}"));
        assert!(!prompt.contains("{requirement_en}"));
        assert!(prompt.contains("हिन्दी") || prompt.contains("Hindi") || prompt.contains("हिंदी"));
    }
}
