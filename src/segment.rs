use std::sync::LazyLock;

use regex::Regex;

/// Numbered clause starts that are common in Indian commercial contracts:
/// `1.`, `1.1`, `2.3.4`, `IV.`, `A.`, `Article 5`, `Section 7`, `Clause 9`.
static NUMBERED_START: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(
        r"(?m)^\s*(?:\d+(?:\.\d+)*\.?|[IVXLCDM]+\.|[A-Z]\.|(?:Article|Section|Clause)\s+\d+)\s+",
    )
    .expect("valid clause-number regex")
});

/// Split a document into clause-sized chunks. The splitter is deliberately conservative:
/// blank-line paragraphs win, numbered line starts are the fallback, and short headings are
/// folded into the paragraph that follows them.
pub fn split_clauses(text: &str) -> Vec<String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut parts = if normalized.contains("\n\n") {
        normalized
            .split("\n\n")
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(str::to_string)
            .collect::<Vec<_>>()
    } else {
        split_on_numbered_starts(&normalized)
    };

    if parts.len() <= 1 {
        let numbered = split_on_numbered_starts(&normalized);
        if numbered.len() > 1 {
            parts = numbered;
        }
    }

    merge_headings(parts)
}

fn split_on_numbered_starts(text: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let mut current = String::new();
    for line in text.lines() {
        if NUMBERED_START.is_match(line) && !current.trim().is_empty() {
            parts.push(current.trim().to_string());
            current.clear();
        }
        if !current.is_empty() {
            current.push('\n');
        }
        current.push_str(line);
    }
    if !current.trim().is_empty() {
        parts.push(current.trim().to_string());
    }
    parts
}

fn merge_headings(parts: Vec<String>) -> Vec<String> {
    let mut merged = Vec::new();
    let mut iter = parts.into_iter().peekable();

    while let Some(part) = iter.next() {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_heading(trimmed) {
            if let Some(next) = iter.next() {
                merged.push(format!("{trimmed}\n{}", next.trim()));
                continue;
            }
        }
        merged.push(trimmed.to_string());
    }

    merged
}

fn is_heading(text: &str) -> bool {
    let length = text.chars().count();
    if length == 0 || length > 70 {
        return false;
    }
    let alphabetic: Vec<char> = text.chars().filter(|c| c.is_alphabetic()).collect();
    let all_upper = !alphabetic.is_empty() && alphabetic.iter().all(|c| c.is_uppercase());
    let lower = text.to_ascii_lowercase();
    let named = lower.starts_with("article ")
        || lower.starts_with("section ")
        || lower.starts_with("clause ")
        || lower.starts_with("schedule ");
    all_upper || named || text.ends_with(':')
}

#[cfg(test)]
mod tests {
    use super::split_clauses;

    #[test]
    fn splits_blank_line_paragraphs_and_folds_headings() {
        let text = "1. LIABILITY\n\nThe aggregate liability is capped.\n\n2. PAYMENT\n\nPayment is due in 45 days.";
        let clauses = split_clauses(text);
        assert_eq!(clauses.len(), 2);
        assert!(clauses[0].contains("LIABILITY"));
        assert!(clauses[0].contains("aggregate liability"));
        assert!(clauses[1].contains("PAYMENT"));
    }

    #[test]
    fn splits_numbered_lines_without_blank_lines() {
        let text = "1. The liability is capped.\n2. Payment is due in 45 days.\n3. Either party may terminate.";
        let clauses = split_clauses(text);
        assert_eq!(clauses.len(), 3);
        assert!(clauses[0].starts_with("1."));
    }
}
