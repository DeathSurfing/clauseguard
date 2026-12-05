mod common;

use std::collections::HashSet;
use std::io::{Cursor, Read};

use clauseguard_docs::{apply_redlines, read_docx, DocxError, DocxLimits, Redline, RevisionMeta};

use common::{build_zip, docx, paragraph, run};

const AUTHOR: &str = "ClauseGuard";
const DATE: &str = "2026-12-05T10:00:00Z";

fn meta() -> RevisionMeta {
    RevisionMeta {
        author: AUTHOR.to_string(),
        date: DATE.to_string(),
    }
}

fn redline(headings: &[&str], body: &[&str], replacement: &str) -> Redline {
    Redline {
        ordinal: 0,
        heading_anchors: headings.iter().map(|anchor| anchor.to_string()).collect(),
        body_anchors: body.iter().map(|anchor| anchor.to_string()).collect(),
        replacement: replacement.to_string(),
    }
}

fn part(bytes: &[u8], name: &str) -> Vec<u8> {
    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
    let mut entry = archive.by_name(name).unwrap();
    let mut contents = Vec::new();
    entry.read_to_end(&mut contents).unwrap();
    contents
}

fn document_text(bytes: &[u8]) -> String {
    String::from_utf8(part(bytes, "word/document.xml")).unwrap()
}

fn accepted(bytes: &[u8]) -> Vec<String> {
    read_docx(bytes, &DocxLimits::default())
        .unwrap()
        .blocks
        .into_iter()
        .map(|block| block.text)
        .collect()
}

fn clauseguard_ids(xml: &str) -> Vec<i64> {
    let tree = roxmltree::Document::parse(xml).unwrap();
    tree.descendants()
        .filter(|node| node.is_element() && matches!(node.tag_name().name(), "ins" | "del"))
        .filter(|node| {
            node.attributes()
                .find(|attribute| attribute.name() == "author")
                .is_some_and(|attribute| attribute.value() == AUTHOR)
        })
        .filter_map(|node| {
            node.attributes()
                .find(|attribute| attribute.name() == "id")
                .and_then(|attribute| attribute.value().parse::<i64>().ok())
        })
        .collect()
}

#[test]
fn writes_deletion_and_insertion_with_author_date_and_unique_ids() {
    let body = concat!(
        r#"<w:p><w:pPr><w:pStyle w:val="BodyText"/></w:pPr><w:r>"#,
        r#"<w:rPr><w:b/><w:rPrChange>"#,
        r#"<w:rPr><w:i/></w:rPr></w:rPrChange></w:rPr>"#,
        r#"<w:t xml:space="preserve">Original clause.</w:t></w:r></w:p>"#
    );
    let input = docx(body);
    let output = apply_redlines(
        &input,
        &[redline(&[], &["p[0]"], "Replacement clause.")],
        &meta(),
    )
    .unwrap();
    let xml = document_text(&output);

    assert!(xml.contains(r#"<w:pPr><w:pStyle w:val="BodyText"/></w:pPr><w:del "#));
    assert!(xml.contains(&format!(
        r#"<w:del w:id="0" w:author="{AUTHOR}" w:date="{DATE}">"#
    )));
    assert!(xml.contains(r#"<w:delText xml:space="preserve">Original clause.</w:delText>"#));
    assert!(xml.contains(&format!(
        r#"<w:ins w:id="1" w:author="{AUTHOR}" w:date="{DATE}"><w:r><w:rPr><w:b/></w:rPr><w:t xml:space="preserve">Replacement clause.</w:t></w:r></w:ins>"#
    )));
    assert!(!xml.contains("rPrChange"));

    let ids = clauseguard_ids(&xml);
    assert_eq!(ids, vec![0, 1]);
}

#[test]
fn accepted_view_shows_only_the_replacement() {
    let input = docx(&paragraph("Original clause."));
    let output = apply_redlines(
        &input,
        &[redline(&[], &["p[0]"], "Replacement clause.")],
        &meta(),
    )
    .unwrap();

    let blocks = accepted(&output);
    assert_eq!(blocks.len(), 1);
    assert_eq!(blocks[0], "Replacement clause.");
    assert!(!blocks[0].contains("Original clause."));
}

#[test]
fn leaves_headings_untouched_and_replaces_body() {
    let heading = r#"<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>Definitions</w:t></w:r></w:p>"#;
    let body = format!("{}{}", heading, paragraph("Original body."));
    let input = docx(&body);
    let output = apply_redlines(
        &input,
        &[redline(&["p[0]"], &["p[1]"], "Replacement body.")],
        &meta(),
    )
    .unwrap();
    let xml = document_text(&output);

    assert!(xml.contains(r#"<w:t>Definitions</w:t>"#));
    assert!(!xml.contains("delText>Definitions"));

    let blocks = accepted(&output);
    assert_eq!(blocks[0], "Definitions");
    assert_eq!(blocks[1], "Replacement body.");
}

#[test]
fn multi_paragraph_clause_inserts_once_and_deletes_later_paragraph_marks() {
    let input = docx(&format!(
        "{}{}",
        paragraph("First original paragraph."),
        paragraph("Second original paragraph.")
    ));
    let output = apply_redlines(
        &input,
        &[redline(&[], &["p[0]", "p[1]"], "Combined replacement.")],
        &meta(),
    )
    .unwrap();
    let xml = document_text(&output);

    assert_eq!(xml.matches("<w:ins ").count(), 1);
    assert!(xml.contains("<w:pPr><w:rPr><w:del "));
    assert!(
        xml.contains(r#"<w:delText xml:space="preserve">Second original paragraph.</w:delText>"#)
    );

    let blocks = accepted(&output);
    assert_eq!(blocks[0], "Combined replacement.");
    assert_eq!(blocks[1], "");
}

#[test]
fn copies_every_other_zip_entry_byte_for_byte() {
    let document = common::document_xml(&paragraph("Original clause."));
    let styles = b"<?xml version=\"1.0\"?><w:styles>keep</w:styles>";
    let core = b"<cp:coreProperties>keep</cp:coreProperties>";
    let media = b"\x89PNG\r\n\x1a\n binary bytes";
    let entries: Vec<(&str, &[u8])> = vec![
        ("word/document.xml", document.as_bytes()),
        ("word/styles.xml", styles),
        ("docProps/core.xml", core),
        ("word/media/image1.png", media),
    ];
    let input = build_zip(&entries);

    let output = apply_redlines(
        &input,
        &[redline(&[], &["p[0]"], "Replacement clause.")],
        &meta(),
    )
    .unwrap();

    assert_eq!(part(&output, "word/styles.xml"), styles);
    assert_eq!(part(&output, "docProps/core.xml"), core);
    assert_eq!(part(&output, "word/media/image1.png"), media);
    assert_ne!(part(&output, "word/document.xml"), document.as_bytes());
}

#[test]
fn rejects_a_paragraph_that_already_has_a_clauseguard_revision() {
    let body = format!(
        r#"<w:p><w:ins w:id="4" w:author="{AUTHOR}" w:date="{DATE}">{}</w:ins></w:p>"#,
        run("Existing revision.")
    );
    let input = docx(&body);

    let error = apply_redlines(
        &input,
        &[redline(&[], &["p[0]"], "Replacement clause.")],
        &meta(),
    )
    .unwrap_err();

    assert_eq!(
        error,
        DocxError::RevisionConflict {
            anchor: "p[0]".to_string()
        }
    );
}

#[test]
fn rejects_an_anchor_the_document_does_not_have() {
    let input = docx(&paragraph("Only paragraph."));

    let error = apply_redlines(
        &input,
        &[redline(&[], &["p[7]"], "Replacement clause.")],
        &meta(),
    )
    .unwrap_err();

    assert_eq!(
        error,
        DocxError::AnchorNotFound {
            anchor: "p[7]".to_string()
        }
    );
}

#[test]
fn allocates_unique_ids_above_the_existing_maximum() {
    let body = format!(
        "{}{}{}",
        paragraph("First clause."),
        paragraph("Second clause."),
        r#"<w:p><w:del w:id="10" w:author="Reviewer" w:date="2026-01-01T00:00:00Z"><w:r><w:delText>Gone</w:delText></w:r></w:del></w:p>"#
    );
    let input = docx(&body);
    let output = apply_redlines(
        &input,
        &[
            redline(&[], &["p[0]"], "First replacement."),
            redline(&[], &["p[1]"], "Second replacement."),
        ],
        &meta(),
    )
    .unwrap();
    let xml = document_text(&output);

    let ids = clauseguard_ids(&xml);
    assert_eq!(ids.len(), 4);
    assert!(ids.iter().all(|id| *id > 10));
    let unique: HashSet<i64> = ids.iter().copied().collect();
    assert_eq!(unique.len(), 4);

    let blocks = accepted(&output);
    assert_eq!(blocks[0], "First replacement.");
    assert_eq!(blocks[1], "Second replacement.");
}
