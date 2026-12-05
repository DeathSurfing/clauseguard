use clauseguard_docs::{segment_clauses, Block, BlockKind, Numbering, SegmentError};

fn block(
    ordinal: usize,
    anchor: &str,
    kind: BlockKind,
    text: &str,
    style: Option<&str>,
    outline_level: Option<u8>,
    numbering: Option<(&str, u8)>,
) -> Block {
    Block {
        ordinal,
        anchor: anchor.to_string(),
        kind,
        text: text.to_string(),
        style: style.map(str::to_string),
        outline_level,
        numbering: numbering.map(|(num_id, level)| Numbering {
            num_id: num_id.to_string(),
            level,
        }),
        has_field: false,
        has_hyperlink: false,
        has_drawing: false,
    }
}

fn paragraph(ordinal: usize, text: &str) -> Block {
    block(
        ordinal,
        &format!("p[{ordinal}]"),
        BlockKind::Paragraph,
        text,
        None,
        None,
        None,
    )
}

#[test]
fn merges_headings_splits_numbered_clauses_and_isolates_table_cells() {
    let blocks = vec![
        block(
            0,
            "p[0]",
            BlockKind::Paragraph,
            "ARTICLE I",
            Some("Heading 1"),
            None,
            None,
        ),
        block(
            1,
            "p[1]",
            BlockKind::Paragraph,
            "1. Payment",
            None,
            None,
            Some(("5", 0)),
        ),
        paragraph(2, "The buyer pays."),
        paragraph(3, "Payment is due."),
        paragraph(4, ""),
        block(
            5,
            "p[5]",
            BlockKind::Paragraph,
            "2. Delivery",
            None,
            None,
            Some(("5", 0)),
        ),
        block(
            6,
            "tbl[0]/tr[0]/tc[0]/p[0]",
            BlockKind::TableCell,
            "Cell A",
            None,
            None,
            None,
        ),
        block(
            7,
            "tbl[0]/tr[0]/tc[1]/p[0]",
            BlockKind::TableCell,
            "Cell B",
            None,
            None,
            None,
        ),
        paragraph(8, "Closing paragraph"),
        paragraph(9, "Second closing paragraph"),
    ];

    let clauses = segment_clauses(&blocks, 10_000).unwrap();
    assert_eq!(clauses.len(), 5);

    assert_eq!(clauses[0].ordinal, 0);
    assert_eq!(clauses[0].heading_anchors, vec!["p[0]"]);
    assert_eq!(clauses[0].body_anchors, vec!["p[1]", "p[2]", "p[3]"]);
    assert_eq!(
        clauses[0].text,
        "ARTICLE I\n1. Payment\nThe buyer pays.\nPayment is due."
    );

    assert_eq!(clauses[1].ordinal, 1);
    assert!(clauses[1].heading_anchors.is_empty());
    assert_eq!(clauses[1].body_anchors, vec!["p[5]"]);
    assert_eq!(clauses[1].text, "2. Delivery");

    assert_eq!(clauses[2].body_anchors, vec!["tbl[0]/tr[0]/tc[0]/p[0]"]);
    assert_eq!(clauses[2].text, "Cell A");
    assert_eq!(clauses[3].body_anchors, vec!["tbl[0]/tr[0]/tc[1]/p[0]"]);
    assert_eq!(clauses[3].text, "Cell B");

    assert_eq!(clauses[4].body_anchors, vec!["p[8]", "p[9]"]);
    assert_eq!(
        clauses[4].text,
        "Closing paragraph\nSecond closing paragraph"
    );
}

#[test]
fn recognises_outline_all_caps_and_colon_headings() {
    let blocks = vec![
        block(
            0,
            "p[0]",
            BlockKind::Paragraph,
            "Scope",
            None,
            Some(2),
            None,
        ),
        paragraph(1, "Applies to all."),
        paragraph(2, "Whereas:"),
        paragraph(3, "Recital text."),
        paragraph(4, "MISCELLANEOUS"),
        paragraph(5, "Odds and ends."),
    ];

    let clauses = segment_clauses(&blocks, 10_000).unwrap();
    assert_eq!(clauses.len(), 3);
    assert_eq!(clauses[0].heading_anchors, vec!["p[0]"]);
    assert_eq!(clauses[0].text, "Scope\nApplies to all.");
    assert_eq!(clauses[1].heading_anchors, vec!["p[2]"]);
    assert_eq!(clauses[1].text, "Whereas:\nRecital text.");
    assert_eq!(clauses[2].heading_anchors, vec!["p[4]"]);
    assert_eq!(clauses[2].text, "MISCELLANEOUS\nOdds and ends.");
}

#[test]
fn errors_on_oversized_clause_without_truncating() {
    let blocks = vec![paragraph(0, "12345678901234567890")];
    let error = segment_clauses(&blocks, 10).unwrap_err();

    assert_eq!(
        error,
        SegmentError::ClauseTooLong {
            ordinal: 0,
            anchor: "p[0]".to_string(),
            chars: 20,
            limit: 10,
        }
    );
}

#[test]
fn errors_on_document_without_clauses() {
    let blocks = vec![paragraph(0, ""), paragraph(1, "   ")];
    assert_eq!(
        segment_clauses(&blocks, 100).unwrap_err(),
        SegmentError::EmptyDocument
    );
    assert_eq!(
        segment_clauses(&[], 100).unwrap_err(),
        SegmentError::EmptyDocument
    );
}
