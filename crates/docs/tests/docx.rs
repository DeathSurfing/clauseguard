mod common;

use clauseguard_docs::{read_docx, BlockKind, DocxError, DocxLimits, Numbering};
use sha2::{Digest, Sha256};

use common::{build_zip, document_xml, docx, paragraph, run};

fn default_limits() -> DocxLimits {
    DocxLimits::default()
}

#[test]
fn reads_paragraphs_with_text_ordinals_and_anchors() {
    let body = format!(
        "{}{}{}",
        paragraph("First paragraph"),
        r#"<w:p>
            <w:pPr><w:tabs><w:tab w:val="left" w:pos="720"/></w:tabs></w:pPr>
            <w:r><w:t xml:space="preserve">Lead </w:t></w:r>
            <w:r><w:tab/><w:t xml:space="preserve">tabbed</w:t><w:br/><w:t>next line</w:t></w:r>
        </w:p>"#,
        paragraph("")
    );
    let document = read_docx(&docx(&body), &default_limits()).unwrap();

    assert_eq!(document.blocks.len(), 3);
    assert_eq!(
        document
            .blocks
            .iter()
            .map(|b| b.ordinal)
            .collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    assert_eq!(document.blocks[0].anchor, "p[0]");
    assert_eq!(document.blocks[0].text, "First paragraph");
    assert_eq!(document.blocks[1].anchor, "p[1]");
    assert_eq!(document.blocks[1].text, "Lead \ttabbed\nnext line");
    assert_eq!(document.blocks[2].anchor, "p[2]");
    assert_eq!(document.blocks[2].text, "");
    assert!(document
        .blocks
        .iter()
        .all(|block| block.kind == BlockKind::Paragraph));
}

#[test]
fn reads_table_cells_as_isolated_blocks() {
    let body = format!(
        concat!(
            "{}",
            r#"<w:tbl>
                <w:tr>
                    <w:tc>{}</w:tc>
                    <w:tc>{}</w:tc>
                </w:tr>
                <w:tr>
                    <w:tc>{}</w:tc>
                </w:tr>
            </w:tbl>"#
        ),
        paragraph("Intro"),
        paragraph("Cell A"),
        paragraph("Cell B"),
        paragraph("Cell C"),
    );
    let document = read_docx(&docx(&body), &default_limits()).unwrap();

    let anchors: Vec<_> = document.blocks.iter().map(|b| b.anchor.as_str()).collect();
    assert_eq!(
        anchors,
        vec![
            "p[0]",
            "tbl[0]/tr[0]/tc[0]/p[0]",
            "tbl[0]/tr[0]/tc[1]/p[0]",
            "tbl[0]/tr[1]/tc[0]/p[0]",
        ]
    );
    assert_eq!(document.blocks[0].kind, BlockKind::Paragraph);
    for block in &document.blocks[1..] {
        assert_eq!(block.kind, BlockKind::TableCell);
    }
    assert_eq!(document.blocks[1].text, "Cell A");
    assert_eq!(document.blocks[2].text, "Cell B");
    assert_eq!(document.blocks[3].text, "Cell C");
}

#[test]
fn reads_each_paragraph_in_a_table_cell_as_its_own_block() {
    let body = r#"<w:tbl><w:tr><w:tc>
        <w:p><w:r><w:t>Cell line one</w:t></w:r></w:p>
        <w:p><w:r><w:t>Cell line two</w:t></w:r></w:p>
    </w:tc></w:tr></w:tbl>"#;
    let document = read_docx(&docx(body), &default_limits()).unwrap();

    let anchors: Vec<_> = document.blocks.iter().map(|b| b.anchor.as_str()).collect();
    assert_eq!(
        anchors,
        vec!["tbl[0]/tr[0]/tc[0]/p[0]", "tbl[0]/tr[0]/tc[0]/p[1]",]
    );
    assert_eq!(document.blocks[0].text, "Cell line one");
    assert_eq!(document.blocks[1].text, "Cell line two");
    assert!(document
        .blocks
        .iter()
        .all(|block| block.kind == BlockKind::TableCell));
}

#[test]
fn excludes_deleted_text_and_includes_inserted_text() {
    let body = format!(
        r#"<w:p>{}<w:del>{}</w:del><w:ins>{}</w:ins></w:p>"#,
        run("Keep "),
        r#"<w:r><w:delText>removed </w:delText></w:r>"#,
        run("added"),
    );
    let document = read_docx(&docx(&body), &default_limits()).unwrap();

    assert_eq!(document.blocks[0].text, "Keep added");
    assert!(document.has_tracked_changes);
}

#[test]
fn excludes_field_instructions_from_text_but_flags_them() {
    let body = r#"<w:p>
        <w:r><w:t xml:space="preserve">Page </w:t></w:r>
        <w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
        <w:r><w:t>1</w:t></w:r>
    </w:p>"#;
    let document = read_docx(&docx(body), &default_limits()).unwrap();
    let block = &document.blocks[0];

    assert_eq!(block.text, "Page 1");
    assert!(block.has_field);
}

#[test]
fn captures_style_outline_level_and_numbering() {
    let body = r#"<w:p>
        <w:pPr>
            <w:pStyle w:val="Heading2"/>
            <w:outlineLvl w:val="1"/>
            <w:numPr>
                <w:ilvl w:val="2"/>
                <w:numId w:val="42"/>
            </w:numPr>
        </w:pPr>
        <w:r><w:t>Definitions</w:t></w:r>
    </w:p>"#;
    let document = read_docx(&docx(body), &default_limits()).unwrap();
    let block = &document.blocks[0];

    assert_eq!(block.style.as_deref(), Some("Heading2"));
    assert_eq!(block.outline_level, Some(1));
    assert_eq!(
        block.numbering,
        Some(Numbering {
            num_id: "42".to_string(),
            level: 2,
        })
    );
}

#[test]
fn reports_revisions_comments_macros_and_signatures() {
    let body = format!("<w:p><w:ins>{}</w:ins></w:p>", run("changed"));
    let xml = document_xml(&body);
    let entries: Vec<(&str, &[u8])> = vec![
        ("word/document.xml", xml.as_bytes()),
        ("word/comments.xml", b"<comments/>"),
        ("word/vbaProject.bin", b"macro"),
        ("_xmlsignatures/sig1.xml", b"<sig/>"),
    ];
    let document = read_docx(&build_zip(&entries), &default_limits()).unwrap();

    assert!(document.has_tracked_changes);
    assert!(document.has_comments);
    assert!(document.has_macros);
    assert!(document.has_signature);

    let plain = read_docx(&docx(&paragraph("Plain")), &default_limits()).unwrap();
    assert!(!plain.has_tracked_changes);
    assert!(!plain.has_comments);
    assert!(!plain.has_macros);
    assert!(!plain.has_signature);
}

#[test]
fn rejects_encrypted_or_legacy_magic() {
    let bytes = [0xD0u8, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1, 0x00, 0x01];
    assert_eq!(
        read_docx(&bytes, &default_limits()),
        Err(DocxError::Encrypted)
    );
}

#[test]
fn enforces_entry_count_and_uncompressed_size_limits() {
    let xml = document_xml(&paragraph("Limits"));
    let entries: Vec<(&str, &[u8])> = vec![
        ("word/document.xml", xml.as_bytes()),
        ("word/comments.xml", b"<comments/>"),
        ("word/vbaProject.bin", b"macro"),
    ];
    let bytes = build_zip(&entries);
    let entry_limits = DocxLimits {
        max_uncompressed_bytes: 1_000_000,
        max_entries: 2,
    };
    assert_eq!(
        read_docx(&bytes, &entry_limits),
        Err(DocxError::TooManyEntries {
            actual: 3,
            limit: 2,
        })
    );

    let large_text = "x".repeat(2_000);
    let large_bytes = docx(&paragraph(&large_text));
    let size_limits = DocxLimits {
        max_uncompressed_bytes: 500,
        max_entries: 10,
    };
    match read_docx(&large_bytes, &size_limits) {
        Err(DocxError::TooLarge { actual, limit }) => {
            assert!(actual > 500);
            assert_eq!(limit, 500);
        }
        other => panic!("expected TooLarge, got {other:?}"),
    }
}

#[test]
fn sha256_is_stable_for_identical_bytes() {
    let bytes = docx(&paragraph("Stable digest"));
    let first = read_docx(&bytes, &default_limits()).unwrap();
    let second = read_docx(&bytes, &default_limits()).unwrap();

    assert_eq!(first.sha256, second.sha256);
    assert_eq!(first.sha256.len(), 64);
    assert!(first
        .sha256
        .chars()
        .all(|ch| ch.is_ascii_hexdigit() && !ch.is_ascii_uppercase()));
    assert_eq!(first.sha256, hex::encode(Sha256::digest(&bytes)));

    let other = read_docx(&docx(&paragraph("Different digest")), &default_limits()).unwrap();
    assert_ne!(first.sha256, other.sha256);
}
