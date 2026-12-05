//! PDF extraction and annotation tests.
//!
//! Tests that need the native library read `PDFIUM_LIBRARY_PATH` and print a
//! `skip:` line when it is unset.

use clauseguard_docs::{
    apply_pdf_annotations, read_pdf, PdfAnnotation, PdfAnnotationMeta, PdfAnnotationRect, PdfError,
    PdfLimits, PdfPageAnnotationType, Pdfium,
};
use lopdf::{dictionary, Document, Object};

const FIXTURE: &[u8] = include_bytes!("fixtures/contract.pdf");

fn pdfium() -> Option<Pdfium> {
    let Ok(path) = std::env::var("PDFIUM_LIBRARY_PATH") else {
        println!("skip: PDFIUM_LIBRARY_PATH is not set");
        return None;
    };
    let bindings = Pdfium::bind_to_library(path).expect("PDFIUM_LIBRARY_PATH should bind");
    Some(Pdfium::new(bindings))
}

fn meta() -> PdfAnnotationMeta {
    PdfAnnotationMeta {
        author: "ClauseGuard".to_string(),
        date: "D:20261205100000Z".to_string(),
    }
}

fn rect(left: f32, bottom: f32, right: f32, top: f32) -> PdfAnnotationRect {
    PdfAnnotationRect {
        left,
        bottom,
        right,
        top,
    }
}

fn annotation() -> PdfAnnotation {
    PdfAnnotation {
        page: 0,
        rects: vec![rect(72.0, 700.0, 140.0, 708.6)],
        title: "Liability cap".to_string(),
        replacement: "Liability is capped at the fees paid.".to_string(),
        rule_id: "liability_cap".to_string(),
    }
}

/// A one-page PDF with no text and an empty content stream.
fn textless_pdf() -> Vec<u8> {
    let mut document = Document::with_version("1.4");
    let pages_id = document.new_object_id();
    let page_id = document.add_object(dictionary! {
        "Type" => "Page",
        "Parent" => pages_id,
        "MediaBox" => vec![0.into(), 0.into(), 612.into(), 792.into()],
        "Resources" => dictionary! {},
    });
    document.objects.insert(
        pages_id,
        Object::Dictionary(dictionary! {
            "Type" => "Pages",
            "Kids" => vec![page_id.into()],
            "Count" => 1,
        }),
    );
    let catalog_id = document.add_object(dictionary! {
        "Type" => "Catalog",
        "Pages" => pages_id,
    });
    document.trailer.set("Root", catalog_id);
    let mut bytes = Vec::new();
    document.save_to(&mut bytes).expect("PDF should serialize");
    bytes
}

#[test]
fn extracts_two_clauses_with_page_rects() {
    let Some(pdfium) = pdfium() else {
        return;
    };
    let extracted = read_pdf(FIXTURE, &pdfium, &PdfLimits::default()).expect("fixture should read");

    assert_eq!(extracted.pages, 1);
    assert_eq!(extracted.blocks.len(), 4, "one block per text line");
    assert_eq!(extracted.clauses.len(), 2);

    let first = &extracted.clauses[0];
    assert!(first.clause.text.contains("1. LIABILITY"));
    assert!(first
        .clause
        .text
        .contains("The aggregate liability is unlimited."));
    assert_eq!(first.clause.heading_anchors, ["page[0]/line[0]"]);
    assert_eq!(first.clause.body_anchors, ["page[0]/line[1]"]);
    assert_eq!(first.anchor.rects.len(), 2, "heading plus body line");

    let [heading, body] = first.anchor.rects.as_slice() else {
        panic!("expected two rects");
    };
    assert_eq!(heading.page, 0);
    assert_eq!(body.page, 0);
    assert!(heading.top > body.top, "heading sits above its body");
    assert!(heading.right > heading.left && heading.top > heading.bottom);
    assert!(body.right > body.left && body.top > body.bottom);

    let second = &extracted.clauses[1];
    assert_eq!(second.clause.heading_anchors, ["page[0]/line[2]"]);
    assert_eq!(second.clause.body_anchors, ["page[0]/line[3]"]);
    assert_eq!(second.anchor.rects.len(), 2);
}

#[test]
fn rejects_a_pdf_with_no_text() {
    let Some(pdfium) = pdfium() else {
        return;
    };
    let error = read_pdf(&textless_pdf(), &pdfium, &PdfLimits::default())
        .expect_err("a textless PDF is a scan");
    assert!(matches!(error, PdfError::Scanned));
}

#[test]
fn rejects_a_pdf_over_the_page_limit() {
    let Some(pdfium) = pdfium() else {
        return;
    };
    let limits = PdfLimits { max_pages: 0 };
    let error = read_pdf(FIXTURE, &pdfium, &limits).expect_err("page limit should apply");
    assert!(matches!(
        error,
        PdfError::TooManyPages {
            actual: 1,
            limit: 0
        }
    ));
}

#[test]
fn rejects_an_encrypted_pdf() {
    let mut document = Document::load_mem(&textless_pdf()).expect("base PDF should load");
    let mut encrypt = lopdf::Dictionary::new();
    encrypt.set("Filter", Object::Name(b"Standard".to_vec()));
    document.trailer.set("Encrypt", Object::Dictionary(encrypt));
    let mut bytes = Vec::new();
    document.save_to(&mut bytes).expect("PDF should serialize");

    let error = apply_pdf_annotations(&bytes, &[annotation()], &meta())
        .expect_err("encrypted PDFs must be rejected");
    assert!(matches!(error, PdfError::Encrypted));
}

#[test]
fn rejects_a_signed_pdf() {
    let mut document = Document::load_mem(&textless_pdf()).expect("base PDF should load");
    let acroform_id = document.add_object(dictionary! { "SigFlags" => 3 });
    document
        .catalog_mut()
        .expect("catalog")
        .set("AcroForm", Object::Reference(acroform_id));
    let mut bytes = Vec::new();
    document.save_to(&mut bytes).expect("PDF should serialize");

    let error = apply_pdf_annotations(&bytes, &[annotation()], &meta())
        .expect_err("signed PDFs must be rejected");
    assert!(matches!(error, PdfError::Signed));
}

#[test]
fn rejects_an_annotation_on_a_missing_page() {
    let mut out_of_range = annotation();
    out_of_range.page = 7;
    let error = apply_pdf_annotations(FIXTURE, &[out_of_range], &meta())
        .expect_err("page 7 does not exist");
    assert!(matches!(error, PdfError::Parse { .. }));
}

#[test]
fn rejects_an_annotation_with_no_rectangles() {
    let mut empty = annotation();
    empty.rects.clear();
    let error = apply_pdf_annotations(FIXTURE, &[empty], &meta())
        .expect_err("a highlight needs a rectangle");
    assert!(matches!(error, PdfError::Parse { .. }));
}

#[test]
fn writes_a_highlight_annotation_and_preserves_page_text() {
    let Some(pdfium) = pdfium() else {
        return;
    };
    let output = apply_pdf_annotations(FIXTURE, &[annotation()], &meta())
        .expect("annotation should be written");
    assert!(output.starts_with(b"%PDF"));

    let document = pdfium
        .load_pdf_from_byte_vec(output.clone(), None)
        .expect("reopened PDF should load");
    let page = document.pages().get(0).expect("page 0");
    let annotations = page.annotations();
    assert_eq!(annotations.len(), 1);
    assert_eq!(
        annotations.first().expect("annotation").annotation_type(),
        PdfPageAnnotationType::Highlight
    );
    assert!(
        page.text().expect("text").all().contains("LIABILITY"),
        "page content must survive annotation writing"
    );

    // The dictionary carries the fields a viewer shows.
    let parsed = Document::load_mem(&output).expect("lopdf should parse the export");
    let page_id = parsed.get_pages()[&1];
    let dictionaries = parsed
        .get_page_annotations(page_id)
        .expect("annotations should parse");
    assert_eq!(dictionaries.len(), 1);
    let dictionary = dictionaries[0];
    assert_eq!(
        dictionary.get(b"Subtype").expect("subtype"),
        &Object::Name(b"Highlight".to_vec())
    );
    assert_eq!(
        dictionary.get(b"T").expect("author"),
        &Object::String(b"ClauseGuard".to_vec(), lopdf::StringFormat::Literal)
    );
    assert_eq!(dictionary.get(b"F").expect("flags"), &Object::Integer(4));
    let contents = match dictionary.get(b"Contents").expect("contents") {
        Object::String(bytes, _) => String::from_utf8_lossy(bytes).into_owned(),
        other => panic!("unexpected contents object: {other:?}"),
    };
    assert!(contents.contains("Liability cap"));
    assert!(contents.contains("Liability is capped at the fees paid."));
}

#[test]
fn writes_non_ascii_annotation_contents_as_utf16() {
    let mut hindi = annotation();
    hindi.title = "\u{0926}\u{0947}\u{092f}\u{0924}\u{093e} \u{0915}\u{0940} \u{0938}\u{0940}\u{092e}\u{093e}".to_string();
    hindi.replacement =
        "\u{0926}\u{0947}\u{092f}\u{0924}\u{093e} \u{0938}\u{0940}\u{092e}\u{093f}\u{0924} \u{0939}\u{0948}\u{0964}".to_string();

    let output =
        apply_pdf_annotations(FIXTURE, &[hindi], &meta()).expect("annotation should be written");
    let document = Document::load_mem(&output).expect("output should load");
    let page_id = *document.get_pages().get(&1).expect("page 1");
    let dictionaries = document
        .get_page_annotations(page_id)
        .expect("annotations should parse");
    let contents = dictionaries[0].get(b"Contents").expect("contents");
    let Object::String(bytes, _format) = contents else {
        panic!("contents should be a string");
    };
    assert!(
        bytes.starts_with(&[0xFE, 0xFF]),
        "UTF-16BE must start with a byte-order mark"
    );
    assert!(bytes.len() > 10);
}
