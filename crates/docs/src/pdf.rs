//! PDF intake and annotated export.
//!
//! Text extraction goes through the native Pdfium library, which reports one
//! rectangle per text segment (a visual line). Annotation writing uses lopdf,
//! so the original page content and every existing annotation survive.

use std::collections::HashMap;

use lopdf::{Dictionary, Document, Object, ObjectId, StringFormat};
use pdfium_render::prelude::Pdfium;
use serde::{Deserialize, Serialize};

use crate::{segment_clauses, Block, BlockKind, Clause, SegmentError};

/// Character ceiling for one extracted PDF clause. PDF text has no paragraph
/// markup, so this matches the server's default `MAX_CLAUSE_CHARS`.
const MAX_CLAUSE_CHARS: usize = 12_000;

/// Displayed author of every annotation this writer creates.
const ANNOTATION_AUTHOR: &str = "ClauseGuard";

/// Content ceiling for one annotation's popup text.
const MAX_CONTENTS_CHARS: usize = 1_000;

/// Resource ceilings applied while opening a PDF.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfLimits {
    /// Maximum number of pages.
    pub max_pages: usize,
}

impl Default for PdfLimits {
    fn default() -> Self {
        Self { max_pages: 200 }
    }
}

/// One line rectangle in PDF points, measured from the bottom-left corner.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PdfRect {
    /// Zero-based page index.
    pub page: u32,
    pub left: f32,
    pub bottom: f32,
    pub right: f32,
    pub top: f32,
}

/// Every rectangle a clause occupies, in content order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdfAnchor {
    pub rects: Vec<PdfRect>,
}

/// A clause plus the page rectangles its heading and body lines cover.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdfClause {
    pub clause: Clause,
    pub anchor: PdfAnchor,
}

/// A PDF split into blocks and clauses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdfExtracted {
    pub pages: usize,
    pub blocks: Vec<Block>,
    pub clauses: Vec<PdfClause>,
}

/// One rectangle of a highlight annotation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PdfAnnotationRect {
    pub left: f32,
    pub bottom: f32,
    pub right: f32,
    pub top: f32,
}

/// One highlight annotation to write onto the original PDF.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdfAnnotation {
    /// Zero-based page index.
    pub page: u32,
    pub rects: Vec<PdfAnnotationRect>,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub replacement: String,
    #[serde(default)]
    pub rule_id: String,
}

/// Author and timestamp attached to every generated annotation.
#[derive(Debug, Clone)]
pub struct PdfAnnotationMeta {
    pub author: String,
    /// PDF date string such as `D:20261205100000Z`.
    pub date: String,
}

/// Why a PDF could not be read or annotated.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
pub enum PdfError {
    #[error("PDF is encrypted")]
    Encrypted,
    #[error("PDF carries a digital signature")]
    Signed,
    #[error("PDF has no extractable text (it is probably a scan)")]
    Scanned,
    #[error("PDF has {actual} pages, limit is {limit}")]
    TooManyPages { actual: usize, limit: usize },
    #[error("invalid PDF: {message}")]
    Parse { message: String },
}

/// Read a PDF and split its text lines into clauses.
///
/// Encrypted and signed files are rejected before Pdfium sees them. A file
/// with no extractable text on any page is reported as [`PdfError::Scanned`].
pub fn read_pdf(
    bytes: &[u8],
    pdfium: &Pdfium,
    limits: &PdfLimits,
) -> Result<PdfExtracted, PdfError> {
    let inspection = load(bytes)?;
    let page_count = inspection.get_pages().len();
    if page_count > limits.max_pages {
        return Err(PdfError::TooManyPages {
            actual: page_count,
            limit: limits.max_pages,
        });
    }
    if is_signed(&inspection) {
        return Err(PdfError::Signed);
    }
    drop(inspection);

    let document = pdfium
        .load_pdf_from_byte_vec(bytes.to_vec(), None)
        .map_err(|error| PdfError::Parse {
            message: error.to_string(),
        })?;

    let page_count = usize::try_from(document.pages().len()).unwrap_or(0);
    if page_count > limits.max_pages {
        return Err(PdfError::TooManyPages {
            actual: page_count,
            limit: limits.max_pages,
        });
    }

    let mut blocks = Vec::new();
    let mut bounds: HashMap<String, PdfRect> = HashMap::new();

    for (page_index, page) in document.pages().iter().enumerate() {
        let page_index = u32::try_from(page_index).unwrap_or(u32::MAX);
        let text = page.text().map_err(|error| PdfError::Parse {
            message: error.to_string(),
        })?;
        let mut line_index = 0u32;
        for segment in text.segments().iter() {
            let line = segment.text();
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let anchor = format!("page[{page_index}]/line[{line_index}]");
            line_index += 1;
            let rect = segment.bounds();
            bounds.insert(
                anchor.clone(),
                PdfRect {
                    page: page_index,
                    left: rect.left().value,
                    bottom: rect.bottom().value,
                    right: rect.right().value,
                    top: rect.top().value,
                },
            );
            blocks.push(Block {
                ordinal: blocks.len(),
                anchor,
                kind: BlockKind::Paragraph,
                text: line.to_string(),
                style: None,
                outline_level: None,
                numbering: None,
                has_field: false,
                has_hyperlink: false,
                has_drawing: false,
            });
        }
    }

    if blocks.is_empty() {
        return Err(PdfError::Scanned);
    }

    let clauses = segment_clauses(&blocks, MAX_CLAUSE_CHARS).map_err(|error| match error {
        SegmentError::ClauseTooLong { .. } => PdfError::Parse {
            message: error.to_string(),
        },
        SegmentError::EmptyDocument => PdfError::Scanned,
    })?;

    let clauses = clauses
        .into_iter()
        .map(|clause| {
            let rects = clause
                .heading_anchors
                .iter()
                .chain(clause.body_anchors.iter())
                .filter_map(|anchor| bounds.get(anchor).copied())
                .collect();
            PdfClause {
                clause,
                anchor: PdfAnchor { rects },
            }
        })
        .collect();

    Ok(PdfExtracted {
        pages: page_count,
        blocks,
        clauses,
    })
}

/// Write each annotation as a `/Highlight` on the page it targets.
///
/// Page content and every existing annotation are preserved. Signed and
/// encrypted PDFs are rejected.
pub fn apply_pdf_annotations(
    bytes: &[u8],
    annotations: &[PdfAnnotation],
    meta: &PdfAnnotationMeta,
) -> Result<Vec<u8>, PdfError> {
    let mut document = load(bytes)?;
    if is_signed(&document) {
        return Err(PdfError::Signed);
    }

    let pages = document.get_pages();
    for (index, annotation) in annotations.iter().enumerate() {
        if annotation.rects.is_empty() {
            return Err(PdfError::Parse {
                message: format!("annotation {index} has no rectangles"),
            });
        }
        if annotation.rects.iter().any(|rect| {
            !rect.left.is_finite()
                || !rect.bottom.is_finite()
                || !rect.right.is_finite()
                || !rect.top.is_finite()
        }) {
            return Err(PdfError::Parse {
                message: format!("annotation {index} has a non-finite rectangle"),
            });
        }
        let Some(page_id) = pages.get(&(annotation.page + 1)).copied() else {
            return Err(PdfError::Parse {
                message: format!(
                    "annotation {index} targets page {}, but the PDF has {} pages",
                    annotation.page,
                    pages.len()
                ),
            });
        };
        let dictionary = annotation_dictionary(annotation, meta, index)?;
        let annotation_id = document.add_object(Object::Dictionary(dictionary));
        append_annotation(&mut document, page_id, annotation_id)?;
    }

    let mut output = Vec::new();
    document
        .save_to(&mut output)
        .map_err(|error| PdfError::Parse {
            message: format!("could not write PDF: {error}"),
        })?;
    Ok(output)
}

/// Load a PDF with lopdf and reject encrypted files before any parser reads
/// their body.
fn load(bytes: &[u8]) -> Result<Document, PdfError> {
    let document = Document::load_mem(bytes).map_err(|error| PdfError::Parse {
        message: error.to_string(),
    })?;
    if document.trailer.get(b"Encrypt").is_ok() || document.is_encrypted() {
        return Err(PdfError::Encrypted);
    }
    Ok(document)
}

/// A signature field or a `/Sig` annotation marks the file as signed.
fn is_signed(document: &Document) -> bool {
    let has_signature_field = document
        .catalog()
        .ok()
        .and_then(|catalog| catalog.get(b"AcroForm").ok())
        .and_then(|acroform| match acroform {
            Object::Reference(id) => document.get_object(*id).ok(),
            other => Some(other),
        })
        .is_some_and(|acroform| {
            matches!(acroform, Object::Dictionary(dictionary) if dictionary.get(b"SigFlags").is_ok())
        });

    has_signature_field
        || document.get_pages().values().any(|page_id| {
            document
                .get_page_annotations(*page_id)
                .map(|annotations| {
                    annotations.iter().any(|annotation| {
                        annotation
                            .get(b"Subtype")
                            .ok()
                            .and_then(name_value)
                            .is_some_and(|name| name == b"Sig")
                    })
                })
                .unwrap_or(false)
        })
}

fn name_value(object: &Object) -> Option<&[u8]> {
    match object {
        Object::Name(name) => Some(name),
        _ => None,
    }
}

fn annotation_dictionary(
    annotation: &PdfAnnotation,
    meta: &PdfAnnotationMeta,
    index: usize,
) -> Result<Dictionary, PdfError> {
    let mut dictionary = Dictionary::new();
    dictionary.set("Type", Object::Name(b"Annot".to_vec()));
    dictionary.set("Subtype", Object::Name(b"Highlight".to_vec()));

    let left = annotation
        .rects
        .iter()
        .map(|rect| rect.left)
        .fold(f32::INFINITY, f32::min);
    let bottom = annotation
        .rects
        .iter()
        .map(|rect| rect.bottom)
        .fold(f32::INFINITY, f32::min);
    let right = annotation
        .rects
        .iter()
        .map(|rect| rect.right)
        .fold(f32::NEG_INFINITY, f32::max);
    let top = annotation
        .rects
        .iter()
        .map(|rect| rect.top)
        .fold(f32::NEG_INFINITY, f32::max);

    dictionary.set(
        "Rect",
        Object::Array(vec![real(left), real(bottom), real(right), real(top)]),
    );

    let mut quad_points = Vec::with_capacity(annotation.rects.len() * 8);
    for rect in &annotation.rects {
        // Upper-left, upper-right, lower-left, lower-right.
        quad_points.extend([
            real(rect.left),
            real(rect.top),
            real(rect.right),
            real(rect.top),
            real(rect.left),
            real(rect.bottom),
            real(rect.right),
            real(rect.bottom),
        ]);
    }
    dictionary.set("QuadPoints", Object::Array(quad_points));
    dictionary.set("C", Object::Array(vec![real(1.0), real(0.85), real(0.2)]));
    dictionary.set("CA", real(0.5));

    let author = if meta.author.trim().is_empty() {
        ANNOTATION_AUTHOR
    } else {
        meta.author.as_str()
    };
    dictionary.set("T", text_string(author));
    dictionary.set("Contents", text_string(&contents(annotation)));
    dictionary.set("NM", text_string(&format!("clauseguard-{index}")));
    dictionary.set("M", text_string(&meta.date));
    dictionary.set("F", Object::Integer(4));

    Ok(dictionary)
}

fn contents(annotation: &PdfAnnotation) -> String {
    let title = annotation.title.trim();
    let replacement = annotation.replacement.trim();
    let mut text = String::with_capacity(title.len() + replacement.len() + 1);
    if !title.is_empty() {
        text.push_str(title);
        if !replacement.is_empty() {
            text.push('\n');
        }
    }
    text.push_str(replacement);
    if text.is_empty() {
        text.push_str(&annotation.rule_id);
    }
    text.chars().take(MAX_CONTENTS_CHARS).collect()
}

fn text_string(value: &str) -> Object {
    if value.is_ascii() {
        Object::String(value.as_bytes().to_vec(), StringFormat::Literal)
    } else {
        // PDF text strings are PDFDocEncoding unless they carry a UTF-16BE BOM.
        let mut bytes = vec![0xFE, 0xFF];
        for unit in value.encode_utf16() {
            bytes.extend_from_slice(&unit.to_be_bytes());
        }
        Object::String(bytes, StringFormat::Hexadecimal)
    }
}

fn real(value: f32) -> Object {
    Object::Real(f64::from(value))
}

/// Add an annotation reference to the page's `/Annots` array.
fn append_annotation(
    document: &mut Document,
    page_id: ObjectId,
    annotation_id: ObjectId,
) -> Result<(), PdfError> {
    let existing = document
        .get_dictionary(page_id)
        .map_err(parse_error)?
        .get(b"Annots")
        .ok()
        .cloned();

    match existing {
        Some(Object::Reference(array_id)) => {
            match document.get_object_mut(array_id).map_err(parse_error)? {
                Object::Array(array) => {
                    array.push(Object::Reference(annotation_id));
                    Ok(())
                }
                _ => Err(PdfError::Parse {
                    message: "/Annots reference does not point to an array".to_string(),
                }),
            }
        }
        Some(Object::Array(mut array)) => {
            array.push(Object::Reference(annotation_id));
            document
                .get_dictionary_mut(page_id)
                .map_err(parse_error)?
                .set("Annots", Object::Array(array));
            Ok(())
        }
        Some(_) => Err(PdfError::Parse {
            message: "/Annots is not an array".to_string(),
        }),
        None => {
            document
                .get_dictionary_mut(page_id)
                .map_err(parse_error)?
                .set(
                    "Annots",
                    Object::Array(vec![Object::Reference(annotation_id)]),
                );
            Ok(())
        }
    }
}

fn parse_error(error: lopdf::Error) -> PdfError {
    PdfError::Parse {
        message: error.to_string(),
    }
}
