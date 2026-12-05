//! Pure document pipeline for ClauseGuard.
//!
//! Reads DOCX containers in memory, extracts body blocks with stable
//! structural anchors, and groups them into clauses. There is no HTTP, no
//! database, and no ONNX here, so document logic can be tested in isolation.

use std::io::{Cursor, Read};

use roxmltree::Node;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

mod export;
mod pdf;

pub use export::{apply_redlines, Redline, RevisionMeta};
pub use pdf::{
    apply_pdf_annotations, read_pdf, PdfAnchor, PdfAnnotation, PdfAnnotationMeta,
    PdfAnnotationRect, PdfClause, PdfError, PdfExtracted, PdfLimits, PdfRect,
};
pub use pdfium_render::prelude::{PdfPageAnnotationType, Pdfium};

/// Lowercase hex SHA-256 of the exact input bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// OLE compound-file signature. A file that starts with it is an encrypted
/// OOXML package or a legacy binary DOC, which this reader cannot open.
const OLE_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];

pub(crate) const DOCUMENT_PART: &str = "word/document.xml";
const COMMENTS_PART: &str = "word/comments.xml";
const MACROS_PART: &str = "word/vbaProject.bin";
const SIGNATURE_PREFIX: &str = "_xmlsignatures/";

/// Resource ceilings applied while opening a DOCX container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocxLimits {
    /// Maximum sum of declared uncompressed entry sizes.
    pub max_uncompressed_bytes: u64,
    /// Maximum number of zip entries, directories included.
    pub max_entries: usize,
}

impl Default for DocxLimits {
    fn default() -> Self {
        Self {
            max_uncompressed_bytes: 100 * 1024 * 1024,
            max_entries: 2_000,
        }
    }
}

/// A parsed DOCX container.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocxDocument {
    /// Lowercase hex SHA-256 of the exact input bytes.
    pub sha256: String,
    /// Body blocks in document order.
    pub blocks: Vec<Block>,
    pub has_tracked_changes: bool,
    pub has_comments: bool,
    pub has_macros: bool,
    pub has_signature: bool,
}

/// One paragraph-sized unit of the document body.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Block {
    /// Zero-based position in the document's block sequence.
    pub ordinal: usize,
    /// Structural anchor such as `p[12]` or `tbl[2]/tr[0]/tc[1]/p[0]`.
    pub anchor: String,
    pub kind: BlockKind,
    pub text: String,
    pub style: Option<String>,
    pub outline_level: Option<u8>,
    pub numbering: Option<Numbering>,
    pub has_field: bool,
    pub has_hyperlink: bool,
    pub has_drawing: bool,
}

/// Where a block came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockKind {
    Paragraph,
    TableCell,
}

/// List numbering attached to a paragraph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Numbering {
    /// `w:numId` value, kept as text because Word treats it as an opaque id.
    pub num_id: String,
    /// `w:ilvl` value, zero when the paragraph omits it.
    pub level: u8,
}

/// A run of headings and body blocks that belong together.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Clause {
    /// Zero-based position in the clause sequence.
    pub ordinal: usize,
    pub heading_anchors: Vec<String>,
    pub body_anchors: Vec<String>,
    /// Heading text then body text, joined with `\n`.
    pub text: String,
}

/// Why a DOCX could not be read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
pub enum DocxError {
    #[error("file is encrypted or is a legacy binary DOC")]
    Encrypted,
    #[error("invalid zip container: {message}")]
    Zip { message: String },
    #[error("archive has {actual} entries, limit is {limit}")]
    TooManyEntries { actual: usize, limit: usize },
    #[error("archive expands to {actual} bytes, limit is {limit}")]
    TooLarge { actual: u64, limit: u64 },
    #[error("duplicate {name} entry")]
    DuplicateEntry { name: String },
    #[error("missing {name}")]
    MissingPart { name: String },
    #[error("invalid document XML: {message}")]
    Xml { message: String },
    #[error("anchor {anchor} is not a body paragraph in the document")]
    AnchorNotFound { anchor: String },
    #[error("paragraph {anchor} already carries a ClauseGuard revision")]
    RevisionConflict { anchor: String },
}

/// Why a document body could not be split into clauses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, thiserror::Error)]
pub enum SegmentError {
    #[error("clause {ordinal} at {anchor} has {chars} characters, limit is {limit}")]
    ClauseTooLong {
        ordinal: usize,
        anchor: String,
        chars: usize,
        limit: usize,
    },
    #[error("document produced no clauses")]
    EmptyDocument,
}

/// Read a DOCX from memory and extract its body blocks.
pub fn read_docx(bytes: &[u8], limits: &DocxLimits) -> Result<DocxDocument, DocxError> {
    if bytes.starts_with(&OLE_MAGIC) {
        return Err(DocxError::Encrypted);
    }

    let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|error| DocxError::Zip {
        message: error.to_string(),
    })?;

    if archive.len() > limits.max_entries {
        return Err(DocxError::TooManyEntries {
            actual: archive.len(),
            limit: limits.max_entries,
        });
    }

    let mut total_uncompressed: u64 = 0;
    let mut document_parts = 0usize;
    let mut has_comments = false;
    let mut has_macros = false;
    let mut has_signature = false;

    for index in 0..archive.len() {
        let entry = archive.by_index(index).map_err(|error| DocxError::Zip {
            message: error.to_string(),
        })?;
        let name = entry
            .name()
            .map_err(|error| DocxError::Zip {
                message: error.to_string(),
            })?
            .into_owned();
        total_uncompressed = total_uncompressed.saturating_add(entry.size());
        if name == DOCUMENT_PART {
            document_parts += 1;
        }
        if name == COMMENTS_PART {
            has_comments = true;
        }
        if name == MACROS_PART {
            has_macros = true;
        }
        if name.starts_with(SIGNATURE_PREFIX) {
            has_signature = true;
        }
    }

    if total_uncompressed > limits.max_uncompressed_bytes {
        return Err(DocxError::TooLarge {
            actual: total_uncompressed,
            limit: limits.max_uncompressed_bytes,
        });
    }

    match document_parts {
        0 => {
            return Err(DocxError::MissingPart {
                name: DOCUMENT_PART.to_string(),
            })
        }
        1 => {}
        _ => {
            return Err(DocxError::DuplicateEntry {
                name: DOCUMENT_PART.to_string(),
            })
        }
    }

    let mut document_entry = archive
        .by_name(DOCUMENT_PART)
        .map_err(|error| DocxError::Zip {
            message: error.to_string(),
        })?;
    let read_limit = limits.max_uncompressed_bytes.saturating_add(1);
    let mut raw = Vec::new();
    (&mut document_entry)
        .take(read_limit)
        .read_to_end(&mut raw)
        .map_err(|error| DocxError::Zip {
            message: error.to_string(),
        })?;
    if raw.len() as u64 > limits.max_uncompressed_bytes {
        return Err(DocxError::TooLarge {
            actual: raw.len() as u64,
            limit: limits.max_uncompressed_bytes,
        });
    }
    drop(document_entry);

    let xml = std::str::from_utf8(&raw).map_err(|_| DocxError::Xml {
        message: format!("{DOCUMENT_PART} is not valid UTF-8"),
    })?;
    let xml = xml.trim_start_matches('\u{feff}');
    let tree = roxmltree::Document::parse(xml).map_err(|error| DocxError::Xml {
        message: error.to_string(),
    })?;
    let root = tree.root_element();

    let has_tracked_changes = root
        .descendants()
        .any(|node| node.is_element() && matches!(node.tag_name().name(), "ins" | "del"));

    let mut blocks = Vec::new();
    if let Some(body) = root
        .children()
        .find(|node| node.is_element() && node.tag_name().name() == "body")
    {
        walk_body(body, &mut blocks);
    }
    for (ordinal, block) in blocks.iter_mut().enumerate() {
        block.ordinal = ordinal;
    }

    Ok(DocxDocument {
        sha256: sha256_hex(bytes),
        blocks,
        has_tracked_changes,
        has_comments,
        has_macros,
        has_signature,
    })
}

/// Group blocks into clauses, never letting one exceed `max_chars`.
pub fn segment_clauses(blocks: &[Block], max_chars: usize) -> Result<Vec<Clause>, SegmentError> {
    let mut clauses = Vec::new();
    let mut pending_headings: Vec<Heading> = Vec::new();
    let mut current: Option<Builder> = None;

    for block in blocks {
        if block.text.trim().is_empty() {
            continue;
        }

        if block.kind == BlockKind::TableCell {
            flush_current(&mut current, &mut clauses, max_chars)?;
            let mut builder = Builder::from_headings(&mut pending_headings);
            builder.push_body(block);
            push_clause(builder, &mut clauses, max_chars)?;
            continue;
        }

        if is_heading(block) {
            flush_current(&mut current, &mut clauses, max_chars)?;
            pending_headings.push(Heading::from_block(block));
            continue;
        }

        if block.numbering.is_some() {
            flush_current(&mut current, &mut clauses, max_chars)?;
            let mut builder = Builder::from_headings(&mut pending_headings);
            builder.push_body(block);
            current = Some(builder);
            continue;
        }

        match current.as_mut() {
            Some(builder) => builder.push_body(block),
            None => {
                let mut builder = Builder::from_headings(&mut pending_headings);
                builder.push_body(block);
                current = Some(builder);
            }
        }
    }

    flush_current(&mut current, &mut clauses, max_chars)?;
    if !pending_headings.is_empty() {
        let builder = Builder::from_headings(&mut pending_headings);
        push_clause(builder, &mut clauses, max_chars)?;
    }

    if clauses.is_empty() {
        return Err(SegmentError::EmptyDocument);
    }
    Ok(clauses)
}

struct Heading {
    anchor: String,
    text: String,
}

impl Heading {
    fn from_block(block: &Block) -> Self {
        Self {
            anchor: block.anchor.clone(),
            text: block.text.clone(),
        }
    }
}

struct BodyBlock {
    anchor: String,
    text: String,
}

struct Builder {
    headings: Vec<Heading>,
    body: Vec<BodyBlock>,
}

impl Builder {
    fn from_headings(pending: &mut Vec<Heading>) -> Self {
        Self {
            headings: std::mem::take(pending),
            body: Vec::new(),
        }
    }

    fn push_body(&mut self, block: &Block) {
        self.body.push(BodyBlock {
            anchor: block.anchor.clone(),
            text: block.text.clone(),
        });
    }

    fn into_clause(self, ordinal: usize) -> Clause {
        let heading_anchors: Vec<String> = self.headings.iter().map(|h| h.anchor.clone()).collect();
        let body_anchors: Vec<String> = self.body.iter().map(|b| b.anchor.clone()).collect();
        let text = self
            .headings
            .iter()
            .map(|h| h.text.as_str())
            .chain(self.body.iter().map(|b| b.text.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        Clause {
            ordinal,
            heading_anchors,
            body_anchors,
            text,
        }
    }
}

fn flush_current(
    current: &mut Option<Builder>,
    clauses: &mut Vec<Clause>,
    max_chars: usize,
) -> Result<(), SegmentError> {
    if let Some(builder) = current.take() {
        push_clause(builder, clauses, max_chars)?;
    }
    Ok(())
}

fn push_clause(
    builder: Builder,
    clauses: &mut Vec<Clause>,
    max_chars: usize,
) -> Result<(), SegmentError> {
    let clause = builder.into_clause(clauses.len());
    let chars = clause.text.chars().count();
    if chars > max_chars {
        let anchor = clause
            .heading_anchors
            .first()
            .or_else(|| clause.body_anchors.first())
            .cloned()
            .unwrap_or_default();
        return Err(SegmentError::ClauseTooLong {
            ordinal: clause.ordinal,
            anchor,
            chars,
            limit: max_chars,
        });
    }
    clauses.push(clause);
    Ok(())
}

fn is_heading(block: &Block) -> bool {
    if let Some(style) = &block.style {
        if style.to_lowercase().contains("heading") {
            return true;
        }
    }
    if block.outline_level.is_some_and(|level| level <= 8) {
        return true;
    }
    let text = block.text.trim();
    if text.ends_with(':') {
        return true;
    }
    is_short_all_caps(text)
}

fn is_short_all_caps(text: &str) -> bool {
    if text.chars().count() > 80 {
        return false;
    }
    let mut has_letter = false;
    for ch in text.chars().filter(|ch| ch.is_alphabetic()) {
        has_letter = true;
        if !ch.is_uppercase() {
            return false;
        }
    }
    has_letter
}

fn walk_body(body: Node, blocks: &mut Vec<Block>) {
    let mut paragraph_index = 0usize;
    let mut table_index = 0usize;
    let mut control_index = 0usize;

    for child in body.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "p" => {
                let anchor = format!("p[{paragraph_index}]");
                paragraph_index += 1;
                blocks.push(paragraph_block(child, anchor));
            }
            "tbl" => {
                let anchor = format!("tbl[{table_index}]");
                table_index += 1;
                walk_table(child, &anchor, blocks);
            }
            "sdt" => {
                let anchor = format!("sdt[{control_index}]");
                control_index += 1;
                walk_control(child, &anchor, blocks);
            }
            _ => {}
        }
    }
}

fn walk_table(table: Node, anchor: &str, blocks: &mut Vec<Block>) {
    for (row_index, row) in table
        .children()
        .filter(|node| node.is_element() && node.tag_name().name() == "tr")
        .enumerate()
    {
        let row_anchor = format!("{anchor}/tr[{row_index}]");

        for (cell_index, cell) in row
            .children()
            .filter(|node| node.is_element() && node.tag_name().name() == "tc")
            .enumerate()
        {
            let cell_anchor = format!("{row_anchor}/tc[{cell_index}]");

            let paragraphs: Vec<Node> = cell
                .children()
                .filter(|node| node.is_element() && node.tag_name().name() == "p")
                .collect();
            for (index, paragraph) in paragraphs.iter().enumerate() {
                let mut block = paragraph_block(*paragraph, format!("{cell_anchor}/p[{index}]"));
                block.kind = BlockKind::TableCell;
                blocks.push(block);
            }
        }
    }
}

fn walk_control(control: Node, anchor: &str, blocks: &mut Vec<Block>) {
    let Some(content) = control
        .children()
        .find(|node| node.is_element() && node.tag_name().name() == "sdtContent")
    else {
        return;
    };

    for (index, paragraph) in content
        .children()
        .filter(|node| node.is_element() && node.tag_name().name() == "p")
        .enumerate()
    {
        let paragraph_anchor = format!("{anchor}/p[{index}]");
        blocks.push(paragraph_block(paragraph, paragraph_anchor));
    }
}

fn paragraph_block(paragraph: Node, anchor: String) -> Block {
    let mut text = String::new();
    collect_text(paragraph, &mut text);

    let properties = paragraph_properties(paragraph);
    Block {
        ordinal: 0,
        anchor,
        kind: BlockKind::Paragraph,
        text,
        style: properties.style,
        outline_level: properties.outline_level,
        numbering: properties.numbering,
        has_field: has_descendant(paragraph, &["fldSimple", "instrText"]),
        has_hyperlink: has_descendant(paragraph, &["hyperlink"]),
        has_drawing: has_descendant(paragraph, &["drawing", "pict"]),
    }
}

fn collect_text(node: Node, out: &mut String) {
    for child in node.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "del" | "delText" | "instrText" | "delInstrText" | "drawing" | "pict" | "pPr"
            | "rPr" => {}
            "t" => {
                for piece in child.children().filter(Node::is_text) {
                    if let Some(text) = piece.text() {
                        out.push_str(text);
                    }
                }
            }
            "tab" => out.push('\t'),
            "br" | "cr" => out.push('\n'),
            _ => collect_text(child, out),
        }
    }
}

fn has_descendant(node: Node, names: &[&str]) -> bool {
    node.descendants().any(|descendant| {
        descendant.is_element()
            && names
                .iter()
                .any(|name| descendant.tag_name().name() == *name)
    })
}

struct ParagraphProperties {
    style: Option<String>,
    outline_level: Option<u8>,
    numbering: Option<Numbering>,
}

fn paragraph_properties(paragraph: Node) -> ParagraphProperties {
    let properties = paragraph
        .children()
        .find(|node| node.is_element() && node.tag_name().name() == "pPr");

    let Some(properties) = properties else {
        return ParagraphProperties {
            style: None,
            outline_level: None,
            numbering: None,
        };
    };

    let style = child_named(properties, "pStyle")
        .and_then(|node| word_attribute(node, "val"))
        .map(str::to_string);

    let outline_level = child_named(properties, "outlineLvl")
        .and_then(|node| word_attribute(node, "val"))
        .and_then(|value| value.parse::<u8>().ok());

    let numbering = child_named(properties, "numPr").and_then(|num_pr| {
        let num_id = child_named(num_pr, "numId")
            .and_then(|node| word_attribute(node, "val"))?
            .to_string();
        let level = child_named(num_pr, "ilvl")
            .and_then(|node| word_attribute(node, "val"))
            .and_then(|value| value.parse::<u8>().ok())
            .unwrap_or(0);
        Some(Numbering { num_id, level })
    });

    ParagraphProperties {
        style,
        outline_level,
        numbering,
    }
}

fn child_named<'a, 'input>(node: Node<'a, 'input>, name: &str) -> Option<Node<'a, 'input>> {
    node.children()
        .find(|child| child.is_element() && child.tag_name().name() == name)
}

fn word_attribute<'a>(node: Node<'a, '_>, name: &str) -> Option<&'a str> {
    node.attributes()
        .find(|attribute| attribute.name() == name)
        .map(|attribute| attribute.value())
}
