//! Export accepted whole-clause redlines as native Word tracked changes.
//!
//! The writer splices `<w:del>` and `<w:ins>` revision elements into the
//! original paragraph markup of `word/document.xml` and copies every other
//! archive entry byte for byte, so comments, headers, footers, and profiles
//! survive untouched.

use std::collections::HashMap;
use std::io::{Cursor, Read, Write};
use std::ops::Range;

use quick_xml::events::{BytesEnd, BytesStart, BytesText, Event};
use quick_xml::{Reader, Writer};
use roxmltree::Node;

use crate::{read_docx, DocxError, DocxLimits, DOCUMENT_PART};

/// Author stamped on every revision this writer creates.
const CLAUSEGUARD_AUTHOR: &str = "ClauseGuard";

/// One accepted whole-clause replacement.
#[derive(Debug, Clone)]
pub struct Redline {
    /// Zero-based position of the clause in the segmented document.
    pub ordinal: usize,
    /// Heading anchors that stay untouched.
    pub heading_anchors: Vec<String>,
    /// Body anchors whose text the replacement supersedes.
    pub body_anchors: Vec<String>,
    /// New text for the clause.
    pub replacement: String,
}

/// Author and timestamp attached to every generated revision.
#[derive(Debug, Clone)]
pub struct RevisionMeta {
    /// Displayed author of each tracked change.
    pub author: String,
    /// ISO 8601 date such as `2026-12-05T10:00:00Z`.
    pub date: String,
}

/// Rewrite `original` so each redline appears as Word tracked changes.
///
/// Every anchor is verified against the original document before anything is
/// written. Only `word/document.xml` changes; all other zip entries are copied
/// as compressed bytes.
pub fn apply_redlines(
    original: &[u8],
    redlines: &[Redline],
    meta: &RevisionMeta,
) -> Result<Vec<u8>, DocxError> {
    read_docx(original, &DocxLimits::default())?;

    let mut archive = zip::ZipArchive::new(Cursor::new(original)).map_err(zip_error)?;
    let document_compression = archive
        .by_name(DOCUMENT_PART)
        .map_err(zip_error)?
        .compression();
    let raw = read_document(&mut archive)?;
    drop(archive);

    let xml = std::str::from_utf8(&raw).map_err(|_| DocxError::Xml {
        message: format!("{DOCUMENT_PART} is not valid UTF-8"),
    })?;
    let (bom, xml) = match xml.strip_prefix('\u{feff}') {
        Some(rest) => (true, rest),
        None => (false, xml),
    };

    let tree = roxmltree::Document::parse(xml).map_err(|error| DocxError::Xml {
        message: error.to_string(),
    })?;
    let root = tree.root_element();

    let mut paragraphs: Vec<(String, Node)> = Vec::new();
    if let Some(body) = root
        .children()
        .find(|node| node.is_element() && node.tag_name().name() == "body")
    {
        index_body(body, &mut paragraphs);
    }
    let by_anchor: HashMap<&str, Node> = paragraphs
        .iter()
        .map(|(anchor, node)| (anchor.as_str(), *node))
        .collect();

    let targets = resolve_targets(redlines, &by_anchor)?;
    if targets.is_empty() {
        return Ok(original.to_vec());
    }

    let mut next_id = maximum_id(root)
        .checked_add(1)
        .ok_or_else(|| DocxError::Xml {
            message: "revision id space exhausted".to_string(),
        })?;

    let mut rewritten: Vec<(Range<usize>, String)> = Vec::with_capacity(targets.len());
    for target in &targets {
        let paragraph_xml = &xml[target.range.clone()];
        let (mut body, prefix) = rewrite_runs(
            paragraph_xml,
            target.replacement.is_none(),
            meta,
            &mut next_id,
        )?;
        if let Some(replacement) = &target.replacement {
            let properties = first_run_properties(&body)?;
            body = insert_replacement(
                &body,
                properties.as_deref(),
                replacement,
                &prefix,
                meta,
                &mut next_id,
            )?;
        }
        rewritten.push((target.range.clone(), body));
    }

    // Splice from the back so earlier byte offsets stay valid.
    rewritten.sort_by_key(|target| std::cmp::Reverse(target.0.start));
    let mut output = xml.to_string();
    for (range, replacement) in rewritten {
        output.replace_range(range, &replacement);
    }

    let mut document_bytes = Vec::with_capacity(output.len() + 3);
    if bom {
        document_bytes.extend_from_slice("\u{feff}".as_bytes());
    }
    document_bytes.extend_from_slice(output.as_bytes());

    rebuild_zip(original, &document_bytes, document_compression)
}

struct Target {
    range: Range<usize>,
    replacement: Option<String>,
}

/// Verify every anchor, reject stacked revisions, and pair anchors with ranges.
fn resolve_targets(
    redlines: &[Redline],
    paragraphs: &HashMap<&str, Node>,
) -> Result<Vec<Target>, DocxError> {
    let mut seen: HashMap<&str, ()> = HashMap::new();
    let mut targets = Vec::new();

    for redline in redlines {
        for anchor in redline.heading_anchors.iter().chain(&redline.body_anchors) {
            if !paragraphs.contains_key(anchor.as_str()) {
                return Err(DocxError::AnchorNotFound {
                    anchor: anchor.clone(),
                });
            }
        }

        for (position, anchor) in redline.body_anchors.iter().enumerate() {
            if redline.heading_anchors.contains(anchor) {
                return Err(DocxError::AnchorNotFound {
                    anchor: anchor.clone(),
                });
            }
            if seen.insert(anchor.as_str(), ()).is_some() {
                return Err(DocxError::RevisionConflict {
                    anchor: anchor.clone(),
                });
            }
            let node = paragraphs[anchor.as_str()];
            if has_clauseguard_revision(node) {
                return Err(DocxError::RevisionConflict {
                    anchor: anchor.clone(),
                });
            }
            let replacement = if position == 0 {
                Some(redline.replacement.clone())
            } else {
                None
            };
            targets.push(Target {
                range: node.range(),
                replacement,
            });
        }
    }

    Ok(targets)
}

fn has_clauseguard_revision(node: Node) -> bool {
    node.descendants().any(|descendant| {
        descendant.is_element()
            && matches!(descendant.tag_name().name(), "ins" | "del")
            && word_attribute(descendant, "author") == Some(CLAUSEGUARD_AUTHOR)
    })
}

fn maximum_id(root: Node) -> i64 {
    let mut maximum = -1i64;
    for node in root.descendants().filter(Node::is_element) {
        for attribute in node.attributes() {
            if attribute.name() == "id" {
                if let Ok(value) = attribute.value().parse::<i64>() {
                    maximum = maximum.max(value);
                }
            }
        }
    }
    maximum
}

fn take_id(next_id: &mut i64) -> Result<i64, DocxError> {
    let id = *next_id;
    *next_id = id
        .checked_add(1)
        .filter(|value| *value <= i64::from(i32::MAX))
        .ok_or_else(|| DocxError::Xml {
            message: "revision id space exhausted".to_string(),
        })?;
    Ok(id)
}

/// Wrap every run in a `<w:del>` and optionally delete the paragraph mark.
///
/// Returns the rewritten paragraph and the namespace prefix its tags use.
fn rewrite_runs(
    paragraph: &str,
    delete_mark: bool,
    meta: &RevisionMeta,
    next_id: &mut i64,
) -> Result<(String, String), DocxError> {
    let mut reader = Reader::from_str(paragraph);
    reader.config_mut().trim_text(false);
    let mut writer = Writer::new(Vec::new());

    let mut depth = 0usize;
    let mut root_name: Option<String> = None;
    let mut root_start_end: Option<usize> = None;
    let mut prefix = String::from("w:");
    let mut run_depth: Option<usize> = None;
    let mut ppr_depth: Option<usize> = None;
    let mut ppr_rpr_done = false;
    let mut rpr_depth: Option<usize> = None;
    let mut existing_del_depth: Option<usize> = None;
    let mut skip_depth: Option<usize> = None;

    loop {
        let event = reader.read_event().map_err(xml_error)?;
        match event {
            Event::Eof => break,
            Event::Start(start) => {
                depth += 1;
                if skip_depth.is_some() {
                    continue;
                }
                let name = start.local_name().as_ref().to_string();
                if rpr_depth.is_some() && is_revision_marker(&name) {
                    skip_depth = Some(depth);
                    continue;
                }
                if name == "del" && rpr_depth.is_none() && existing_del_depth.is_none() {
                    existing_del_depth = Some(depth);
                }
                if depth == 1 {
                    let qualified = start.name().as_ref().to_string();
                    if let Some((element_prefix, _)) = qualified.split_once(':') {
                        prefix = format!("{element_prefix}:");
                    }
                    root_name = Some(qualified);
                    let position =
                        usize::try_from(reader.buffer_position()).map_err(|_| DocxError::Xml {
                            message: "paragraph is too large".to_string(),
                        })?;
                    root_start_end = Some(position);
                }
                if depth == 2
                    && delete_mark
                    && name != "pPr"
                    && ppr_depth.is_none()
                    && !ppr_rpr_done
                {
                    write_empty_ppr(&mut writer, &prefix, meta, next_id)?;
                    ppr_rpr_done = true;
                }
                if ppr_depth.is_some_and(|ppr| ppr + 1 == depth)
                    && matches!(name.as_str(), "sectPr" | "pPrChange")
                    && delete_mark
                    && !ppr_rpr_done
                {
                    write_marked_rpr(&mut writer, &prefix, meta, next_id)?;
                    ppr_rpr_done = true;
                }

                match name.as_str() {
                    "pPr" => {
                        ppr_depth = Some(depth);
                        ppr_rpr_done = false;
                    }
                    "rPr" => {
                        rpr_depth = Some(depth);
                        writer
                            .write_event(Event::Start(start))
                            .map_err(write_error)?;
                        if delete_mark
                            && ppr_depth.is_some_and(|ppr| ppr + 1 == depth)
                            && !ppr_rpr_done
                        {
                            write_del_marker(&mut writer, &prefix, meta, next_id)?;
                            ppr_rpr_done = true;
                        }
                        continue;
                    }
                    "r" if run_depth.is_none() && existing_del_depth.is_none() => {
                        write_revision_start(&mut writer, &format!("{prefix}del"), meta, next_id)?;
                        writer
                            .write_event(Event::Start(start))
                            .map_err(write_error)?;
                        run_depth = Some(depth);
                        continue;
                    }
                    "t" if run_depth.is_some() && existing_del_depth.is_none() => {
                        writer
                            .write_event(Event::Start(renamed(&start, "delText")?))
                            .map_err(write_error)?;
                        continue;
                    }
                    _ => {}
                }
                writer
                    .write_event(Event::Start(start))
                    .map_err(write_error)?;
            }
            Event::End(end) => {
                if let Some(skip) = skip_depth {
                    if depth == skip {
                        skip_depth = None;
                    }
                    depth -= 1;
                    continue;
                }
                let name = end.local_name().as_ref().to_string();
                if name == "r" && run_depth == Some(depth) {
                    writer.write_event(Event::End(end)).map_err(write_error)?;
                    writer
                        .write_event(Event::End(BytesEnd::new(format!("{prefix}del"))))
                        .map_err(write_error)?;
                    run_depth = None;
                    depth -= 1;
                    continue;
                }
                if name == "t" && run_depth.is_some() {
                    writer
                        .write_event(Event::End(BytesEnd::new(format!("{prefix}delText"))))
                        .map_err(write_error)?;
                    depth -= 1;
                    continue;
                }
                if name == "del" && existing_del_depth == Some(depth) {
                    existing_del_depth = None;
                }
                if name == "rPr" {
                    rpr_depth = None;
                }
                if name == "pPr" {
                    if delete_mark && !ppr_rpr_done {
                        write_marked_rpr(&mut writer, &prefix, meta, next_id)?;
                        ppr_rpr_done = true;
                    }
                    ppr_depth = None;
                }
                writer.write_event(Event::End(end)).map_err(write_error)?;
                depth -= 1;
            }
            Event::Empty(empty) => {
                if skip_depth.is_some() {
                    continue;
                }
                let name = empty.local_name().as_ref().to_string();
                if rpr_depth.is_some() && is_revision_marker(&name) {
                    continue;
                }
                if name == "r" && existing_del_depth.is_none() {
                    write_revision_start(&mut writer, &format!("{prefix}del"), meta, next_id)?;
                    writer
                        .write_event(Event::Empty(empty))
                        .map_err(write_error)?;
                    writer
                        .write_event(Event::End(BytesEnd::new(format!("{prefix}del"))))
                        .map_err(write_error)?;
                    continue;
                }
                if name == "t" && run_depth.is_some() && existing_del_depth.is_none() {
                    writer
                        .write_event(Event::Empty(renamed(&empty, "delText")?))
                        .map_err(write_error)?;
                    continue;
                }
                if name == "rPr" && delete_mark && ppr_depth == Some(depth) && !ppr_rpr_done {
                    write_marked_rpr(&mut writer, &prefix, meta, next_id)?;
                    ppr_rpr_done = true;
                    continue;
                }
                if name == "pPr" && delete_mark {
                    write_empty_ppr(&mut writer, &prefix, meta, next_id)?;
                    ppr_rpr_done = true;
                    continue;
                }
                writer
                    .write_event(Event::Empty(empty))
                    .map_err(write_error)?;
            }
            other => {
                if skip_depth.is_some() {
                    continue;
                }
                writer.write_event(other).map_err(write_error)?;
            }
        }
    }

    if root_name.is_none() {
        return Err(DocxError::Xml {
            message: "paragraph has no root element".to_string(),
        });
    }
    let mut output = String::from_utf8(writer.into_inner()).map_err(|_| DocxError::Xml {
        message: "rewritten paragraph is not valid UTF-8".to_string(),
    })?;
    if delete_mark && !ppr_rpr_done {
        // An empty paragraph has no child to hang the mark deletion on.
        let insert_at = root_start_end.ok_or_else(|| DocxError::Xml {
            message: "paragraph has no start tag".to_string(),
        })?;
        let mut synthetic = Writer::new(Vec::new());
        write_empty_ppr(&mut synthetic, &prefix, meta, next_id)?;
        let synthetic = String::from_utf8(synthetic.into_inner()).map_err(|_| DocxError::Xml {
            message: "paragraph mark revision is not valid UTF-8".to_string(),
        })?;
        output.insert_str(insert_at, &synthetic);
    }
    Ok((output, prefix))
}

fn is_revision_marker(name: &str) -> bool {
    matches!(name, "ins" | "del" | "moveFrom" | "moveTo" | "rPrChange")
}

/// Copy an element, rename its local part, and force `xml:space="preserve"`.
fn renamed(element: &BytesStart, local: &str) -> Result<BytesStart<'static>, DocxError> {
    let qualified = element.name();
    let qualified = qualified.as_ref();
    let prefix = match qualified.split_once(':') {
        Some((prefix, _)) => format!("{prefix}:"),
        None => String::new(),
    };
    let mut renamed = BytesStart::new(format!("{prefix}{local}"));
    for attribute in element.attributes().with_checks(false) {
        let attribute = attribute.map_err(|error| DocxError::Xml {
            message: error.to_string(),
        })?;
        if attribute.key.as_ref() != "xml:space" {
            renamed.push_attribute(attribute);
        }
    }
    renamed.push_attribute(("xml:space", "preserve"));
    Ok(renamed)
}

fn write_revision_start(
    writer: &mut Writer<Vec<u8>>,
    tag: &str,
    meta: &RevisionMeta,
    next_id: &mut i64,
) -> Result<(), DocxError> {
    writer
        .write_event(Event::Start(revision_element(tag, meta, next_id)?))
        .map_err(write_error)
}

fn write_del_marker(
    writer: &mut Writer<Vec<u8>>,
    prefix: &str,
    meta: &RevisionMeta,
    next_id: &mut i64,
) -> Result<(), DocxError> {
    writer
        .write_event(Event::Empty(revision_element(
            &format!("{prefix}del"),
            meta,
            next_id,
        )?))
        .map_err(write_error)
}

fn write_marked_rpr(
    writer: &mut Writer<Vec<u8>>,
    prefix: &str,
    meta: &RevisionMeta,
    next_id: &mut i64,
) -> Result<(), DocxError> {
    writer
        .write_event(Event::Start(BytesStart::new(format!("{prefix}rPr"))))
        .map_err(write_error)?;
    write_del_marker(writer, prefix, meta, next_id)?;
    writer
        .write_event(Event::End(BytesEnd::new(format!("{prefix}rPr"))))
        .map_err(write_error)
}

fn write_empty_ppr(
    writer: &mut Writer<Vec<u8>>,
    prefix: &str,
    meta: &RevisionMeta,
    next_id: &mut i64,
) -> Result<(), DocxError> {
    writer
        .write_event(Event::Start(BytesStart::new(format!("{prefix}pPr"))))
        .map_err(write_error)?;
    write_marked_rpr(writer, prefix, meta, next_id)?;
    writer
        .write_event(Event::End(BytesEnd::new(format!("{prefix}pPr"))))
        .map_err(write_error)
}

fn revision_element(
    tag: &str,
    meta: &RevisionMeta,
    next_id: &mut i64,
) -> Result<BytesStart<'static>, DocxError> {
    let id = take_id(next_id)?.to_string();
    let mut element = BytesStart::new(tag.to_string());
    element.push_attribute(("w:id", id.as_str()));
    element.push_attribute(("w:author", meta.author.as_str()));
    element.push_attribute(("w:date", meta.date.as_str()));
    Ok(element)
}

/// Serialize the first run's `w:rPr`, which the inserted run reuses.
fn first_run_properties(paragraph: &str) -> Result<Option<Vec<u8>>, DocxError> {
    let mut reader = Reader::from_str(paragraph);
    reader.config_mut().trim_text(false);
    let mut depth = 0usize;
    let mut run_depth: Option<usize> = None;
    let mut capture: Option<(usize, Writer<Vec<u8>>)> = None;

    loop {
        let event = reader.read_event().map_err(xml_error)?;
        match event {
            Event::Eof => return Ok(None),
            Event::Start(start) => {
                depth += 1;
                if let Some((_capture_depth, writer)) = capture.as_mut() {
                    writer
                        .write_event(Event::Start(start))
                        .map_err(write_error)?;
                    continue;
                }
                let name = start.local_name().as_ref().to_string();
                if name == "r" {
                    run_depth = Some(depth);
                }
                if name == "rPr" && run_depth == Some(depth - 1) {
                    let mut writer = Writer::new(Vec::new());
                    writer
                        .write_event(Event::Start(start))
                        .map_err(write_error)?;
                    capture = Some((depth, writer));
                }
            }
            Event::End(end) => {
                if let Some((capture_depth, mut writer)) = capture.take() {
                    writer.write_event(Event::End(end)).map_err(write_error)?;
                    if depth == capture_depth {
                        return Ok(Some(writer.into_inner()));
                    }
                    capture = Some((capture_depth, writer));
                } else {
                    let name = end.local_name().as_ref().to_string();
                    if name == "r" {
                        run_depth = None;
                    }
                }
                depth -= 1;
            }
            Event::Empty(empty) => {
                if let Some((_, writer)) = capture.as_mut() {
                    writer
                        .write_event(Event::Empty(empty))
                        .map_err(write_error)?;
                    continue;
                }
                let name = empty.local_name().as_ref().to_string();
                if name == "rPr" && run_depth == Some(depth) {
                    let mut writer = Writer::new(Vec::new());
                    writer
                        .write_event(Event::Empty(empty))
                        .map_err(write_error)?;
                    return Ok(Some(writer.into_inner()));
                }
            }
            other => {
                if let Some((_, writer)) = capture.as_mut() {
                    writer.write_event(other).map_err(write_error)?;
                }
            }
        }
    }
}

/// Emit `<w:ins>` with the replacement before the paragraph's closing tag.
fn insert_replacement(
    paragraph: &str,
    properties: Option<&[u8]>,
    replacement: &str,
    prefix: &str,
    meta: &RevisionMeta,
    next_id: &mut i64,
) -> Result<String, DocxError> {
    let closing = format!("</{prefix}p>");
    let insert_at = paragraph.rfind(&closing).ok_or_else(|| DocxError::Xml {
        message: "paragraph has no closing tag".to_string(),
    })?;

    let mut writer = Writer::new(Vec::new());
    write_revision_start(&mut writer, &format!("{prefix}ins"), meta, next_id)?;
    writer
        .write_event(Event::Start(BytesStart::new(format!("{prefix}r"))))
        .map_err(write_error)?;
    if let Some(properties) = properties {
        writer
            .get_mut()
            .write_all(properties)
            .map_err(write_error)?;
    }
    let mut text = BytesStart::new(format!("{prefix}t"));
    text.push_attribute(("xml:space", "preserve"));
    writer
        .write_event(Event::Start(text))
        .map_err(write_error)?;
    writer
        .write_event(Event::Text(BytesText::new(replacement)))
        .map_err(write_error)?;
    writer
        .write_event(Event::End(BytesEnd::new(format!("{prefix}t"))))
        .map_err(write_error)?;
    writer
        .write_event(Event::End(BytesEnd::new(format!("{prefix}r"))))
        .map_err(write_error)?;
    writer
        .write_event(Event::End(BytesEnd::new(format!("{prefix}ins"))))
        .map_err(write_error)?;

    let insertion = String::from_utf8(writer.into_inner()).map_err(|_| DocxError::Xml {
        message: "inserted revision is not valid UTF-8".to_string(),
    })?;
    let mut output = String::with_capacity(paragraph.len() + insertion.len());
    output.push_str(&paragraph[..insert_at]);
    output.push_str(&insertion);
    output.push_str(&paragraph[insert_at..]);
    Ok(output)
}

fn read_document(archive: &mut zip::ZipArchive<Cursor<&[u8]>>) -> Result<Vec<u8>, DocxError> {
    let mut entry = archive.by_name(DOCUMENT_PART).map_err(zip_error)?;
    let mut raw = Vec::new();
    entry.read_to_end(&mut raw).map_err(write_error)?;
    Ok(raw)
}

fn rebuild_zip(
    original: &[u8],
    document: &[u8],
    compression: zip::CompressionMethod,
) -> Result<Vec<u8>, DocxError> {
    let mut archive = zip::ZipArchive::new(Cursor::new(original)).map_err(zip_error)?;
    let mut writer = zip::ZipWriter::new(Cursor::new(Vec::new()));

    for index in 0..archive.len() {
        let entry = archive.by_index_raw(index).map_err(zip_error)?;
        let name = entry.name().map_err(zip_error)?.into_owned();
        if name == DOCUMENT_PART {
            drop(entry);
            let options = zip::write::SimpleFileOptions::default().compression_method(compression);
            writer
                .start_file(DOCUMENT_PART, options)
                .map_err(zip_error)?;
            writer.write_all(document).map_err(write_error)?;
        } else {
            writer.raw_copy_file(entry).map_err(zip_error)?;
        }
    }

    Ok(writer.finish().map_err(zip_error)?.into_inner())
}

fn index_body<'a, 'input>(body: Node<'a, 'input>, out: &mut Vec<(String, Node<'a, 'input>)>) {
    let mut paragraph_index = 0usize;
    let mut table_index = 0usize;
    let mut control_index = 0usize;

    for child in body.children().filter(Node::is_element) {
        match child.tag_name().name() {
            "p" => {
                out.push((format!("p[{paragraph_index}]"), child));
                paragraph_index += 1;
            }
            "tbl" => {
                index_table(child, &format!("tbl[{table_index}]"), out);
                table_index += 1;
            }
            "sdt" => {
                index_control(child, &format!("sdt[{control_index}]"), out);
                control_index += 1;
            }
            _ => {}
        }
    }
}

fn index_table<'a, 'input>(
    table: Node<'a, 'input>,
    anchor: &str,
    out: &mut Vec<(String, Node<'a, 'input>)>,
) {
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
            for (index, paragraph) in cell
                .children()
                .filter(|node| node.is_element() && node.tag_name().name() == "p")
                .enumerate()
            {
                out.push((format!("{cell_anchor}/p[{index}]"), paragraph));
            }
        }
    }
}

fn index_control<'a, 'input>(
    control: Node<'a, 'input>,
    anchor: &str,
    out: &mut Vec<(String, Node<'a, 'input>)>,
) {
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
        out.push((format!("{anchor}/p[{index}]"), paragraph));
    }
}

fn word_attribute<'a>(node: Node<'a, '_>, name: &str) -> Option<&'a str> {
    node.attributes()
        .find(|attribute| attribute.name() == name)
        .map(|attribute| attribute.value())
}

fn zip_error(error: zip::result::ZipError) -> DocxError {
    DocxError::Zip {
        message: error.to_string(),
    }
}

fn xml_error(error: quick_xml::Error) -> DocxError {
    DocxError::Xml {
        message: error.to_string(),
    }
}

fn write_error(error: std::io::Error) -> DocxError {
    DocxError::Zip {
        message: error.to_string(),
    }
}
