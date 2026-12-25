# ClauseGuard Web App — Product & Technical Specification

**Status:** Draft for review
**Date:** 2026-12-05
**Owner:** Aditya Vikram Mahendru
**Repo:** `DeathSurfing/clauseguard`

## 1. Decision summary

| Decision | Choice | Rationale |
|---|---|---|
| Frontend | Next.js (App Router) + Rust API | Chosen by product owner. RSC for data-heavy pages, strong file/upload ecosystem, independent deploy. |
| DOCX output | Native Word tracked changes (`w:ins` / `w:del`) | A lawyer's definition of "redline". Opens with accept/reject in Word. |
| PDF output | Annotated PDF | Preserves the original layout; in-place PDF text editing is out of scope. |
| Delivery order | Document pipeline first, then UI | Nothing works without faithful DOCX round-tripping. |
| Current milestone | Spec only, no code | This document. |

## 2. Problem and product

ClauseGuard is an Indic-first contract redliner. A user uploads a contract
(`.docx` or `.pdf`), the service runs a versioned legal playbook against every
clause, and the user reviews machine-proposed redlines, accepts or edits them,
and downloads a redlined document.

The current repository is the **inference runner only**: a Rust HTTP service
that takes plain text or clauses and returns typed decisions. It has no UI, no
document parsing, no persistence, and no export.

### What the product is

- A **review aid** for in-house counsel, legal ops, and founders reviewing
  vendor, employment, and commercial contracts under Indian law.
- A **human-in-the-loop** tool: the model classifies; the user decides.
- A **playbook-driven** redliner: replacement text comes from versioned
  fallbacks, never from free-form generation.

### What the product is not

- Not legal advice.
- Not an autonomous contract editor: nothing is applied without explicit user
  acceptance.
- Not an OCR product in v1: scanned PDFs are rejected with a clear error.
- Not a collaborative editor: no real-time multiplayer, comments, or e-signature.
- Not a span-level editor: see §4.2.

## 3. Users and jobs to be done

| Persona | Job | Success |
|---|---|---|
| Founder / ops lead | "Is this vendor contract safe to sign?" | Upload, see the top risks in minutes, export a redline for the counterparty. |
| In-house counsel | "Apply our standard positions consistently." | Review findings, accept/edit fallbacks, download tracked changes. |
| External lawyer | "Show me only what needs judgment." | Escalated clauses with citations and risk, no noise. |

Core flow:

```mermaid
flowchart LR
  A[Upload DOCX/PDF] --> B[Extract blocks + clauses]
  B --> C[Run playbook audit]
  C --> D[Review findings]
  D --> E{Decision}
  E -->|Accept / edit| F[Redline set]
  E -->|Reject| D
  E -->|Escalate| G[Lawyer review list]
  F --> H[Export DOCX tracked changes]
  F --> I[Export annotated PDF]
  G --> H
```

## 4. Product requirements

### 4.1 Scope of v1

| ID | Requirement |
|---|---|
| FR-1 | Upload `.docx` or `.pdf`, up to 25 MB and 300 clauses. Reject unsupported, encrypted, signed, or scanned files with actionable errors. |
| FR-2 | Extract document structure into ordered blocks with stable anchors. DOCX: paragraphs, lists, tables, headings. PDF: per-page text with character bounds. |
| FR-3 | Detect language (`hi`, `en`, `hi-en`) and allow a manual override before audit. |
| FR-4 | Run the playbook asynchronously with progress, cancellation, and per-clause findings (decision, risk, review flag, confidence, citations). |
| FR-4a | Find each clause's type first and run only the rules for it. Show the type and its confidence. Flag uncertain clauses for a lawyer and report clauses outside the playbook as not covered. Neither may appear as accepted. |
| FR-5 | Review UI: clause list, findings, requirement evidence, proposed fallback, accept/reject/edit, conflict resolution. |
| FR-6 | Export DOCX with accepted redlines as native tracked changes authored by "ClauseGuard". |
| FR-7 | Export PDF with accepted redlines as highlight + comment annotations on the original pages. |
| FR-8 | Document history: list, status, counts, delete. |
| FR-9 | Read-only playbook browser (`/v1/rules` rendered). |
| FR-10 | Disclaimer in the UI and in every export. |

### 4.2 The redline contract (read this before designing the UI)

The model returns one of `accept`, `redline`, or `escalate` per **clause and
rule**, but only for rules that match the clause's type. The type step runs first
and has three outcomes:

- `covered`: every type at or above `run_threshold` has its rule run. A clause
  about payment and liability is checked against both rules.
- `not_covered`: the clause is about something the playbook has no rule for. No
  rule runs. This is not an acceptance.
- `uncertain`: the types that pass `run_threshold` add up to less than
  `min_confidence`. The clause needs a lawyer, even if a plausible rule ran and
  said `accept`.

A caller that names rules gets those rules on every clause, with no type step.

For each rule that runs:

- `accept`: keep the clause.
- `redline`: replace the clause with the playbook fallback for that rule.
- `escalate`: do not edit; flag for lawyer review.

A redline is a **whole-clause replacement**, not a surgical edit. "Payment is
due in 90 days" is replaced by the pre-approved payment fallback, not edited to
"30 days". The UI must not imply span-level edits.

Consequences:

1. **Conflicts still happen.** A clause that covers two topics can get two
   redlines with different fallbacks, and so can one checked against named rules.
   At most one replacement may be accepted per clause.
   The server enforces this; the UI requires an explicit choice.
2. **Formatting is preserved at paragraph level.** The original runs are
   marked deleted and the fallback is inserted as a new run. Character-level
   formatting inside the clause is not preserved in the replacement.
3. **Escalations and review flags are separate from redlines.** A clause can be
   accepted *and* require review. A clause can also require review with no
   findings at all, when its type is uncertain.

### 4.3 Non-goals for v1

- Editing the original document text in the browser.
- Accept/reject of pre-existing third-party tracked changes.
- OCR for scanned PDFs.
- PDF form filling or text rewriting.
- E-signature or signature validation.
- Multi-user collaboration, comments, or presence.
- Automatic application or one-click send to counterparty.
- Model training or checkpoint management.

## 5. UX and screens

### 5.1 Routes

| Route | Purpose |
|---|---|
| `/` | Document list, upload dropzone, recent activity. |
| `/documents/[id]` | Processing state: extraction and audit progress, errors. |
| `/documents/[id]/review` | Main review workspace. |
| `/documents/[id]/export` | Export summary, unresolved conflicts, disclaimer. |
| `/rules` | Playbook rules, requirements, citations, fallbacks. |
| `/settings` | Model/playbook versions, health, retention controls. |

### 5.2 Review workspace

Three panes at ≥1280 px:

```
┌────────────────────────────────────────────────────────────────────┐
│ contract.docx · en · playbook v1 · 37 clauses · 5 redlines · Export │
├──────────────┬──────────────────────────────────┬──────────────────┤
│ Outline      │ Clause list / document text      │ Findings         │
│              │                                  │                  │
│ 1 Liability  │ 1. Liability                     │ Liability cap    │
│ 2 Payment ●  │ The aggregate liability ...      │ high · redline   │
│ 3 Data    ●  │                                  │ ───────────────  │
│ ...          │ [accepted] fallback preview      │ Requirement ...  │
│              │                                  │ Fallback ...     │
│ Filters:     │                                  │ [Accept][Reject] │
│ All / Open / │                                  │ [Edit]           │
│ Conflicts    │                                  │ Citations        │
└──────────────┴──────────────────────────────────┴──────────────────┘
```

- Center pane is **clause-centric**, not a pixel-perfect DOCX render. A faithful
  page render is a later enhancement; clause cards are faster to build and
  better for review. PDF gets a page-image viewer because the format is
  already visual.
- Finding card shows: rule title, severity, risk, decision, requirement (the
  "why"), proposed replacement, word-level diff, citations, review flag,
  confidence (labelled as model confidence, not accuracy).
- Clause card shows the clause type and its confidence. "Not covered by the
  playbook" and "type uncertain, needs a lawyer" are separate visible states and
  never look like an accepted or reviewed clause.
- Conflict state: when a clause has multiple redline candidates, the card
  shows all of them and requires a choice; "accept recommended" is disabled.
- Keyboard: `j`/`k` next/previous clause, `a` accept, `r` reject, `e` edit,
  `x` escalate, `Esc` close editor.
- Decisions persist immediately (optimistic update, rollback on error).
- Filters: all, open, redlines, escalated (uncertain clauses included), not
  covered, conflicts, low-confidence.
- Export is blocked while any conflict is unresolved.

### 5.3 States

| State | UI |
|---|---|
| Uploading | Per-file progress, cancel. |
| Extracting | Step indicator with block/clause counts. |
| Auditing | Progress bar from job events (`done/total`), naming the step: finding clause types, then checking rules. Estimated time, cancel. |
| Failed | Error code, human message, retry, download diagnostics (no document text). |
| Ready | Review workspace. |
| Exporting | Short spinner; download starts. |

### 5.4 Visual direction

- Professional legal tool, not a marketing site. Dense, calm, high contrast.
- UI sans (Inter or system), document text serif (Source Serif 4 or Georgia).
- Neutral surface palette; one accent color; semantic risk colors:
  low = green, medium = amber, high = orange, critical = red.
- WCAG 2.2 AA: contrast, focus rings, keyboard access, reduced motion.
- Dark mode is optional and deferred.

## 6. Architecture

```mermaid
flowchart TB
  subgraph Browser
    UI[Next.js App Router]
  end
  subgraph Server
    WEB[Next.js server / BFF rewrite]
    API[Rust axum API]
    JOBS[Job runner · tokio semaphore]
    MODEL[Laya ONNX engine]
    DOCS[Document pipeline]
    DB[(Postgres)]
    BLOB[(Uploads / exports volume)]
  end
  UI --> WEB --> API
  API --> DOCS
  API --> DB
  API --> BLOB
  API --> JOBS
  JOBS --> MODEL
  JOBS --> DB
  API -->|SSE progress| UI
```

### 6.1 Repository layout

Convert to a Cargo workspace. The current single crate at the root becomes
`crates/api`; document logic becomes a separate library so it can be tested and
fuzzed without HTTP or ONNX.

```text
clauseguard/
├── Cargo.toml                  # [workspace]
├── crates/
│   ├── api/                    # axum, jobs, storage, DB, existing runner code
│   │   ├── src/
│   │   │   ├── main.rs
│   │   │   ├── api/            # routes, DTOs, errors
│   │   │   ├── audit/          # inference orchestration
│   │   │   ├── jobs/           # queue, progress, cancellation
│   │   │   ├── store/          # Postgres repositories
│   │   │   └── blob/           # local disk now, S3 later
│   │   └── migrations/
│   └── docs/                   # pure document pipeline: no axum, no ort
│       ├── src/
│       │   ├── docx/           # read, anchors, tracked changes
│       │   ├── pdf/            # extract, anchor, annotate
│       │   └── segment.rs      # clause segmentation over blocks
│       └── tests/fixtures/
├── web/                        # Next.js 16 App Router
│   ├── app/
│   ├── components/
│   ├── lib/
│   └── e2e/
├── docs/                       # this spec, ADRs
├── playbooks/
├── models/
└── docker-compose.yml
```

Why a workspace: DOCX/PDF code is the highest-risk part and needs golden-file
tests without a database or model. Keeping it dependency-light also makes
future extraction into a separate worker realistic.

### 6.2 Stack

| Layer | Choice | Notes |
|---|---|---|
| Web | Next.js 16.5, React 19.3, TypeScript strict, npm | App Router, RSC for initial data, client islands for review actions. |
| Styling | Tailwind CSS 4.3 + shadcn/ui (Radix) | Component ownership; no marketing animations. |
| Data fetching | TanStack Query + typed fetch client | Generated from the OpenAPI schema with `openapi-typescript`. |
| PDF viewer | `pdfjs-dist` | Renders the original PDF client-side; server supplies the file and annotation boxes. |
| Diff | `diff` (jsdiff) | Word-level diff between original and replacement. |
| API | Rust, axum 0.8 (already in repo) | New document/job/decision routes. |
| DB | Postgres 17+ | `sqlx` 0.9 with migrations. |
| Blob store | Local volume behind a `BlobStore` trait | S3-compatible adapter later. |
| DOCX | `zip` 9 + `roxmltree` 0.21 for reading; `quick-xml` 0.42 for writing | Read-only DOM for ingestion, streaming writer for tracked-change export; no Office dependency. |
| PDF | `pdfium-render` 0.9.6 for text/bounds/render; `lopdf` for writing annotations | pdfium binary pinned in the image; verify annotation support in a Phase 3 spike. |
| Jobs | Tokio task per audit + global semaphore | Single-node MVP; DB-backed queue later. |
| Observability | `tracing` JSON logs, request/job IDs, Prometheus later | Never log document text. |

### 6.3 Alternatives considered

| Option | Verdict |
|---|---|
| Server-rendered Rust UI (Leptos/Askama) | Rejected by product owner in favor of Next.js. |
| LibreOffice headless for DOCX edits | Rejected: unreliable tracked changes, heavy image, poor control. Could still be used for DOCX→PDF rendering later. |
| Commercial DOCX/PDF SDK (Aspose, PSPDFKit) | Rejected for v1: license cost and lock-in; revisit if OOXML fidelity slips. |
| SQLite instead of Postgres | Rejected: hosted multi-user is the likely next step; migration cost later is higher than starting on Postgres. |
| In-place PDF text editing | Rejected: not a tractable product promise. |
| Full DOCX page rendering in the browser | Deferred: clause-centric review is sufficient for v1. |

## 7. Data model

All tables use UUID primary keys and `created_at timestamptz`.

| Table | Key columns | Notes |
|---|---|---|
| `documents` | `id`, `filename`, `kind` (`docx`/`pdf`), `size_bytes`, `sha256`, `storage_key`, `language`, `status`, `clause_count`, `error_code`, `error_message`, `deleted_at` | Original bytes are immutable. |
| `document_blocks` | `id`, `document_id`, `ordinal`, `anchor`, `kind` (`paragraph`/`heading`/`table_cell`/`page`), `text`, `page`, `bbox`, `parent_block_id` | Anchor is format-specific and stable for the stored bytes. |
| `clauses` | `id`, `document_id`, `ordinal`, `anchor_start`, `anchor_end`, `body_anchors` (jsonb), `heading_anchors` (jsonb), `text`, `language`, `char_count`, `clause_type` (jsonb), `requires_review` | `body_anchors` excludes headings; a redline replaces body only. `clause_type` holds status, type, confidence and matched types; null when the caller named the rules. |
| `jobs` | `id`, `document_id`, `kind`, `status`, `rules` (jsonb), `total_steps`, `done_steps`, `error_code`, `error_message`, `started_at`, `finished_at` | One active audit per document. |
| `findings` | `id`, `job_id`, `clause_id`, `rule_id`, `decision`, `risk`, `risk_score`, `review`, `requires_review`, `confidence`, `action_probability`, `replacement`, `citations` (jsonb), `status`, `edited_replacement`, `decided_at` | `replacement` is snapshotted from the playbook at audit time. |
| `document_events` | `id`, `document_id`, `actor`, `action`, `payload` (jsonb), `created_at` | Decision audit trail; phase 4 auth adds `actor_user_id`. |

Rules:

- Playbook version is stored on the job (`playbook_version`) for reproducibility.
- At most one `findings.status = 'accepted'` per `clause_id` where
  `decision = 'redline'`. Enforced by a partial unique index.
- Findings with `decision = 'escalate'` can be acknowledged but never accepted
  as a redline.
- Deleting a document soft-deletes rows and removes blobs asynchronously.

## 8. API

Keep the existing endpoints (`/health`, `/ready`, `/v1/rules`) and add:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/documents` | Multipart upload (`file`). Returns `201` with document metadata and extraction counts. |
| `GET` | `/v1/documents` | Cursor-paginated list. |
| `GET` | `/v1/documents/{id}` | Metadata, block/clause counts, latest job. |
| `DELETE` | `/v1/documents/{id}` | Soft delete. |
| `POST` | `/v1/documents/{id}/audit` | `{rules?, language?}` → `202 {job_id}`. `409` if an audit is active. |
| `GET` | `/v1/jobs/{id}` | Status and progress (polling fallback). |
| `GET` | `/v1/jobs/{id}/events` | SSE: `progress`, `done`, `failed`. |
| `GET` | `/v1/documents/{id}/findings` | Clause-grouped findings with decisions. |
| `PATCH` | `/v1/findings/{id}` | `{status: accepted\|rejected\|acknowledged, edited_replacement?}`. |
| `POST` | `/v1/documents/{id}/clauses/{clause_id}/resolve` | `{finding_id}`; accepts one redline and rejects the other candidates. |
| `GET` | `/v1/documents/{id}/export.docx` | Streams tracked-changes DOCX. `409` if unresolved conflicts. |
| `GET` | `/v1/documents/{id}/export.pdf` | Streams annotated PDF. `409` if no accepted redlines. |
| `GET` | `/v1/documents/{id}/pdf` | Original PDF for the client viewer (range requests supported). |

The web app uses the stateless routes, which store nothing on the server:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/analyze` | Multipart document in, full review out. |
| `POST` | `/v1/analyze/jobs` | The same analysis as a job. Returns `202 {job_id}`. |
| `GET`, `DELETE` | `/v1/analyze/jobs/{job_id}` | Poll or cancel a job. |
| `POST` | `/v1/analyze/local/prepare` | On-device stage 1: returns the clause-type batch. |
| `POST` | `/v1/analyze/local/route` | Clause-type logits in, batch for the matching rules out. `batch` is null when no rule applies. |
| `POST` | `/v1/analyze/local/complete` | Rule logits in, full review out. |

A review lists clauses as `{clause, clause_type, requires_review, findings}`.
`clause_type` is `{status, id, title, confidence, matched, requires_review}` with
`status` one of `covered`, `not_covered`, `uncertain`.

Error envelope, consistent with the current API:

```json
{ "error": "clause_too_long", "message": "Clause 12 has 14,201 characters; the limit is 12,000." }
```

Error codes: `unsupported_type`, `too_large`, `encrypted_document`,
`signed_document`, `scanned_pdf`, `parse_failed`, `no_clauses`,
`clause_too_long`, `model_not_ready`, `audit_conflict`, `decision_conflict`,
`unresolved_conflicts`, `no_accepted_redlines`, `export_failed`. On-device only:
`wrong_stage`, `local_clause_too_long`, `local_batch_too_large`.

SSE example:

```text
event: progress
data: {"job_id":"job_01","status":"running","phase":"rules","done":52,"total":68}

event: done
data: {"job_id":"job_01","status":"succeeded","findings":37,"redlines":5}
```

### 8.1 Upload limits

| Limit | Value | Configurable |
|---|---|---|
| File size | 25 MB | `MAX_UPLOAD_BYTES` |
| Clauses | 300 | `MAX_CLAUSES` |
| PDF pages | 200 | `MAX_PDF_PAGES` |
| DOCX zip entries | 2,000 | fixed |
| DOCX uncompressed size | 100 MB | `MAX_DOCX_UNCOMPRESSED_BYTES` |
| Clause characters | 12,000 | `MAX_CLAUSE_CHARS` |

## 9. DOCX pipeline

### 9.1 Ingestion

1. Read the upload into memory (bounded), compute SHA-256, reject encrypted
   packages and digital signatures in v1.
2. Unzip with hard limits on entry count and total uncompressed size; never
   extract to disk; reject path traversal and duplicate `word/document.xml`.
3. Parse `word/document.xml` with `quick-xml`, walking body children in order:
   `w:p`, `w:tbl`, `w:sdt`, `w:sectPr`. Ignore headers, footers, footnotes,
   endnotes, and comments in v1 (surface a UI note if they contain text).
4. For each paragraph, capture:
   - anchor: `p[12]`, `tbl[2]/tr[0]/tc[1]/p[0]`, or `sdt[0]/p[3]`;
   - style name and outline level;
   - numbering (`w:numPr`), including level;
   - text: concatenation of `w:t`, including `w:ins` content, excluding
     `w:delText` (the accepted view);
   - run count and whether the paragraph contains fields, hyperlinks, images,
     or footnotes.
5. Table cells: each cell paragraph is a block with its own anchor; a clause
   never spans cells in v1.
6. Store all blocks, then segment.

### 9.2 Segmentation

Reuse and extend the existing segmented heuristics over blocks instead of raw
text:

- Heading block (style starts with `Heading`, outline level set, short
  all-caps, or trailing colon) merges with the following non-heading block.
  Headings are recorded separately and are never replaced.
- Numbered paragraph starts a clause.
- A list item starts a clause; nested items remain independent in v1.
- Blank paragraphs are separators.
- Consecutive non-heading paragraphs without numbering merge until the next
  numbered/heading block.
- A clause over `MAX_CLAUSE_CHARS` is rejected with `clause_too_long` and its
  anchor; do not silently truncate.

Multi-paragraph clauses are represented by an ordered anchor list. A redline
replaces all body anchors, preserving the heading.

### 9.3 Tracked-change export

This is the core technical risk. Implement against ECMA-376 (§17.13) with a
golden-file test suite.

For each accepted redline:

1. Re-open the original bytes and verify the stored SHA-256, so anchors cannot
   drift.
2. Allocate revision IDs above the maximum existing `w:id`.
3. In every body paragraph of the clause, wrap each text run in:

   ```xml
   <w:del w:id="101" w:author="ClauseGuard" w:date="2026-12-05T10:00:00Z">
     <w:r><w:delText xml:space="preserve">original text</w:delText></w:r>
   </w:del>
   ```

   Convert `w:t` to `w:delText` and preserve `xml:space`. Do not rewrite
   non-text run children (breaks, tabs, drawings); wrap them as-is where valid.
4. Insert the replacement after the deleted content in the first body
   paragraph:

   ```xml
   <w:ins w:id="102" w:author="ClauseGuard" w:date="2026-12-05T10:00:00Z">
     <w:r><w:t xml:space="preserve">fallback text</w:t></w:r>
   </w:ins>
   ```

   Preserve the paragraph properties (`w:pPr`) and the first run's formatting
   (`w:rPr`), sanitized for the new text (drop strike, highlight, and revision
   markers).
5. Multi-paragraph clause: delete content in every body paragraph; insert the
   replacement into the first; mark later paragraph marks deleted
   (`w:pPr/w:rPr/w:del`) so accepting merges them. Do not delete the heading.
6. If the same clause already has a ClauseGuard revision in the source, refuse
   with `revision_conflict` instead of stacking a second replacement.
7. Copy every other zip entry byte-for-byte; rewrite only
   `word/document.xml`. Preserve content types and relationships.
8. Validate the output by re-parsing it: every `w:ins`/`w:del` has
   `id`/`author`/`date`, no nested revisions, `w:del` contains only
   `w:delText`, and the count of revisions equals the accepted redlines.

Non-goals in v1: accepting/rejecting third-party revisions, comments
round-trip, tracked table row deletions, headers/footers, text boxes.

### 9.4 Test fixtures

At minimum: single paragraph, multi-run formatting, numbered list, nested list,
two-column table, heading + body, multi-paragraph clause, pre-existing tracked
change, comment, hyperlink, field, image, section break, encrypted file, zip
bomb, malformed XML. Assertions parse the exported XML; a manual checklist
covers Word 365, Word 2019, LibreOffice, and Google Docs import.

## 10. PDF pipeline

### 10.1 Extraction

- Use `pdfium-render` with a pinned pdfium build. Extract page text with
  character bounding boxes.
- Reconstruct lines by y-coordinate. Reading order is single-column in v1;
  multi-column PDFs may mis-order and are marked low-confidence.
- A page with fewer than 50 extractable characters is treated as scanned;
  reject the document with `scanned_pdf`.
- Treat encrypted or permission-restricted PDFs as `encrypted_document`.
- Detect signature fields and reject annotation export with `signed_document`.

### 10.2 Clause mapping

- Normalize whitespace and search the clause text in the page text.
- Map the matched character range to the union of character rectangles, split
  per line into quad points.
- If no exact match: try sentence-level anchors, then fall back to a page-level
  comment anchored top-right, flagged `anchor_confidence: low`.
- Store page number and normalized rectangles on the clause.

### 10.3 Annotated export

1. Copy the original PDF; never rewrite page content.
2. For each accepted redline, add a `/Highlight` annotation with `/QuadPoints`,
   `/C` (amber), `/T` "ClauseGuard", `/NM` = finding id, `/M` = timestamp, and
   `/Contents` = rule title + replacement (truncated) + citation.
3. Add a `/Text` (sticky note) annotation when the replacement exceeds the
   comment limit.
4. Optionally append a generated summary page (counts, escalations, disclaimer)
   using `printpdf` and merge it with `lopdf`; Phase 3b.
5. Validate: page count unchanged, annotation count equals accepted redlines,
   re-opening with pdfium succeeds.

A Phase 3 spike must confirm `pdfium-render` annotation creation; if it cannot
write annotations, use `lopdf` directly (the fallback in the stack table).

### 10.4 Client viewer

- Serve the original PDF with range requests; render with `pdfjs-dist`.
- Overlay accepted/highlight rectangles from the findings payload.
- Clicking a clause scrolls the viewer to the page and pulses the annotation.
- No client-side PDF editing.

## 11. Audit jobs and performance

- One active audit per API instance, guarded by a global `Semaphore(1)`
  initially. The model is CPU-heavy; oversubscription hurts all jobs.
- The first pass asks one clause-type question per clause. The second asks three
  questions for each rule that applies. Without the type step, 40 clauses and 8
  rules cost 320 calls.
- Per clause, build one prompt state per rule that applies and call
  `predict_batch` once (3 questions per state in one forward pass). Use
  `BatchOptions { batch_size: 8, sort_by_length: true }` as the starting point
  and measure.
- Clauses over 2,500 characters use `predict_long` per state; do not mix them
  into the batch path. If the prompt still exceeds the model window, surface a
  review flag rather than a hard failure.
- Progress is model calls done over model calls expected. The total is an
  estimate of two calls per clause while finding types, and exact once the rules
  start. `phase` is `classify` or `rules`. Emit SSE every 5% or 2 seconds.
- Cancellation is cooperative: check a flag between batches; mark the job
  `cancelled` and discard partial findings.
- On process restart, mark `running` jobs `failed` with `interrupted`; the user
  can retry.
- Performance targets (CPU, 8 cores):

  | Document | Rules | Target |
  |---|---|---|
  | 30 pages / 120 clauses | 8 | P50 < 3 min, P95 < 8 min |
  | 100 pages / 300 clauses | 8 | < 15 min, hard timeout 30 min |

  Current single-inference latency is ~0.4 s; fewer calls and batching are the
  main levers.

  Measured on the 40-clause synthetic contract (`training/bench/contract40.py`,
  8-core CPU, median of 3 alternating runs; full numbers in
  [`training/REPORT.md`](../training/REPORT.md)):

  | Checkpoint | Before (320 calls / 960 rows) | After (clause-type routing) | Calls / rows |
  | --- | ---: | ---: | ---: |
  | `base` (22L fp32, 1,263 MiB) | `157.11 s` | `27.25 s` (`5.8×`) | `85` / `175` |
  | `std-core_cuad_alea-s2` (22L fp32, 1,263 MiB) | `157.01 s` | `18.73 s` (`8.4×`) | `67` / `121` |
  | `small-plain-s0-48k-int8` (10L int8, 110 MiB) | `103.53 s` | `14.39 s` (`10.9×` vs base before) | `68` / `124` |

## 12. Web application

### 12.1 Data flow

- Next.js rewrites `/backend/*` to the Rust API, keeping one origin (no CORS,
  no exposed internal URL). SSE passes through the rewrite.
- Server Components fetch document metadata, findings, and rules for first
  paint. Client Components own decisions, editing, and job progress.
- Mutations use TanStack Query with optimistic updates and rollback.
- Deep links: `/documents/{id}/review?clause={clause_id}&finding={finding_id}`.
- Generated types from the Rust OpenAPI document; CI fails on drift.

### 12.2 Key components

| Component | Responsibility |
|---|---|
| `UploadDropzone` | Drag/drop, type/size validation, multipart upload, progress. |
| `DocumentList` | Status, counts, delete, empty state. |
| `JobProgress` | SSE subscription, cancel, retry, error display. |
| `ClauseOutline` | Ordinal, short title, status badge, filters. |
| `ClauseCard` | Original text, anchors, finding summary, diff preview. |
| `FindingPanel` | Requirement, fallback, citations, accept/reject/edit, conflict choice. |
| `ReplacementEditor` | Textarea with char count, reset to fallback, validation. |
| `ExportDialog` | Accepted counts, unresolved conflicts, escalations, disclaimer checkbox. |
| `PdfViewer` | pdf.js canvas + annotation overlay. |
| `RulesBrowser` | Playbook rules rendered from `/v1/rules`. |

### 12.3 Accessibility and UX rules

- All actions keyboard-reachable; visible focus; no drag-only upload.
- Risk is never conveyed by color alone (label + icon).
- Long operations announce progress via `aria-live`.
- Editing a replacement marks the finding `edited` and counts it as accepted.
- Leaving with unsaved edits prompts a confirm.
- Errors name the clause and the next action, never a raw stack trace.

## 13. Security, privacy, and compliance

Contracts are confidential. Treat every upload as sensitive.

| Area | Requirement |
|---|---|
| Transport | TLS everywhere; HSTS at the proxy. |
| At rest | Encrypted volume or database/object encryption; no plaintext backups. |
| Logs | Never log document text, clause text, or prompts. Log IDs, sizes, durations, error codes. |
| Upload | MIME sniffing, extension allowlist, size caps, zip-bomb caps, XML entity expansion disabled, no disk extraction. |
| PDF | Native parser runs in `spawn_blocking`; move to a separate worker with rlimits in Phase 4. |
| Filenames | Sanitize; RFC 5987 `Content-Disposition`; never use the client filename as a path. |
| Auth | MVP: single-tenant, deploy behind SSO/VPN or reverse-proxy basic auth. Phase 4: OIDC/Auth.js, per-user row isolation. |
| Rate limits | Per-IP upload and audit limits at the proxy; quotas per user later. |
| Retention | Default 30 days for originals/exports; configurable; delete endpoint; scheduled purge. |
| Export | Watermark/footer: "Review aid, not legal advice." |
| Model output | Never auto-apply; require explicit acceptance. |
| Dependencies | Pin pdfium, record licenses (pdfium BSD-3, Laya Apache-2.0, checkpoint license), generate NOTICE. |

India-specific: contracts can contain personal data. Retention, deletion, and
data-residency choices should be reviewed against the DPDP Act, 2023 before a
hosted launch. This is an open question, not a v1 blocker for local use.

## 14. Testing

| Layer | Tests |
|---|---|
| `crates/docs` unit | OOXML read/write, anchor stability, segmentation, tracked-change XML, zip limits, malformed/encrypted/signed inputs, PDF text and rects. |
| Golden files | Exported DOCX unzipped and asserted by XPath/quick-xml; PDF annotation counts and page count. |
| `crates/api` | Route tests with `tower::ServiceExt::oneshot`, repository tests on a test Postgres, job lifecycle, conflict enforcement, export guards. |
| Model | Existing playbook/segment tests; batch-vs-single equivalence within tolerance; long-clause path. |
| Web | Vitest for components and state, Playwright E2E upload → review → export against a deterministic fake engine. |
| Manual QA | Open exports in Word 365, Word 2019, LibreOffice, Google Docs; verify changes are visible and accept/reject works. |
| Load | 100-page DOCX and PDF; memory ceiling; job timeout; cancel. |

Introduce a `MODEL_BACKEND=fake` mode (trait-based inference) so E2E and CI run
without a 1.2 GB checkpoint. Fake results must be deterministic and cover
accept/redline/escalate/conflict. The fake finds clause types by keyword and
covers covered, not covered and uncertain; "ambiguous" in a clause makes it
uncertain.

The server and on-device paths must return the same review. A unit test sends the
same stand-in model through both, and `training/bench/parity.py` repeats the
comparison with a real checkpoint.

## 15. Deployment

```text
docker-compose
├── web        Next.js standalone
├── api        Rust + pdfium + model volume
├── db         Postgres 17
└── volumes    uploads, exports, pgdata
```

- `web` reaches the API at `http://api:8080` via a Next rewrite.
- `api` mounts `./models` read-only; `MODEL_REQUIRED=false` for UI-only dev.
- Migrations run at API start (`sqlx::migrate!`).
- Health: `/health` (liveness) and `/ready` (DB + model + pdfium).
- CI: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`,
  `pnpm lint`, `pnpm typecheck`, `pnpm build`, Docker build. E2E on demand.
- Observability: JSON logs with request/job IDs, Prometheus metrics in Phase 4
  (job duration, inference latency, failure codes), no content.
- Backups: Postgres dump + blob snapshot, encrypted, restoration tested.

Environment variables (new): `DATABASE_URL`, `STORAGE_DIR`, `MAX_UPLOAD_BYTES`,
`MAX_PDF_PAGES`, `MAX_DOCX_UNCOMPRESSED_BYTES`, `WEB_ORIGIN`,
`RETENTION_DAYS`, `MODEL_BACKEND` (`laya` or `fake`).

## 16. Phases and exit criteria

### Phase 0 — Foundation

- [ ] Convert to a Cargo workspace; move the runner to `crates/api`.
- [ ] Scaffold `crates/docs` with fixtures and CI.
- [ ] Add Postgres, migrations, `BlobStore` trait + local implementation.
- [ ] Add OpenAPI generation and the typed client.

Exit: workspace builds, tests pass, DB migrates, no behavior change.

### Phase 1 — DOCX core

- [ ] DOCX ingestion, anchors, segmentation.
- [ ] Persist documents/blocks/clauses.
- [ ] Audit job with progress, cancellation, batch inference.
- [ ] Findings persistence and conflict enforcement.
- [ ] Tracked-change export with golden tests.
- [ ] CLI harness: `cargo run -p api -- docx audit fixtures/sample.docx`.

Exit: a sample DOCX exports with visible tracked changes in Word.

### Phase 2 — Web MVP

- [ ] Next.js app, design system, upload and document list.
- [ ] Job progress over SSE.
- [ ] Review workspace, decisions, conflict resolution, editing.
- [ ] DOCX export download.
- [ ] Fake engine + E2E.

Exit: upload → review → accept → download works end-to-end in a browser.

### Phase 3 — PDF

- [ ] pdfium integration, text extraction, page rendering.
- [ ] Clause mapping and low-confidence handling.
- [ ] Annotation export spike and implementation.
- [ ] pdf.js viewer with overlays.
- [ ] Scanned/encrypted/signed rejection paths.

Exit: PDF upload → annotations visible in Acrobat/Chrome → download.

### Phase 4 — Hardening

- [ ] Auth/OIDC, per-user isolation.
- [ ] Retention, purge, delete flows.
- [ ] Rate limits, worker isolation, backups.
- [ ] Metrics, alerts, runbook.
- [ ] Legal/DPDP review.

Exit: deployable to a hosted environment with real users.

The DOCX tracked-change export is the biggest technical risk. If it proves
unworkable, the fallback is a clean revised copy plus change log, but that
weakens the core promise.

## 17. Success metrics

| Metric | Target |
|---|---|
| Upload → findings, 30-page doc | P50 < 3 min, P95 < 8 min |
| DOCX export correctness | 100% of golden fixtures; manual Word QA passes |
| Review completion, 30-page doc | < 15 min median (validate with users) |
| Job reliability | > 99% non-crash completion |
| Content leakage | Zero document text in logs/metrics |
| Redline acceptance | Tracked as a quality proxy, not an accuracy claim |

## 18. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| No legal-trained checkpoint: generic Laya outputs are not legally meaningful | Critical | Treat as plumbing until a legal checkpoint exists; add an eval set; gate exports behind review; never market accuracy. |
| DOCX tracked changes break in Word | High | Golden fixtures, manual Word/LibreOffice QA, conservative edits, reject signed/encrypted files. |
| Whole-clause redlines disappoint users expecting surgical edits | High | Set expectations in the UI; show the full fallback; add span-level output as a later model project. |
| PDF anchoring in multi-column/table PDFs | Medium | pdfium char bounds, low-confidence flags, page-level fallback; spike early. |
| The type step puts a clause under the wrong topic, so the right rule never runs | High | Run every type above a low threshold; flag low totals for a lawyer; show "not covered" instead of hiding it; tune thresholds on validation data and report the errors. |
| Multiple rules conflict on one clause | Medium | Explicit conflict UI; server-enforced single accepted redline. |
| Confidential data exposure | High | No text logging, encryption, retention, worker isolation, access control. |
| Scope creep into collaboration/e-sign | High | Explicit non-goals; ship DOCX-first. |
| pdfium bundling/licensing | Medium | Pin version, ship license notices, test in Docker early. |

## 19. Open questions

1. **Model quality:** when is a legal-tuned checkpoint available? Without it,
   the product is a demo of plumbing, not a useful redliner.
2. **Redline granularity:** is whole-clause replacement acceptable, or must the
   model produce span-level edits before launch?
3. **PDF scope:** do users need OCR for scanned contracts? If yes, add a
   separate OCR phase and a review queue.
4. **Auth and tenancy:** single-tenant hosted, or multi-tenant SaaS in v1?
5. **Hosting and data residency:** India-hosted VPS, cloud region, or on-prem?
   This affects the DPDP posture.
6. **Retention:** what default do customers expect for contract storage?
7. **Reviewer persona:** founder-first or lawyer-first? This changes the
   default filters and the amount of evidence shown.
8. **Design assets:** logo, brand palette, domain. The spec assumes a neutral
   professional palette until then.
9. **Existing revisions:** should v1 support documents that already contain
   third-party tracked changes? Currently an export guard, not a merge feature.
10. **Pricing/business model:** not required to build, but it determines
    whether quotas and billing enter Phase 4.

## 20. Immediate next steps

1. Review this spec and settle the open questions that block Phase 1
   (redline granularity, auth/tenancy, hosting).
2. Approve the workspace migration and the `crates/docs` boundary.
3. Build Phase 1 against synthetic fixtures, not real contracts.
4. Run a Word compatibility spike before the web UI exists.
