import { ApiError } from "./errors";
import { MOCK_PLAYBOOK, MOCK_RULE_BY_ID } from "./mock-playbook";
import { withResolvedConflict, withUpdatedFinding } from "./review";
import type {
  AuditJob,
  Clause,
  ClauseGroup,
  ClauseTyping,
  Decision,
  Document,
  Finding,
  FindingPatch,
  Language,
  Playbook,
  ReviewPayload,
  Risk,
} from "./types";

/**
 * In-memory mock of the ClauseGuard API. Fixture data is realistic enough to
 * exercise the review states: accept, redline, escalate, an edited replacement,
 * two rules redlining one clause with different fallbacks, a clause no rule
 * covers, and a clause of uncertain type.
 */

const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
const AUDIT_TICK_MS = 550;
const HOUR = 3_600_000;
const NOW = Date.now();

const iso = (offsetMs: number) => new Date(NOW - offsetMs).toISOString();

const RISK_SCORES: Record<Risk, number> = {
  low: 0.2,
  medium: 0.5,
  high: 0.75,
  critical: 0.95,
};

interface ClauseSeed {
  ordinal: number;
  title: string;
  text: string;
  anchors: string[];
  headingAnchors?: string[];
}

function makeClauses(
  documentId: string,
  language: Language,
  seeds: ClauseSeed[],
): Clause[] {
  return seeds.map((seed) => ({
    id: `clause_${documentId}_${seed.ordinal}`,
    documentId,
    ordinal: seed.ordinal,
    title: seed.title,
    language,
    anchorStart: seed.anchors[0] ?? "",
    anchorEnd: seed.anchors[seed.anchors.length - 1] ?? "",
    bodyAnchors: seed.anchors,
    headingAnchors: seed.headingAnchors ?? [],
    text: seed.text,
    charCount: seed.text.length,
    pdf: null,
  }));
}

function clauseAt(clauses: Clause[], ordinal: number): Clause {
  const clause = clauses.find((item) => item.ordinal === ordinal);
  if (!clause) throw new Error(`Mock fixture is missing clause ${ordinal}`);
  return clause;
}

interface FindingSeed {
  clause: Clause;
  ruleId: string;
  decision: Decision;
  confidence: number;
  requiresReview?: boolean;
}

function makeFinding(jobId: string, seed: FindingSeed): Finding {
  const rule = MOCK_RULE_BY_ID.get(seed.ruleId);
  if (!rule) throw new Error(`Mock fixture references unknown rule ${seed.ruleId}`);
  const requiresReview = seed.requiresReview ?? seed.decision === "escalate";
  return {
    id: `fnd_${seed.clause.id}_${seed.ruleId}`,
    jobId,
    clauseId: seed.clause.id,
    ruleId: rule.id,
    ruleTitle: rule.title,
    issue: rule.issue,
    decision: seed.decision,
    risk: rule.risk[seed.decision],
    riskScore: RISK_SCORES[rule.risk[seed.decision]],
    review: requiresReview,
    requiresReview,
    confidence: seed.confidence,
    actionProbability: Math.min(0.99, seed.confidence + 0.03),
    replacement:
      seed.decision === "redline" ? (rule.fallback.en ?? null) : null,
    citations: rule.citations,
    status: "open",
    editedReplacement: null,
    decidedAt: null,
  };
}

/** The types of the rules that ran, sharing one plausible confidence. */
function typingFor(findings: Finding[], uncertain: boolean): ClauseTyping {
  const confidence = uncertain ? 0.31 : 0.93;
  const matched = findings.map((finding) => {
    const title =
      MOCK_RULE_BY_ID.get(finding.ruleId)?.clauseType ?? finding.issue;
    return {
      id: finding.issue,
      title,
      probability: confidence / findings.length,
    };
  });
  const top = matched[0];
  return {
    status: uncertain ? "uncertain" : top ? "covered" : "not_covered",
    id: top?.id ?? "other",
    title: top?.title ?? "Not covered",
    confidence: top?.probability ?? confidence,
    matched,
  };
}

function buildGroups(
  clauses: Clause[],
  findings: Finding[],
  uncertainOrdinals: number[] = [],
): ClauseGroup[] {
  return clauses.map((clause) => {
    const own = findings.filter((finding) => finding.clauseId === clause.id);
    return {
      clause,
      clauseType: typingFor(own, uncertainOrdinals.includes(clause.ordinal)),
      findings: own,
    };
  });
}

/** One check for each clause's type, then one for each rule that ran. */
function modelChecks(clauses: number, findings: number): number {
  return clauses + findings;
}

// ---------------------------------------------------------------------------
// Fixture: vendor services agreement (DOCX, English)
// ---------------------------------------------------------------------------

const VENDOR_ID = "doc_vendor_01";
const VENDOR_JOB_ID = "job_vendor_2026_11";

const vendorClauses = makeClauses(VENDOR_ID, "en", [
  {
    ordinal: 1,
    title: "Limitation of liability and indemnity",
    text: "Supplier shall indemnify, defend and hold harmless Customer and its affiliates from and against any and all losses, claims, damages, costs and expenses arising out of or in connection with the Services, including any claim resulting from Customer's own negligence. Customer's aggregate liability under this Agreement shall be unlimited.",
    anchors: ["p[6]"],
    headingAnchors: ["p[5]"],
  },
  {
    ordinal: 2,
    title: "Payment terms",
    text: "Customer shall pay each invoice within ninety (90) days of receipt. Supplier may suspend the Services if any invoice remains unpaid for seven (7) days after the due date. All fees are non-refundable.",
    anchors: ["p[8]", "p[9]"],
    headingAnchors: ["p[7]"],
  },
  {
    ordinal: 3,
    title: "Term and termination",
    text: "Either party may terminate this Agreement immediately on written notice if the other party commits a material breach, without any opportunity to cure. Customer may not terminate this Agreement for convenience.",
    anchors: ["p[11]"],
    headingAnchors: ["p[10]"],
  },
  {
    ordinal: 4,
    title: "Data protection",
    text: "Supplier may transfer Customer personal data outside India and process it for any business purpose it considers appropriate. Supplier will maintain commercially reasonable security measures and will notify Customer of a breach within thirty (30) days.",
    anchors: ["p[13]", "p[14]"],
    headingAnchors: ["p[12]"],
  },
  {
    ordinal: 5,
    title: "Intellectual property",
    text: "All intellectual property rights in the deliverables, including Supplier's pre-existing tools, templates and know-how, shall vest exclusively in Customer upon creation.",
    anchors: ["p[16]"],
    headingAnchors: ["p[15]"],
  },
  {
    ordinal: 6,
    title: "Dispute resolution",
    text: "Any dispute arising out of or in connection with this Agreement shall be referred to arbitration in Singapore under the SIAC Rules. The seat and venue of the arbitration shall be Singapore.",
    anchors: ["p[18]", "p[19]"],
    headingAnchors: ["p[17]"],
  },
  {
    ordinal: 7,
    title: "Fees and expenses",
    text: "All fees are exclusive of applicable taxes. Customer shall reimburse Supplier for reasonable travel and out-of-pocket expenses incurred in connection with the Services, subject to Customer's prior written approval.",
    anchors: ["tbl[1]/tr[0]/tc[1]/p[0]"],
    headingAnchors: ["p[20]"],
  },
  {
    ordinal: 8,
    title: "Notices",
    text: "Notices must be in writing and delivered by hand, registered post or email to the addresses set out in the signature block. Notice by email is effective on transmission.",
    anchors: ["p[22]"],
    headingAnchors: ["p[21]"],
  },
  {
    ordinal: 9,
    title: "Continuing arrangement",
    text: "The arrangement described in Annexure C shall continue on the same footing, and any adjustment falling due under it shall be dealt with as the parties have customarily done.",
    anchors: ["p[24]"],
    headingAnchors: ["p[23]"],
  },
]);

const vendorFindings: Finding[] = [
  // Two rules propose different whole-clause replacements for clause 1: the
  // user must choose one. This is the conflict fixture.
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 1),
    ruleId: "liability_cap",
    decision: "redline",
    confidence: 0.88,
  }),
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 1),
    ruleId: "indemnity",
    decision: "redline",
    confidence: 0.74,
  }),
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 2),
    ruleId: "payment",
    decision: "redline",
    confidence: 0.91,
  }),
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 3),
    ruleId: "termination",
    decision: "redline",
    confidence: 0.83,
  }),
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 4),
    ruleId: "data_protection",
    decision: "escalate",
    confidence: 0.52,
    requiresReview: true,
  }),
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 5),
    ruleId: "ip_ownership",
    decision: "redline",
    confidence: 0.79,
  }),
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 6),
    ruleId: "dispute_resolution",
    decision: "redline",
    confidence: 0.86,
  }),
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 7),
    ruleId: "payment",
    decision: "accept",
    confidence: 0.94,
  }),
  // The type of clause 9 is uncertain. The likeliest rule still ran and says
  // accept, and the clause stays flagged all the same.
  makeFinding(VENDOR_JOB_ID, {
    clause: clauseAt(vendorClauses, 9),
    ruleId: "payment",
    decision: "accept",
    confidence: 0.58,
  }),
];

const vendorJob: AuditJob = {
  id: VENDOR_JOB_ID,
  documentId: VENDOR_ID,
  kind: "audit",
  status: "succeeded",
  rules: MOCK_PLAYBOOK.rules.map((rule) => rule.id),
  totalSteps: modelChecks(vendorClauses.length, vendorFindings.length),
  doneSteps: modelChecks(vendorClauses.length, vendorFindings.length),
  errorCode: null,
  errorMessage: null,
  startedAt: iso(26 * HOUR),
  finishedAt: iso(26 * HOUR - 4 * 60_000),
};

const vendorDocument: Document = {
  id: VENDOR_ID,
  filename: "vendor-services-agreement.docx",
  kind: "docx",
  sizeBytes: 48_213,
  sha256:
    "9f2c41b7d3a85e6c0b4f19a2d7e83c5b1a6f90d2e4c7b8a3f5d1e6c9b0a4f7d2",
  language: "en",
  status: "ready",
  clauseCount: vendorClauses.length,
  playbookVersion: MOCK_PLAYBOOK.version,
  createdAt: iso(26 * HOUR),
  latestJobId: vendorJob.id,
  errorCode: null,
  errorMessage: null,
};

// ---------------------------------------------------------------------------
// Fixture: employment offer letter (PDF, English)
// ---------------------------------------------------------------------------

const EMPLOYMENT_ID = "doc_employment_02";
const EMPLOYMENT_JOB_ID = "job_employment_2026_11";

const employmentClauses = makeClauses(EMPLOYMENT_ID, "en", [
  {
    ordinal: 1,
    title: "Appointment and duties",
    text: "The Employee shall serve as Senior Product Counsel and shall perform such duties as may be assigned by the Company from time to time. The Employee shall devote their full working time to the Company.",
    anchors: ["page[1]/line[4]", "page[1]/line[5]"],
    headingAnchors: ["page[1]/line[3]"],
  },
  {
    ordinal: 2,
    title: "Term and termination",
    text: "The Company may terminate the Employee's employment at any time, with or without cause, and without notice or severance. The Employee may resign with seven (7) days' notice.",
    anchors: ["page[2]/line[8]"],
    headingAnchors: ["page[2]/line[7]"],
  },
  {
    ordinal: 3,
    title: "Compensation",
    text: "The Employee shall receive a fixed salary of INR 24,00,000 per annum, payable monthly in arrears, subject to applicable deductions and taxes.",
    anchors: ["page[2]/line[12]"],
    headingAnchors: ["page[2]/line[11]"],
  },
  {
    ordinal: 4,
    title: "Post-employment restraint",
    text: "For a period of two (2) years after termination, the Employee shall not engage in any business that competes with the Company anywhere in India, and shall not solicit any customer, client or employee of the Company.",
    anchors: ["page[3]/line[3]", "page[3]/line[4]"],
    headingAnchors: ["page[3]/line[2]"],
  },
  {
    ordinal: 5,
    title: "Intellectual property",
    text: "All inventions, discoveries, works of authorship and improvements created by the Employee, whether or not during working hours and whether or not related to the Company's business, shall be the sole and exclusive property of the Company.",
    anchors: ["page[4]/line[6]"],
    headingAnchors: ["page[4]/line[5]"],
  },
  {
    ordinal: 6,
    title: "Data protection",
    text: "The Company may process the Employee's personal data for any purpose it considers necessary and may share it with third parties without further notice or consent.",
    anchors: ["page[5]/line[9]"],
    headingAnchors: ["page[5]/line[8]"],
  },
]);

const employmentFindings: Finding[] = [
  makeFinding(EMPLOYMENT_JOB_ID, {
    clause: clauseAt(employmentClauses, 2),
    ruleId: "termination",
    decision: "escalate",
    confidence: 0.68,
    requiresReview: true,
  }),
  makeFinding(EMPLOYMENT_JOB_ID, {
    clause: clauseAt(employmentClauses, 3),
    ruleId: "payment",
    decision: "accept",
    confidence: 0.95,
  }),
  makeFinding(EMPLOYMENT_JOB_ID, {
    clause: clauseAt(employmentClauses, 4),
    ruleId: "employment_noncompete",
    decision: "redline",
    confidence: 0.9,
    requiresReview: true,
  }),
  makeFinding(EMPLOYMENT_JOB_ID, {
    clause: clauseAt(employmentClauses, 5),
    ruleId: "ip_ownership",
    decision: "redline",
    confidence: 0.86,
  }),
  makeFinding(EMPLOYMENT_JOB_ID, {
    clause: clauseAt(employmentClauses, 6),
    ruleId: "data_protection",
    decision: "redline",
    confidence: 0.64,
  }),
];

const employmentJob: AuditJob = {
  id: EMPLOYMENT_JOB_ID,
  documentId: EMPLOYMENT_ID,
  kind: "audit",
  status: "succeeded",
  rules: MOCK_PLAYBOOK.rules.map((rule) => rule.id),
  totalSteps: modelChecks(employmentClauses.length, employmentFindings.length),
  doneSteps: modelChecks(employmentClauses.length, employmentFindings.length),
  errorCode: null,
  errorMessage: null,
  startedAt: iso(3 * HOUR),
  finishedAt: iso(3 * HOUR - 2 * 60_000),
};

const employmentDocument: Document = {
  id: EMPLOYMENT_ID,
  filename: "employment-offer-letter.pdf",
  kind: "pdf",
  sizeBytes: 128_440,
  sha256:
    "4b8e2f1c9d7a65e3f0c4b8a2d6e1f9c5a7b3d0e8f2c6a4b1d9e7f5c3a0b8d6e2",
  language: "en",
  status: "ready",
  clauseCount: employmentClauses.length,
  playbookVersion: MOCK_PLAYBOOK.version,
  createdAt: iso(3 * HOUR),
  latestJobId: employmentJob.id,
  errorCode: null,
  errorMessage: null,
};

// ---------------------------------------------------------------------------
// Store and mock API
// ---------------------------------------------------------------------------

interface MockStore {
  documents: Document[];
  payloads: Map<string, ReviewPayload>;
  jobs: Map<string, AuditJob>;
}

const PLAYBOOK_REF = {
  version: MOCK_PLAYBOOK.version,
  jurisdiction: MOCK_PLAYBOOK.jurisdiction,
  disclaimer: MOCK_PLAYBOOK.disclaimer,
};

const store: MockStore = {
  documents: [employmentDocument, vendorDocument],
  payloads: new Map([
    [
      VENDOR_ID,
      {
        document: vendorDocument,
        job: vendorJob,
        model: "fake-inference",
        playbook: PLAYBOOK_REF,
        rules: MOCK_PLAYBOOK.rules,
        groups: buildGroups(vendorClauses, vendorFindings, [9]),
      },
    ],
    [
      EMPLOYMENT_ID,
      {
        document: employmentDocument,
        job: employmentJob,
        model: "fake-inference",
        playbook: PLAYBOOK_REF,
        rules: MOCK_PLAYBOOK.rules,
        groups: buildGroups(employmentClauses, employmentFindings),
      },
    ],
  ]),
  jobs: new Map([
    [vendorJob.id, vendorJob],
    [employmentJob.id, employmentJob],
  ]),
};

function delay(ms: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, ms);
  });
}

function newId(): string {
  return crypto.randomUUID().replaceAll("-", "").slice(0, 12);
}

function simulateAudit(document: Document, job: AuditJob): void {
  document.status = "auditing";
  job.status = "running";
  job.startedAt = new Date().toISOString();
  const step = Math.max(1, Math.ceil(job.totalSteps / 8));
  const timer = setInterval(() => {
    job.doneSteps = Math.min(job.totalSteps, job.doneSteps + step);
    if (job.doneSteps < job.totalSteps) return;
    clearInterval(timer);
    job.status = "succeeded";
    job.finishedAt = new Date().toISOString();
    document.status = "ready";
  }, AUDIT_TICK_MS);
}

export async function mockListDocuments(): Promise<Document[]> {
  await delay(60);
  return [...store.documents]
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt))
    .map((document) => ({ ...document }));
}

export async function mockGetPlaybook(): Promise<Playbook> {
  await delay(60);
  return structuredClone(MOCK_PLAYBOOK);
}

export async function mockGetFindings(
  documentId: string,
): Promise<ReviewPayload> {
  await delay(80);
  const payload = store.payloads.get(documentId);
  if (!payload) {
    throw new ApiError(
      "not_found",
      "This document is not in the mock store. Refresh the document list and try again.",
    );
  }
  return structuredClone(payload);
}

export async function mockGetJob(jobId: string): Promise<AuditJob> {
  await delay(50);
  const job = store.jobs.get(jobId);
  if (!job) throw new ApiError("not_found", `No job ${jobId}.`);
  return { ...job };
}

export async function mockPatchFinding(
  findingId: string,
  patch: FindingPatch,
): Promise<Finding> {
  await delay(140);
  for (const [documentId, payload] of store.payloads) {
    if (
      !payload.groups.some((group) =>
        group.findings.some((finding) => finding.id === findingId),
      )
    ) {
      continue;
    }
    const next = withUpdatedFinding(payload, findingId, patch);
    store.payloads.set(documentId, next);
    const updated = next.groups
      .flatMap((group) => group.findings)
      .find((finding) => finding.id === findingId);
    if (!updated) break;
    return { ...updated };
  }
  throw new ApiError("not_found", `No finding ${findingId}.`);
}

export async function mockResolveConflict(
  clauseId: string,
  findingId: string,
): Promise<ReviewPayload> {
  await delay(160);
  for (const [documentId, payload] of store.payloads) {
    if (!payload.groups.some((group) => group.clause.id === clauseId)) continue;
    const next = withResolvedConflict(payload, clauseId, findingId);
    store.payloads.set(documentId, next);
    return structuredClone(next);
  }
  throw new ApiError("not_found", `No clause ${clauseId}.`);
}

export async function mockUploadDocument(file: File): Promise<Document> {
  await delay(220);
  const name = file.name.toLowerCase();
  if (!name.endsWith(".docx") && !name.endsWith(".pdf")) {
    throw new ApiError(
      "unsupported_type",
      `${file.name}: upload a .docx or .pdf file.`,
    );
  }
  if (file.size > MAX_UPLOAD_BYTES) {
    throw new ApiError(
      "too_large",
      `${file.name} is over the 25 MB limit. Split the contract or remove embedded images.`,
    );
  }

  const sourceId = name.endsWith(".pdf") ? EMPLOYMENT_ID : VENDOR_ID;
  const source = store.payloads.get(sourceId);
  if (!source) throw new Error("Mock fixture is missing.");

  const documentId = `doc_${newId()}`;
  const jobId = `job_${newId()}`;
  const job: AuditJob = {
    id: jobId,
    documentId,
    kind: "audit",
    status: "queued",
    rules: MOCK_PLAYBOOK.rules.map((rule) => rule.id),
    totalSteps: modelChecks(
      source.groups.length,
      source.groups.flatMap((group) => group.findings).length,
    ),
    doneSteps: 0,
    errorCode: null,
    errorMessage: null,
    startedAt: null,
    finishedAt: null,
  };

  const document: Document = {
    id: documentId,
    filename: file.name,
    kind: name.endsWith(".pdf") ? "pdf" : "docx",
    sizeBytes: file.size,
    sha256: "0".repeat(64),
    language: "en",
    status: "auditing",
    clauseCount: source.groups.length,
    playbookVersion: MOCK_PLAYBOOK.version,
    createdAt: new Date().toISOString(),
    latestJobId: jobId,
    errorCode: null,
    errorMessage: null,
  };

  const clone = structuredClone(source);
  const payload: ReviewPayload = {
    ...clone,
    document,
    job,
    model: "fake-inference",
    groups: clone.groups.map((group) => ({
      ...group,
      clause: { ...group.clause, documentId },
      findings: group.findings.map((finding) => ({
        ...finding,
        jobId,
        status: "open",
        editedReplacement: null,
        decidedAt: null,
      })),
    })),
  };

  store.documents.unshift(document);
  store.jobs.set(jobId, job);
  store.payloads.set(documentId, payload);
  simulateAudit(document, job);

  return { ...document };
}
