import { test, expect, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import path from "node:path";

import { docx } from "./docx";

const fixture = path.join(__dirname, "fixtures", "contract.docx");
const pdfFixture = path.join(__dirname, "fixtures", "contract.pdf");

function collectErrors(page: Page): string[] {
  const errors: string[] = [];
  page.on("pageerror", (error) => errors.push(String(error)));
  page.on("console", (message) => {
    // A missing favicon is not an application error.
    if (message.type() === "error" && !message.text().includes("404")) {
      errors.push(message.text());
    }
  });
  return errors;
}

/** Every test uses the server path unless it opts in to a fake WebGPU. */
test.beforeEach(async ({ page }) => {
  await page.addInitScript(() => {
    Reflect.deleteProperty(Navigator.prototype, "gpu");
  });
});

async function upload(page: Page, file: string | {
  name: string;
  mimeType: string;
  buffer: Buffer;
}): Promise<void> {
  const chooserPromise = page.waitForEvent("filechooser");
  await page.getByRole("button", { name: /^Choose file$/ }).click();
  const chooser = await chooserPromise;
  await chooser.setFiles(file);
}

test("rejects an unsupported upload before calling the API", async ({ page }) => {
  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Contracts", exact: true }),
  ).toBeVisible();
  await upload(page, {
    name: "notes.txt",
    mimeType: "text/plain",
    buffer: Buffer.from("not a contract"),
  });
  await expect(
    page.getByText("Only .docx and .pdf files are supported"),
  ).toBeVisible();
});

test("renders the playbook", async ({ page }) => {
  await page.goto("/rules");
  await expect(page.getByText("Liability cap").first()).toBeVisible();
  await expect(page.getByText("Employment non-compete").first()).toBeVisible();
  await page.getByText("Citations (1)").first().click();
  await expect(
    page.getByText("Indian Contract Act, 1872").first(),
  ).toBeVisible();
});

test("upload, analyze, decide, reload, export", async ({ page }) => {
  const errors = collectErrors(page);

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Contracts", exact: true }),
  ).toBeVisible();
  await upload(page, fixture);
  await expect(page).toHaveURL(/\/documents\/[^/]+\/review/, {
    timeout: 60_000,
  });
  await expect(page.getByText(/\d+ of \d+ clauses decided/)).toBeVisible({
    timeout: 60_000,
  });
  await expect(page.getByText("1. LIABILITY").first()).toBeVisible();
  await expect(page.getByText("2. PAYMENT").first()).toBeVisible();

  const clauseButtons = page
    .getByRole("navigation", { name: "Clauses" })
    .getByRole("button");
  await expect(clauseButtons).toHaveCount(2);
  // Live API ordinals are zero-based; the UI must show clause 1, not clause 0.
  await expect(clauseButtons.first()).not.toContainText("0");

  await decideFixture(page);

  await expect(
    page.getByRole("button", { name: /Export redline/i }),
  ).toBeEnabled();

  // The browser is the source of truth: decisions survive a reload.
  await page.reload();
  await expect(page.getByText(/\d+ of \d+ clauses decided/)).toBeVisible({
    timeout: 60_000,
  });
  await expect(page.getByText("1. LIABILITY").first()).toBeVisible();
  await expect(
    page.getByRole("button", { name: /Export redline/i }),
  ).toBeEnabled();

  await page.getByRole("button", { name: /Export redline/i }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await expect(dialog.locator("dd").first()).toHaveText("1");
  await page.getByRole("checkbox").check();

  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: /Download \.docx/i }).click();
  const download = await downloadPromise;
  const file = await download.path();
  expect(file).toBeTruthy();
  const bytes = await readFile(file as string);
  expect(bytes.subarray(0, 2).toString("latin1")).toBe("PK");
  expect(bytes.length).toBeGreaterThan(500);
  expect(download.suggestedFilename()).toMatch(/-redline\.docx$/);

  await page.getByRole("button", { name: "Cancel" }).click();
  await page.getByRole("link", { name: /Back to contracts/i }).click();
  await expect(page.getByText("contract.docx").first()).toBeVisible();

  await page.getByRole("button", { name: "Delete contract.docx" }).click();
  const deleteDialog = page.getByRole("dialog", {
    name: /Delete this contract/i,
  });
  await expect(deleteDialog).toBeVisible();
  await deleteDialog
    .getByRole("button", { name: "Delete contract" })
    .click();
  await expect(page.getByText("No reviews yet")).toBeVisible();
  await page.reload();
  await expect(page.getByText("No reviews yet")).toBeVisible();

  expect(errors).toEqual([]);
});

test("upload, review, and export a PDF with highlighted redlines", async ({
  page,
}) => {
  const errors = collectErrors(page);

  await page.goto("/");
  await expect(
    page.getByRole("heading", { name: "Contracts", exact: true }),
  ).toBeVisible();
  await upload(page, pdfFixture);
  await expect(page).toHaveURL(/\/documents\/[^/]+\/review/, {
    timeout: 60_000,
  });
  await expect(page.getByText(/\d+ of \d+ clauses decided/)).toBeVisible({
    timeout: 60_000,
  });
  await expect(page.getByText("1. LIABILITY").first()).toBeVisible();
  await expect(page.getByText("2. PAYMENT").first()).toBeVisible();
  await expect(page.getByTitle("Original PDF")).toBeVisible();

  const clauseButtons = page
    .getByRole("navigation", { name: "Clauses" })
    .getByRole("button");
  await decideFixture(page);

  await expect(
    page.getByRole("button", { name: /Export redline/i }),
  ).toBeEnabled();

  await page.getByRole("button", { name: /Export redline/i }).click();
  const dialog = page.getByRole("dialog");
  await expect(dialog).toBeVisible();
  await page.getByRole("checkbox").check();

  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: /Download \.pdf/i }).click();
  const download = await downloadPromise;
  const file = await download.path();
  expect(file).toBeTruthy();
  const bytes = await readFile(file as string);
  expect(bytes.subarray(0, 5).toString("latin1")).toBe("%PDF-");
  expect(bytes.length).toBeGreaterThan(500);
  expect(bytes.includes(Buffer.from("/Highlight"))).toBe(true);
  expect(download.suggestedFilename()).toMatch(/-redline\.pdf$/);

  expect(errors).toEqual([]);
});

/** The first fixture clause gets a redline and the second an escalation. */
async function decideFixture(page: Page): Promise<void> {
  const clauseButtons = page
    .getByRole("navigation", { name: "Clauses" })
    .getByRole("button");
  await clauseButtons.nth(0).click();
  await page.getByRole("button", { name: "Accept replacement" }).click();
  await clauseButtons.nth(1).click();
  await page.getByRole("button", { name: "Acknowledge escalation" }).click();
  await expect(page.getByText("2 of 2 clauses decided")).toBeVisible();
}

const CLAUSES: [string, string][] = [
  ["FEES", "Customer shall pay each undisputed invoice within ninety days."],
  [
    "LATE FEES",
    // The fake model answers "redline" to both rules for exactly this text.
    "Payment after 12 days bears interest and the liability of Supplier is unlimited.",
  ],
  ["ARRANGEMENT", "The ambiguous arrangement continues as agreed."],
  ["COUNTERPARTS", "This Agreement may be executed in counterparts."],
];

test("shows each clause's type and never accepts an unchecked clause", async ({
  page,
}) => {
  const errors = collectErrors(page);
  await page.goto("/");
  await upload(page, docx("types.docx", CLAUSES));
  await expect(page).toHaveURL(/\/documents\/[^/]+\/review/, {
    timeout: 60_000,
  });

  const outline = page.getByRole("navigation", { name: "Clauses" });
  const clauseButtons = outline.getByRole("button");
  const card = page.locator("#review-panel-clause");
  const findings = page.locator("#review-panel-findings");
  await expect(clauseButtons).toHaveCount(4);

  // A payment clause runs the payment rule only.
  await clauseButtons.nth(0).click();
  await expect(card.getByText(/^Payment · 92%/)).toBeVisible();
  await expect(findings.getByText("1 finding", { exact: false })).toBeVisible();
  await expect(findings.getByText("Payment terms")).toBeVisible();
  await expect(findings.getByText("Liability cap")).toHaveCount(0);

  // A mixed clause runs both rules.
  await clauseButtons.nth(1).click();
  await expect(card.getByText(/^Liability · 46%/)).toBeVisible();
  await expect(card.getByText(/^Payment · 46%/)).toBeVisible();
  await expect(findings.getByText("2 findings", { exact: false })).toBeVisible();

  // An uncertain clause is flagged for a lawyer.
  await clauseButtons.nth(2).click();
  await expect(clauseButtons.nth(2)).toContainText("Type uncertain");
  await expect(clauseButtons.nth(2)).not.toContainText("Reviewed");
  await expect(card.getByText(/^Best guess: .+ · 11%/)).toBeVisible();
  for (const pane of [card, findings]) {
    await expect(
      pane.getByText("Clause type uncertain – lawyer review needed."),
    ).toBeVisible();
  }

  // A clause outside the playbook says so, and does not read as accepted.
  await clauseButtons.nth(3).click();
  await expect(clauseButtons.nth(3)).toContainText("Not covered");
  for (const pane of [card, findings]) {
    await expect(
      pane.getByText("it has been neither checked nor accepted", {
        exact: false,
      }),
    ).toBeVisible();
  }

  // Only the two checked clauses can count towards the decisions.
  await expect(page.getByText(/^\d of 2 clauses decided$/)).toBeVisible();

  await page.getByRole("button", { name: "Not covered", exact: true }).click();
  await expect(clauseButtons).toHaveCount(1);
  await expect(clauseButtons.first()).toContainText("COUNTERPARTS");
  await page.getByRole("button", { name: "Escalated", exact: true }).click();
  await expect(outline.getByText("3. ARRANGEMENT")).toBeVisible();
  await expect(outline.getByText("4. COUNTERPARTS")).toHaveCount(0);

  // The export dialog lists what still needs a lawyer.
  await page.getByRole("button", { name: "All", exact: true }).click();
  await clauseButtons.nth(1).click();
  const exportButton = page.getByRole("button", { name: /Export redline/i });
  await expect(exportButton).toBeDisabled();
  await page
    .getByRole("radio", { name: /Choose this replacement/i })
    .first()
    .check();
  await page
    .getByRole("button", { name: /Apply selected replacement/i })
    .click();
  await expect(exportButton).toBeEnabled();
  await exportButton.click();
  const dialog = page.getByRole("dialog");
  await expect(dialog.getByText("1 clause of uncertain type")).toBeVisible();
  await expect(dialog.getByText("1 clause not covered")).toBeVisible();
  await dialog.getByRole("button", { name: /3\. ARRANGEMENT/ }).click();
  await expect(card.getByText("3. ARRANGEMENT").first()).toBeVisible();

  expect(errors).toEqual([]);
});

test("opens a review saved before clause types existed", async ({ page }) => {
  await page.goto("/");
  await upload(page, docx("old.docx", CLAUSES));
  await expect(page).toHaveURL(/\/documents\/[^/]+\/review/, {
    timeout: 60_000,
  });
  await expect(page.getByText("1. FEES").first()).toBeVisible();

  await page.evaluate(
    () =>
      new Promise<void>((resolve, reject) => {
        const open = indexedDB.open("clauseguard-local");
        open.onerror = () => reject(open.error);
        open.onsuccess = () => {
          const tx = open.result.transaction("documents", "readwrite");
          const store = tx.objectStore("documents");
          const all = store.getAll();
          all.onsuccess = () => {
            for (const record of all.result) {
              for (const group of record.groups) delete group.clauseType;
              store.put(record);
            }
          };
          tx.oncomplete = () => {
            open.result.close();
            resolve();
          };
          tx.onerror = () => reject(tx.error);
        };
      }),
  );
  await page.reload();
  await expect(page.getByText("1. FEES").first()).toBeVisible();
  await expect(page.getByText(/^\d of 2 clauses decided$/)).toBeVisible();
  await expect(page.getByText("Type uncertain")).toHaveCount(0);
});

// ---------------------------------------------------------------------------
// On-device path. The real worker file runs; only ONNX Runtime, the model file
// and the three API routes are stand-ins.
// ---------------------------------------------------------------------------

const TYPE_LOGIT = 1;
const RULE_LOGIT = 2;

/** Little-endian i64 values, as the API sends them. */
function int64(values: number[]): string {
  return Buffer.from(
    new BigInt64Array(values.map((value) => BigInt(value))).buffer,
  ).toString("base64");
}

/** A batch whose token ids say which stage it belongs to. */
function batch(rows: number, token: number) {
  return {
    count: rows,
    sequence_length: 1,
    marker_count: 2,
    input_ids: int64(Array(rows).fill(token)),
    attention_mask: int64(Array(rows).fill(1)),
    marker_pos: int64(Array(rows * 2).fill(0)),
    marker_mask: Buffer.alloc(rows * 2, 1).toString("base64"),
    qtype: int64(Array(rows).fill(0)),
    marker_counts: Array(rows).fill(2),
  };
}

/** ONNX Runtime stand-in: each logit is the row's token id. */
function ortStub(hangOnRules: boolean): string {
  return `
    self.ort = {
      env: { wasm: {} },
      Tensor: class { constructor(type, data, dims) { this.data = data; this.dims = dims; } },
      InferenceSession: {
        async create() {
          await fetch("/e2e/session-created");
          return {
            async run(feeds) {
              const token = Number(feeds.input_ids.data[0]);
              if (${hangOnRules} && token === ${RULE_LOGIT}) await new Promise(() => {});
              return {
                logits: { data: new Float32Array(2).fill(token), dims: [1, 2] },
                act_logits: { data: new Float32Array(2).fill(token), dims: [1, 2] },
              };
            },
          };
        },
      },
    };`;
}

const DEVICE_DOCUMENT = {
  sha256: "0".repeat(64),
  kind: "docx",
  language: "en",
  blocks: 2,
  clauses: 2,
  model: "Laya fp16 (on-device)",
  playbook_version: 2,
};

function typedClause(ordinal: number, status: string, title: string) {
  return {
    clause: {
      id: `clause-${ordinal}`,
      ordinal,
      heading_anchors: [],
      body_anchors: [`p[${ordinal}]`],
      text: `${ordinal + 1}. CLAUSE\nText.`,
    },
    clause_type: {
      status,
      id: "other",
      title,
      confidence: 0.9,
      matched: [],
      requires_review: status === "uncertain",
    },
    requires_review: status === "uncertain",
    findings: [],
  };
}

async function deviceSetup(
  page: Page,
  options: { rules: boolean; hangOnRules?: boolean },
) {
  const seen = {
    sessions: 0,
    modelDownloads: 0,
    workers: 0,
    openWorkers: 0,
    calls: [] as { path: string; body: { batch_id: string; logits: number[] } }[],
  };
  await page.addInitScript(() => {
    Object.defineProperty(Navigator.prototype, "gpu", {
      value: {},
      configurable: true,
    });
  });
  page.on("worker", (worker) => {
    seen.workers += 1;
    seen.openWorkers += 1;
    worker.on("close", () => {
      seen.openWorkers -= 1;
    });
  });
  const context = page.context();
  await context.route("https://cdn.jsdelivr.net/**", (route) =>
    route.fulfill({
      contentType: "text/javascript",
      body: ortStub(options.hangOnRules ?? false),
    }),
  );
  await context.route("**/e2e/session-created", (route) => {
    seen.sessions += 1;
    return route.fulfill({ body: "" });
  });
  await context.route("**/models/fp16/model.onnx", (route) => {
    seen.modelDownloads += 1;
    return route.fulfill({ body: "model" });
  });
  await page.route("**/backend/v1/analyze/local/*", (route) => {
    const path = new URL(route.request().url()).pathname.split("/").pop() ?? "";
    if (path === "prepare") {
      return route.fulfill({
        json: {
          batch_id: "types",
          stage: "clause_type",
          document: DEVICE_DOCUMENT,
          batch: batch(2, TYPE_LOGIT),
        },
      });
    }
    seen.calls.push({ path, body: route.request().postDataJSON() });
    if (path === "route") {
      return route.fulfill({
        json: {
          batch_id: "rules",
          stage: "rules",
          document: DEVICE_DOCUMENT,
          batch: options.rules ? batch(3, RULE_LOGIT) : null,
        },
      });
    }
    return route.fulfill({
      json: {
        document: DEVICE_DOCUMENT,
        clauses: [
          typedClause(0, "uncertain", "Payment"),
          typedClause(1, "not_covered", "Not covered"),
        ],
      },
    });
  });
  return seen;
}

test("runs both stages on the device with one worker and one model", async ({
  page,
}) => {
  const errors = collectErrors(page);
  const seen = await deviceSetup(page, { rules: true });
  await page.goto("/");
  await upload(page, docx("device.docx", CLAUSES));
  await expect(page).toHaveURL(/\/documents\/[^/]+\/review/, {
    timeout: 60_000,
  });

  expect(seen.calls.map((call) => call.path)).toEqual(["route", "complete"]);
  expect(seen.calls[0]?.body).toMatchObject({
    batch_id: "types",
    logits: Array(4).fill(TYPE_LOGIT),
  });
  expect(seen.calls[1]?.body).toMatchObject({
    batch_id: "rules",
    logits: Array(6).fill(RULE_LOGIT),
  });
  expect(seen).toMatchObject({ workers: 1, sessions: 1, modelDownloads: 1 });
  await expect.poll(() => seen.openWorkers).toBe(0);

  await expect(page.getByText("Laya fp16 (on-device)")).toBeVisible();
  await expect(page.getByText("No clause has a finding to decide")).toBeVisible();
  await expect(
    page.getByRole("button", { name: /1 clause of uncertain type/ }),
  ).toBeVisible();
  expect(errors).toEqual([]);
});

test("completes on the device when no rule applies", async ({ page }) => {
  const seen = await deviceSetup(page, { rules: false });
  await page.goto("/");
  await upload(page, docx("device.docx", CLAUSES));
  await expect(page).toHaveURL(/\/documents\/[^/]+\/review/, {
    timeout: 60_000,
  });
  expect(seen.calls[1]).toMatchObject({
    path: "complete",
    body: { batch_id: "rules", logits: [], act_logits: [] },
  });
  await expect.poll(() => seen.openWorkers).toBe(0);
});

test("cancels the second stage and stops the worker", async ({ page }) => {
  const seen = await deviceSetup(page, { rules: true, hangOnRules: true });
  await page.goto("/");
  await upload(page, docx("device.docx", CLAUSES));
  await expect(page.getByText("Checking the rules that apply")).toBeVisible();
  expect(seen.openWorkers).toBe(1);
  await page.getByRole("button", { name: "Cancel" }).click();
  await expect.poll(() => seen.openWorkers).toBe(0);
  await expect(page.getByText("No reviews yet")).toBeVisible();
  expect(seen.calls.map((call) => call.path)).toEqual(["route"]);
});

test("sends a document the device cannot take to the server", async ({
  page,
}) => {
  const seen = await deviceSetup(page, { rules: true });
  await page.route("**/backend/v1/analyze/local/prepare", (route) =>
    route.fulfill({
      status: 413,
      json: { error: "local_clause_too_long", message: "Too long." },
    }),
  );
  await page.goto("/");
  await upload(page, docx("long.docx", CLAUSES));
  await expect(page).toHaveURL(/\/documents\/[^/]+\/review/, {
    timeout: 60_000,
  });
  await expect(page.getByText("Fake model")).toBeVisible();
  expect(seen).toMatchObject({ workers: 0, modelDownloads: 0 });
});
