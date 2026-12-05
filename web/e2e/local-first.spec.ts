import { test, expect, type Page } from "@playwright/test";
import { readFile } from "node:fs/promises";
import path from "node:path";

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

  for (let index = 0; index < 2; index += 1) {
    await clauseButtons.nth(index).click();
    const choose = page.getByRole("radio", {
      name: /Choose this replacement/i,
    });
    if ((await choose.count()) > 0) {
      await choose.first().check();
      await page
        .getByRole("button", { name: /Apply selected replacement/i })
        .click();
      await expect(
        page.getByRole("button", { name: /Apply selected replacement/i }),
      ).toBeHidden();
    }
  }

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
  await expect(dialog.locator("dd").first()).toHaveText("2");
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
  const clauseCount = await clauseButtons.count();
  for (let index = 0; index < clauseCount; index += 1) {
    await clauseButtons.nth(index).click();
    const choose = page.getByRole("radio", {
      name: /Choose this replacement/i,
    });
    if ((await choose.count()) > 0) {
      await choose.first().check();
      await page
        .getByRole("button", { name: /Apply selected replacement/i })
        .click();
      await expect(
        page.getByRole("button", { name: /Apply selected replacement/i }),
      ).toBeHidden();
    }
  }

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
