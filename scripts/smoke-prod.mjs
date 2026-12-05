#!/usr/bin/env node
// Smoke-test a running ClauseGuard API through the same job path as the web app.
//
//   node scripts/smoke-prod.mjs https://redline.lexcontra.com/backend/v1
//   node scripts/smoke-prod.mjs http://127.0.0.1:8080/v1 web/e2e/fixtures/contract.docx

import { readFile } from "node:fs/promises";
import { basename } from "node:path";

const base = (process.argv[2] ?? "https://redline.lexcontra.com/backend/v1").replace(/\/$/, "");
const root = base.endsWith("/v1") ? base.slice(0, -3) : base;
const file = process.argv[3] ?? "web/e2e/fixtures/contract.docx";
const timeoutMs = Number(process.env.SMOKE_TIMEOUT_MS ?? 300_000);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function json(response) {
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(`${response.status} ${JSON.stringify(body)}`);
  }
  return body;
}

const health = await json(await fetch(`${root}/health`));
if (!health.model_loaded) {
  throw new Error(`model is not loaded: ${JSON.stringify(health)}`);
}
console.log(`health ok model=${health.model_label ?? health.model_dir} rules=${health.rules}`);

const bytes = await readFile(file);
const form = new FormData();
form.append("file", new Blob([bytes]), basename(file));

const started = await json(
  await fetch(`${base}/analyze/jobs`, { method: "POST", body: form }),
);
const jobId = started.job_id;
if (!jobId) throw new Error(`no job_id in ${JSON.stringify(started)}`);
console.log(`job ${jobId} started for ${basename(file)}`);

const deadline = Date.now() + timeoutMs;
let last = "";
while (Date.now() < deadline) {
  await sleep(1000);
  const job = await json(await fetch(`${base}/analyze/jobs/${jobId}`));
  const progress = job.progress ?? {};
  const line = `${job.status} clause ${progress.clause ?? 0}/${progress.clauses ?? 0} rule ${progress.rule ?? 0}/${progress.rules ?? 0} (${progress.done ?? 0}/${progress.total ?? 0})`;
  if (line !== last) {
    console.log(line);
    last = line;
  }
  if (job.status === "succeeded") {
    const clauses = job.result?.clauses ?? [];
    const findings = clauses.reduce((total, clause) => total + (clause.findings?.length ?? 0), 0);
    if (clauses.length === 0) throw new Error("analysis returned no clauses");
    console.log(
      `ok ${clauses.length} clauses, ${findings} findings, model=${job.result?.document?.model}`,
    );
    process.exit(0);
  }
  if (job.status === "failed" || job.status === "cancelled") {
    throw new Error(`job ${job.status}: ${job.error ?? "no error message"}`);
  }
}

throw new Error(`job ${jobId} did not finish within ${timeoutMs}ms`);
