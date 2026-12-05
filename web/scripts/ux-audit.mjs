/**
 * Frozen UI/UX measurement harness for the hillclimb.
 *
 * One command emits the same metrics every run:
 *   node scripts/ux-audit.mjs --label baseline
 *
 * Metrics per page and viewport:
 *   - axe WCAG A/AA violations
 *   - horizontal page overflow
 *   - readable copy set below 12px
 *   - interactive targets below 24px
 *   - primary action inside the first viewport
 *   - h1 size (visual hierarchy proxy)
 *
 * It also writes a screenshot per page and viewport to .audit/ui-hillclimb.
 */
import { chromium } from "@playwright/test";
import { mkdir, readFile, writeFile } from "node:fs/promises";
import path from "node:path";

const BASE = process.env.AUDIT_BASE ?? "http://localhost:3200";
const OUT = path.resolve(process.cwd(), "..", ".audit", "ui-hillclimb");
const labelArgIndex = process.argv.indexOf("--label");
const LABEL =
  labelArgIndex > -1 ? (process.argv[labelArgIndex + 1] ?? "run") : "run";

const VIEWPORTS = [
  { name: "desktop", width: 1280, height: 900 },
  { name: "mobile", width: 390, height: 844 },
];

const PAGES = [
  { name: "home", path: "/", ready: "Contracts" },
  { name: "rules", path: "/rules", ready: "Liability cap" },
  {
    name: "review",
    path: "/documents/doc_vendor_01/review",
    ready: "accepted redlines",
  },
  {
    name: "review-findings",
    path: "/documents/doc_vendor_01/review",
    ready: "accepted redlines",
    setup: async (page, viewport) => {
      if (viewport.width < 1280) {
        await page.getByRole("button", { name: /^Findings/ }).click();
      }
    },
  },
  {
    name: "review-export",
    path: "/documents/doc_employment_02/review",
    ready: "decided",
    setup: async (page) => {
      await page.getByRole("button", { name: /Export redline/ }).first().click();
      await page.locator("dialog[open]").waitFor();
    },
  },
];

const axeSource = await readFile(
  path.join(process.cwd(), "node_modules", "axe-core", "axe.min.js"),
  "utf8",
);

async function measure(page, pageName) {
  return page.evaluate((name) => {
    const isVisible = (element) => {
      const style = getComputedStyle(element);
      if (
        style.display === "none" ||
        style.visibility === "hidden" ||
        Number(style.opacity) === 0
      ) {
        return false;
      }
      const rect = element.getBoundingClientRect();
      return rect.width > 0 && rect.height > 0;
    };

    const rectOf = (element) => {
      const rect = element.getBoundingClientRect();
      return {
        width: Math.round(rect.width),
        height: Math.round(rect.height),
        top: Math.round(rect.top),
        bottom: Math.round(rect.bottom),
      };
    };

    const root = document.documentElement;
    const docOverflow = root.scrollWidth - window.innerWidth;

    // Readable copy set below 12px: unique visible parents of text nodes with
    // at least 25 characters. Metadata labels are exempt by length.
    const tinyParents = new Set();
    const tinySamples = [];
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let node;
    while ((node = walker.nextNode())) {
      const text = node.textContent?.replace(/\s+/g, " ").trim() ?? "";
      if (text.length < 25) continue;
      const parent = node.parentElement;
      if (!parent || !isVisible(parent)) continue;
      if (parent.closest(".sr-only, [aria-hidden='true'], nextjs-portal")) {
        continue;
      }
      const size = Number.parseFloat(getComputedStyle(parent).fontSize);
      if (size < 12) {
        tinyParents.add(parent);
        if (tinySamples.length < 6) {
          tinySamples.push({
            text: text.slice(0, 60),
            size,
            tag: parent.tagName.toLowerCase(),
          });
        }
      }
    }

    const smallTargets = [];
    for (const element of document.querySelectorAll(
      "a[href], button, [role='button'], summary, select, input:not([type='hidden'])",
    )) {
      if (!isVisible(element)) continue;
      if (element.closest(".sr-only, nextjs-portal")) continue;
      if (element.getAttribute("tabindex") === "-1") continue;
      // A checkbox or radio inside a label is activated by the whole label, so
      // the label is the effective pointer target.
      const target =
        element.matches("input[type='checkbox'], input[type='radio']") &&
        element.closest("label")
          ? element.closest("label")
          : element;
      if (!target) continue;
      const rect = target.getBoundingClientRect();
      if (rect.width < 24 || rect.height < 24) {
        smallTargets.push({
          tag: element.tagName.toLowerCase(),
          label:
            (element.getAttribute("aria-label") ??
              element.textContent ??
              "")
              .replace(/\s+/g, " ")
              .trim()
              .slice(0, 48),
          ...rectOf(target),
        });
      }
    }

    const h1 = document.querySelector("h1");
    const body = document.querySelector("main p");
    const primary =
      name === "home"
        ? Array.from(document.querySelectorAll("button")).find((button) =>
            /choose file/i.test(button.textContent ?? ""),
          )
        : null;

    return {
      docOverflow,
      tinyCopyCount: tinyParents.size,
      tinySamples,
      smallTargetCount: smallTargets.length,
      smallTargetSamples: smallTargets.slice(0, 6),
      h1Size: h1 ? Number.parseFloat(getComputedStyle(h1).fontSize) : null,
      bodySize: body
        ? Number.parseFloat(getComputedStyle(body).fontSize)
        : null,
      primaryAction: primary
        ? {
            ...rectOf(primary),
            inFirstViewport: (() => {
              const rect = primary.getBoundingClientRect();
              return rect.top < window.innerHeight && rect.bottom > 0;
            })(),
          }
        : null,
    };
  }, pageName);
}

const browser = await chromium.launch({ channel: "chrome", headless: true });
const report = { label: LABEL, base: BASE, generatedAt: new Date().toISOString(), pages: [] };

await mkdir(OUT, { recursive: true });

for (const pageConfig of PAGES) {
  for (const viewport of VIEWPORTS) {
    const context = await browser.newContext({
      viewport: { width: viewport.width, height: viewport.height },
      deviceScaleFactor: 1,
    });
    const page = await context.newPage();
    const pageErrors = [];
    page.on("pageerror", (error) => pageErrors.push(String(error)));

    await page.goto(`${BASE}${pageConfig.path}`, {
      waitUntil: "load",
      timeout: 60_000,
    });
    await page.getByText(pageConfig.ready, { exact: false }).first().waitFor({
      timeout: 60_000,
    });
    // Let fonts settle so text metrics are stable.
    await page.evaluate(() => document.fonts.ready);

    if (pageConfig.setup) {
      await pageConfig.setup(page, viewport);
    }

    await page.addScriptTag({ content: axeSource });
    const axeResults = await page.evaluate(async () => {
      // Dev-only overlays are not part of the product.
      const results = await window.axe.run(document, {
        runOnly: {
          type: "tag",
          values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa", "wcag22aa"],
        },
        rules: {
          "color-contrast": { enabled: true },
        },
      });
      return {
        violations: results.violations.map((violation) => ({
          id: violation.id,
          impact: violation.impact,
          help: violation.help,
          nodes: violation.nodes.map((node) => node.target.join(" ")),
        })),
      };
    });

    const metrics = await measure(page, pageConfig.name);
    const screenshot = path.join(
      OUT,
      `${LABEL}-${pageConfig.name}-${viewport.name}.png`,
    );
    await page.screenshot({ path: screenshot, fullPage: false });

    report.pages.push({
      page: pageConfig.name,
      viewport,
      errors: pageErrors,
      axe: axeResults.violations,
      ...metrics,
      screenshot,
    });

    console.log(
      [
        pageConfig.name.padEnd(6),
        viewport.name.padEnd(7),
        `overflow=${metrics.docOverflow}`.padEnd(12),
        `tiny=${metrics.tinyCopyCount}`.padEnd(9),
        `targets<24=${metrics.smallTargetCount}`.padEnd(15),
        `h1=${metrics.h1Size ?? "-"}`.padEnd(8),
        `primaryInView=${metrics.primaryAction?.inFirstViewport ?? "-"}`.padEnd(
          18,
        ),
        `axe=${axeResults.violations.length}`,
      ].join(" "),
    );
    if (axeResults.violations.length > 0) {
      for (const violation of axeResults.violations) {
        console.log(
          `  axe ${violation.impact}: ${violation.id} (${violation.nodes.length}) ${violation.nodes
            .slice(0, 3)
            .join(", ")}`,
        );
      }
    }
    if (pageErrors.length > 0) {
      console.log(`  page errors: ${pageErrors.join(" | ")}`);
    }

    await context.close();
  }
}

await browser.close();
const output = path.join(OUT, `${LABEL}.json`);
await writeFile(output, `${JSON.stringify(report, null, 2)}\n`, "utf8");
console.log(`\nwrote ${output}`);
