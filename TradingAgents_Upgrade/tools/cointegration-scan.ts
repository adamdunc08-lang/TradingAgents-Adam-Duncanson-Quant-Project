/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_scan.py", import.meta.url));
const OUTPUT = fileURLToPath(new URL("../../quant_results/", import.meta.url));

function execute(args: string[], signal: AbortSignal): Promise<Record<string, unknown>> {
  const program = process.platform === "win32" ? "py" : "python3";
  return new Promise((resolve, reject) => {
    execFile(program, [SCRIPT, ...args], {
      cwd: ROOT,
      signal,
      timeout: 600_000,
      maxBuffer: 4 * 1024 * 1024,
      windowsHide: true,
      encoding: "utf8",
    }, (error, stdout, stderr) => {
      let result: Record<string, unknown> | undefined;
      try {
        const parsed: unknown = JSON.parse(stdout.trim());
        const checked = z.record(z.string(), z.unknown()).safeParse(parsed);
        if (checked.success) result = checked.data;
      } catch {
        // A failed download or missing package may yield no JSON.
      }
      if (error || !result || result.scan_error) {
        const detail = result?.scan_error ?? (stderr.trim() || error?.message || "No JSON returned");
        reject(new ToolRefusalError("cointegration_scan: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}


export function cointegrationScanTool() {
  return defineTool({
    name: "cointegration_scan",
    description: "Automatically discover up to 20 current UK or US equities from Yahoo Finance, without requiring company names. Screen every pair using adjusted log prices, Engle-Granger tests, ADF integration checks and multiple-test FDR correction on the first 70% of history. Report all test counts, a shortlist, and optionally full diagnostics, plots and held-out simulations for up to three qualifying pairs. The universe is current, not historical index membership. No orders placed.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      market: z.enum(["UK", "US"]).default("UK"),
      limit: z.number().int().min(2).max(20).default(15),
      sector: z.enum(["Technology", "Financial Services", "Industrials", "Energy", "Healthcare", "Consumer Cyclical", "Consumer Defensive", "Basic Materials", "Communication Services", "Real Estate", "Utilities"]).optional(),
      period: z.enum(["3y", "5y", "10y"]).default("5y"),
      details: z.number().int().min(0).max(3).default(2),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({ market, limit }) => market + " automatic screen (" + limit + " equities)",
    async run(input, context) {
      const args = ["--market", input.market, "--limit", String(input.limit), "--period", input.period, "--details", String(input.details), "--output", OUTPUT];
      if (input.sector) args.push("--sector", input.sector);
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: {
          source: "Yahoo Finance / local Python statsmodels",
          subject: input.market + " equity screen",
          notes: ["Current universe, historical exploratory testing. Pair ranking uses training-period test statistics; present-day market-cap universe selection bias remains. No orders placed."],
        },
        summary: String(result.passing_pairs) + " qualifying pairs / " + String(result.tested_pairs) + " tested pairs",
      };
    },
  });
}
