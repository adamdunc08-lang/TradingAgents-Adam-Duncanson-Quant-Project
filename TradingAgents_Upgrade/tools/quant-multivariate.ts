/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_quant_multivariate.py", import.meta.url));

function execute(args: string[], signal: AbortSignal): Promise<Record<string, unknown>> {
  const program = process.platform === "win32" ? "py" : "python3";
  return new Promise((resolve, reject) => {
    execFile(program, [SCRIPT, ...args], {
      cwd: ROOT,
      signal,
      timeout: 1800_000,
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
      if (error || !result || result.error) {
        const detail = result?.error ?? (stderr.trim() || error?.message || "No JSON returned");
        reject(new ToolRefusalError( "quant_multivariate: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}




export function quantMultivariateTool() {
  return defineTool({
    name: "quant_multivariate",
    description: "Automatically discover 3- and 4-stock statistical arbitrage baskets from current FTSE100/FTSE250/SP500/NASDAQ100 constituents. Discovery-only correlation neighbor ranking, one predetermined Engle-Granger orientation per basket with BY FDR, conservative Johansen rank-one trace and max-eigen tests, I(1), VECM diagnostics, half-life, frozen spread stability, rolling tests and hedge drift. Qualifiers receive frozen final and secondary walk-forward basket backtests with next-close fills, fixed opposing gross weights, fees, borrow, equity, trade logs, ratios and charts. Yahoo adjusted closes only; no orders or watchlist writes.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      indices: z.array(z.enum(["FTSE100","FTSE250","SP500","NASDAQ100"])).min(1).max(4).default(["FTSE100"]),
      limit: z.number().int().min(4).max(250).default(100),
      period: z.enum(["5y","10y"]).default("10y"),
      sizes: z.array(z.union([z.literal(3),z.literal(4)])).min(1).max(2).default([3,4]),
      budget: z.number().int().min(1).max(200).default(50),
      neighbors: z.number().int().min(3).max(10).default(6),
      scope: z.enum(["all","same","cross"]).default("all"),
      top: z.number().int().min(1).max(10).default(5),
      fee_bps: z.number().min(0).max(100).default(10),
      borrow_pct: z.number().min(0).max(100).default(3),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({indices,sizes}) => "Multivariate / " + indices.join(", ") + " / " + sizes.join("+") + " stocks",
    async run(input, context) {
      const args: string[] = ["--indices",...input.indices,"--limit",String(input.limit),"--period",input.period,
        "--sizes",...input.sizes.map(String),"--budget",String(input.budget),"--neighbors",String(input.neighbors),
        "--scope",input.scope,"--top",String(input.top),"--fee-bps",String(input.fee_bps),"--borrow-pct",String(input.borrow_pct)];
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: {
          source: "Yahoo Finance adjusted prices / current constituent lists / local Python statsmodels",
          subject: input.indices.join(", "),
          notes: ["Statistical research and simulated portfolios only. Historical data and actual executions not independently verified."],
        },
        summary: String(result.stability_passing ?? 0) + " stability-qualified baskets / " + String(result.completed ?? 0) + " completed statistical tests",
      };
    },
  });
}
