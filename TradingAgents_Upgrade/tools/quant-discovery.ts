/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_quant_discovery.py", import.meta.url));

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
        reject(new ToolRefusalError( "quant_discovery: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}




export function quantDiscoveryTool() {
  return defineTool({
    name: "quant_discovery",
    description: "Broad automatic statistical discovery across current FTSE100/FTSE250/SP500/NASDAQ100 constituents. Same confirmed currency only; same-sector, cross-sector or all pairs; no mandatory correlation filter. Bounded deterministic pairs and optional triple baskets; tests both pair directions and all three basket orientations by default, one Benjamini-Yekutieli FDR family including failures. Separate 20/35/25/20 percent discovery/training/stability/final periods. Shortlist before final test; frozen and secondary strict walk-forward final-period pair backtests, triples multivariate EG diagnostics only. Optional recent Yahoo/EODHD verification and repair for at most two pairs, not substitution. No orders, signals or watchlist writes.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      indices: z.array(z.enum(["FTSE100","FTSE250","SP500","NASDAQ100"])).min(1).max(4).default(["FTSE100"]),
      limit: z.number().int().min(2).max(500).default(100),
      period: z.enum(["5y","10y"]).default("10y"),
      scope: z.enum(["all","same","cross"]).default("all"),
      pair_budget: z.number().int().min(0).max(1000).default(300),
      basket_budget: z.number().int().min(0).max(100).default(0),
      min_corr: z.number().min(0).max(1).optional(),
      seed: z.number().int().min(0).max(4294967295).default(42),
      top: z.number().int().min(1).max(10).default(5),
      verify_top: z.number().int().min(0).max(2).default(0),
      reverse: z.boolean().default(true),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({indices,scope}) => "Discovery / " + indices.join(", ") + " / " + scope,
    async run(input, context) {
      const args: string[] = ["--indices",...input.indices,"--limit",String(input.limit),"--period", input.period,
        "--scope",input.scope,"--pair-budget",String(input.pair_budget),"--basket-budget",String(input.basket_budget),
        "--seed",String(input.seed),"--top",String(input.top),"--verify-top",String(input.verify_top)];
      if (input.min_corr !== undefined) args.push("--min-corr",String(input.min_corr));
      if (!input.reverse) args.push("--one-direction");
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: {
          source: "Current index constituent tables / Yahoo Finance / local Python statsmodels; optional EODHD recent audits",
          subject: input.indices.join(", "),
          notes: ["Research only; selection bias, current membership and possible data errors. No watchlist or order changes."],
        },
        summary: String(result.validation_passing_unique_groups ?? 0) + " validated research groups / " + String(result.completed ?? 0) + " completed orientation tests",
      };
    },
  });
}
