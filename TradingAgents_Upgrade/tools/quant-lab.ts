/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_quant_lab.py", import.meta.url));

function execute(args: string[], signal: AbortSignal): Promise<Record<string, unknown>> {
  const program = process.platform === "win32" ? "py" : "python3";
  return new Promise((resolve, reject) => {
    execFile(program, [SCRIPT, ...args], {
      cwd: ROOT,
      signal,
      timeout: 900_000,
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
        reject(new ToolRefusalError( "quant_lab: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}



export function quantLabTool() {
  return defineTool({
    name: "quant_lab",
    description: "Research-only index and sector scanner, walk-forward pair test, and local paper portfolio monitor. Index membership from current Wikipedia constituent tables, not historical membership. Scan uses same-sector pairs, discovery correlation prefilter, separate training tests, BY FDR, and held-out structural/stability diagnostics. Default samples 50 members across sectors; use local CLI for full index as it may take much longer. Set watch=true only if user requests daily monitoring or a paper watchlist; this replaces the active index watchlist. Monitor records hypothetical fills only; never sends broker orders. Do not invent results or call monitoring if no watchlist. Walk-forward uses 504 training, 315 validation, 63 test days; standalone pair test with illustrative turnover and borrowing costs. No real-time data.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      action: z.enum(["scan", "walk-forward", "monitor"]),
      index: z.enum(["FTSE100", "FTSE250", "SP500", "NASDAQ100"]).default("FTSE100"),
      sector: z.string().min(1).max(100).optional(),
      limit: z.number().int().min(2).max(100).default(50),
      max_tests: z.number().int().min(1).max(500).default(200),
      period: z.enum(["5y", "10y"]).default("5y"),
      watch: z.boolean().default(false),
      first: symbol.optional(),
      second: symbol.optional(),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({ action, index, first, second }) => action + " " + (action === "walk-forward" ? first + " / " + second : index),
    async run(input, context) {
      const args: string[] = [input.action];
      if (input.action === "walk-forward") {
        if (!input.first || !input.second) throw new ToolRefusalError("Supply both pair symbols.");
        args.push("--pair", input.first, input.second, "--period", input.period);
      } else {
        args.push("--index", input.index);
        if (input.action === "scan") {
          args.push("--limit", String(input.limit), "--max-tests", String(input.max_tests), "--period", input.period);
          if (input.sector) args.push("--sector", input.sector);
          if (input.watch) args.push("--watch");
        }
      }
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: { source: "Current Wikipedia constituent tables / Yahoo Finance / local Python statsmodels",
          subject: input.action === "walk-forward" ? input.first + " / " + input.second : input.index,
          notes: ["Research only; current-universe bias, not historical constituents. Paper fills are virtual and no orders are sent."] },
        summary: input.action === "scan" ? String(result.fdr_passing_pairs) + " FDR-qualified pairs / " + String(result.completed_formal_tests) + " formal tests"
          : input.action === "walk-forward" ? String(result.passing_folds) + " eligible folds / " + String(result.fold_count)
          : "Paper book updated; virtual equity " + String(result.paper_equity_in_virtual_units),
      };
    },
  });
}
