/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_data_reconcile.py", import.meta.url));

function execute(args: string[], signal: AbortSignal): Promise<Record<string, unknown>> {
  const program = process.platform === "win32" ? "py" : "python3";
  return new Promise((resolve, reject) => {
    execFile(program, [SCRIPT, ...args], {
      cwd: ROOT,
      signal,
      timeout: 450_000,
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
        reject(new ToolRefusalError( "data_reconcile: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}




export function dataReconcileTool() {
  return defineTool({
    name: "data_reconcile",
    description: "Investigate Yahoo Finance versus EODHD disagreements for exactly two UK or US securities. Compare reported dividend/split dates and values, reconstruct split-comparable closes where supported, flag date-level price discrepancies and nearby actions without claiming causation, export CSV and PNG charts, report heuristic data quality scores, and perform separate chronological fixed-hedge diagnostic backtests on identical overlapping dates. Recent free-plan coverage only; no repairs, gate override, trading signals or orders. Requires EODHD key.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({ symbols: z.array(symbol).length(2) }),
    output: z.record(z.string(), z.unknown()),
    label: ({ symbols }) => "Data reconciliation / " + symbols.join(" / "),
    async run(input, context) {
      const result = await execute(["--symbols", ...input.symbols], context.signal);
      return {
        payload: result,
        provenance: {
          source: "Yahoo Finance / EODHD / local Python statsmodels",
          subject: input.symbols.join(" / "),
          notes: ["Diagnostic overlap comparison only; no automatic fixes or orders. Scores are heuristic."],
        },
        summary: "Reconciliation report generated; inspect discrepancies and unavailable checks",
      };
    },
  });
}
