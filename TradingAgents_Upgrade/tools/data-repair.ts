/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_data_repair.py", import.meta.url));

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
        reject(new ToolRefusalError( "data_repair: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}




export function dataRepairTool() {
  return defineTool({
    name: "data_repair",
    description: "Reconstruct dividend-adjusted closing price series for exactly two UK/US securities from their latest complete matching local data_reconcile report (or refresh it explicitly). Check dividend currency, amount and adjustment factors, refuse unsupported split/action discrepancies, preserve original history and export separate candidate series, charts, disputed-close list and third-source CSV template. Run original versus reconstructed fixed-hedge sensitivity backtests on identical dates; no gate override or automatic data substitution. Free coverage only, no live or paper orders.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({ symbols: z.array(symbol).length(2), refresh: z.boolean().default(false) }),
    output: z.record(z.string(), z.unknown()),
    label: ({ symbols }) => "Dividend repair audit / " + symbols.join(" / "),
    async run(input, context) {
      const args: string[] = ["--symbols", ...input.symbols];
      if (input.refresh) args.push("--refresh");
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: {
          source: "Saved Yahoo Finance / EODHD reconciliation / local Python statsmodels",
          subject: input.symbols.join(" / "),
          notes: ["Candidate reconstruction only; no authoritative or independently verified repaired trading history."],
        },
        summary: "Data repair diagnostics completed; review conflicts before use",
      };
    },
  });
}
