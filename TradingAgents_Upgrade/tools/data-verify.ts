/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_data_verify.py", import.meta.url));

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
        reject(new ToolRefusalError( "data_verify: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}




export function dataVerifyTool() {
  return defineTool({
    name: "data_verify",
    description: "Compare recent daily adjusted-close returns and trading-date coverage across Yahoo Finance and EODHD. Requires a configured EODHD key. London and US stock/ETF tickers only, at most 10 symbols. Free plan corroborates only recent overlap, not full multi-year history, absolute price levels, identity, or correctness. No orders or data substitution. Report all conflicts and unverified symbols; never treat missing data as agreement.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({ symbols: z.array(symbol).min(1).max(10) }),
    output: z.record(z.string(), z.unknown()),
    label: ({ symbols }) => "Cross-source data audit / " + symbols.join(" / "),
    async run(input, context) {
      const result = await execute(["--symbols", ...input.symbols], context.signal);
      return {
        payload: result,
        provenance: {
          source: "Yahoo Finance / EODHD / local Python data audit",
          subject: input.symbols.join(" / "),
          notes: ["Recent overlap only; no price substitution or independent identity confirmation."],
        },
        summary: result.all_overlap_corroborated === true ? "Recent overlap corroborated" : "Cross-source conflicts or incomplete coverage",
      };
    },
  });
}
