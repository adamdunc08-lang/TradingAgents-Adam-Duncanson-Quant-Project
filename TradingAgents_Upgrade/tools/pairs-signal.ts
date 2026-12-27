/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_pairs_signal.py", import.meta.url));
const OUTPUT = fileURLToPath(new URL("../../quant_results/", import.meta.url));

function execute(args: string[], signal: AbortSignal): Promise<Record<string, unknown>> {
  const program = process.platform === "win32" ? "py" : "python3";
  return new Promise((resolve, reject) => {
    execFile(program, [SCRIPT, ...args], {
      cwd: ROOT,
      signal,
      timeout: 300_000,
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
      if (error || !result || result.signal_error) {
        const detail = result?.signal_error ?? (stderr.trim() || error?.message || "No JSON returned");
        reject(new ToolRefusalError( "pairs_signal: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}


export function pairsSignalTool() {
  return defineTool({
    name: "pairs_signal",
    description: "Research-only hypothetical long/short pair classifier, WAIT, EXIT or INVALID. Tests fixed training model, held-out spread stationarity, recent cointegration, rolling stability, data freshness and hedge stability before showing a candidate. Uses latest completed adjusted daily close, not live prices. Never executes orders. For automatic discovery, first use cointegration_scan; only use passing pairs with actual FDR-adjusted p-values, in the same regression orientation. Set selected_from_screen=true and screen_adjusted_pvalue from the passing scan record. Do not invent it. For explicit pairs, individual tests only. position must be supplied by user or default to flat; never infer holdings.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      first: symbol,
      second: symbol,
      period: z.enum(["5y", "10y"]).default("5y"),
      position: z.enum(["flat", "long_spread", "short_spread"]).default("flat"),
      entry_z: z.number().min(0.1).max(9).default(2),
      exit_z: z.number().min(0).max(9).default(0.5),
      stop_z: z.number().min(0.2).max(10).default(4),
      selected_from_screen: z.boolean().default(false),
      screen_adjusted_pvalue: z.number().min(0).max(1).optional(),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({ first, second }) => first + " / " + second + " research signal",
    async run(input, context) {
      if (!(input.exit_z < input.entry_z && input.entry_z < input.stop_z))
        throw new ToolRefusalError("Require exit_z < entry_z < stop_z");
      const args = ["--pair", input.first, input.second, "--period", input.period,
        "--position", input.position, "--entry", String(input.entry_z),
        "--exit", String(input.exit_z), "--stop", String(input.stop_z), "--output", OUTPUT];
      if (input.selected_from_screen) args.push("--screened");
      if (input.screen_adjusted_pvalue !== undefined) args.push("--screen-p", String(input.screen_adjusted_pvalue));
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: {
          source: "Yahoo Finance / local Python statsmodels",
          subject: input.first + " / " + input.second,
          ...(typeof result.as_of === "string" ? { as_of: result.as_of } : {}),
          notes: ["Research classifier only; no live data, order execution or guarantee of convergence. Historical simulation is not a backtest of all classifier gates."],
        },
        summary: String(result.status) +
          (typeof result.latest_zscore === "number" ? "; z=" + result.latest_zscore.toFixed(3) : "") +
          (typeof result.long_candidate === "string" ? "; hypothetical long " + result.long_candidate + ", short " + String(result.short_candidate) : ""),
      };
    },
  });
}
