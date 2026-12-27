/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_quant.py", import.meta.url));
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
      if (error || !result || result.pair_error) {
        const detail = result?.pair_error ?? (stderr.trim() || error?.message || "No JSON returned");
        reject(new ToolRefusalError("cointegration: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}

export function cointegrationTool() {
  return defineTool({
    name: "cointegration",
    description:
      "Run local Python (statsmodels) Engle-Granger cointegration tests on aligned daily Yahoo adjusted log prices, " +
      "ADF tests, residual spread and z-score plots, conditional mean-reversion half-life and error correction models, " +
      "rolling cointegration, fixed training/test out-of-sample simulation, and optional multi-pair screening with " +
      "FDR-adjusted p-values. Returns numerical results and local graph/CSV paths. No trades are executed. " +
      "For screening, provide a specific pair plus a list of up to 20 candidate tickers; the detailed analysis " +
      "is for the requested pair and screening evaluates all candidate combinations. Statistical results are not " +
      "investment recommendations. Current-day prices are excluded; use end for a historical exclusive cutoff.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      first: symbol,
      second: symbol,
      screen: z.array(symbol).min(2).max(20).optional(),
      period: z.string().regex(/^(?:[1-9]|1[0-9]|20)y$/).default("5y"),
      end: z.string().regex(/^\d{4}-\d{2}-\d{2}$/).optional(),
      window: z.number().int().min(100).max(1000).default(252),
      step: z.number().int().min(1).max(252).default(21),
      train: z.number().min(0.5).max(0.85).default(0.7),
      fee_bps: z.number().min(0).max(1000).default(10),
      entry_z: z.number().min(0.1).max(10).default(2),
      exit_z: z.number().min(0).max(9.9).default(0.5),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({ first, second, screen }) =>
      screen ? first + " / " + second + " + screen " + screen.length + " securities" : first + " / " + second,
    async run(input, context) {
      if (input.exit_z >= input.entry_z) throw new ToolRefusalError("exit_z must be below entry_z");
      const args = [
        "--pair", input.first, input.second,
        "--period", input.period, "--window", String(input.window), "--step", String(input.step),
        "--train", String(input.train), "--fee-bps", String(input.fee_bps), "--entry", String(input.entry_z),
        "--exit", String(input.exit_z), "--output", OUTPUT, "--json",
      ];
      if (input.end) args.push("--end", input.end);
      if (input.screen) args.push("--screen", ...input.screen);
      const result = await execute(args, context.signal);
      const pair = result.pair_analysis as Record<string, unknown> | undefined;
      const eg = pair?.engle_granger as Record<string, unknown> | undefined;
      const pv = eg?.pvalue;
      return {
        payload: result,
        provenance: {
          source: "Yahoo Finance / local Python statsmodels",
          subject: input.first + " / " + input.second,
          ...(typeof pair?.end === "string" ? { as_of: pair.end } : {}),
          notes: ["Adjusted close history retrieved independently by yfinance. Statistical models and test-period simulations are not forecasts. See local files and model limitations in the result."],
        },
        summary: typeof pv === "number"
          ? input.first + " / " + input.second + ": cointegration p=" + pv.toPrecision(4) +
            (input.screen ? "; screening completed" : "")
          : "Local statistical analysis completed",
      };
    },
  });
}
