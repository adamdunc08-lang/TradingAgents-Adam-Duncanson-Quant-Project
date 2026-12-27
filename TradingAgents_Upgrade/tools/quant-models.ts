/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_quant_models.py", import.meta.url));

function execute(args: string[], signal: AbortSignal): Promise<Record<string, unknown>> {
  const program = process.platform === "win32" ? "py" : "python3";
  return new Promise((resolve, reject) => {
    execFile(program, [SCRIPT, ...args], {
      cwd: ROOT,
      signal,
      timeout: 1500_000,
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
        reject(new ToolRefusalError( "quant_models: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}




export function quantModelsTool() {
  return defineTool({
    name: "quant_models",
    description: "Research-only chronological comparison of fixed hedge, adaptive Kalman hedge, Johansen basket, VECM basket, Ornstein-Uhlenbeck spread, two-state Gaussian Markov regime filter, and factor-neutral spread. Specify 2-5 distinct same-currency symbols; first two used for pair models, all for Johansen/VECM, optional distinct same-currency factor ETF (default SPY USD or ISF.L GBP). All complete folds use 504 train /315 validation /63 test matched dates, same costs, next-close execution. Model-specific gates, common residual validation, no live or paper orders. Report unavailable folds separately and never rank no-trade results as profitable. Uses adjusted close data and saves full fold and daily CSV/JSON locally. Selected model comparison is exploratory, not independent confirmation.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      symbols: z.array(symbol).min(2).max(5),
      model: z.enum(["all","fixed","kalman","johansen","vecm","ou","regime","factor_neutral"]).default("all"),
      period: z.enum(["5y","10y"]).default("10y"),
      factor: symbol.optional(),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({ symbols, model }) => model + " model comparison / " + symbols.join(" / "),
    async run(input, context) {
      const args: string[] = ["--symbols", ...input.symbols, "--model", input.model, "--period", input.period];
      if (input.factor) args.push("--factor", input.factor);
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: {
          source: "Yahoo Finance / local Python statsmodels and NumPy",
          subject: input.symbols.join(" / "),
          ...(typeof result.last_session === "string" ? { as_of: result.last_session } : {}),
          notes: ["Research-only walk-forward simulations; no broker or paper portfolio changes; model-selection bias remains."],
        },
        summary: "Completed research model comparison (" + input.model + ")",
      };
    },
  });
}
