/** Local Python statistical research companion; no orders are placed. */
import { execFile } from "node:child_process";
import { fileURLToPath } from "node:url";
import { z } from "zod";
import { defineTool, ToolRefusalError } from "./tool.js";

const symbol = z.string().min(1).max(32)
  .regex(/^(?:(?:XLON|XNYS|XNAS):)?[A-Za-z0-9^][A-Za-z0-9.=_^-]*$/)
  .describe("Yahoo ticker (RR.L, BA.L, NVDA) or exchange identifier XLON:RR, XLON:BA, XNYS:TE");

const ROOT = fileURLToPath(new URL("../../", import.meta.url));
const SCRIPT = fileURLToPath(new URL("../../tradingagents_quant_backtest.py", import.meta.url));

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
        reject(new ToolRefusalError( "quant_backtest: " + String(detail).slice(0, 1500)));
        return;
      }
      resolve(result);
    });
  });
}




export function quantBacktestTool() {
  return defineTool({
    name: "quant_backtest",
    description: "Research-only separate strict and exploratory FIXED-HEDGE backtests for two securities. Strict uses training Engle-Granger/I(1) and positive hedge gate; exploratory permits rejected but numerically fit-able models (negative beta may be same-side not a conventional pairs trade). Supports chronological 70/30 split or nonoverlapping walk-forward testing. Default source repaired compares four saved original/reconstructed datasets on identical dates, retaining disputed closes; yahoo uses original historical data. Costs, daily returns, equity charts, trade logs, Sharpe, Sortino, drawdown, profit factor and win rate. Undefined metrics null. Never writes watchlists or places orders.",
    kind: "compute",
    parallelSafe: false,
    input: z.object({
      symbols: z.array(symbol).length(2),
      source: z.enum(["repaired","yahoo"]).default("repaired"),
      mode: z.enum(["strict","exploratory","both"]).default("both"),
      method: z.enum(["split","walk-forward"]).default("split"),
      period: z.enum(["1y","5y","10y"]).default("5y"),
      train_days: z.number().int().min(100).max(1000).default(150),
      test_days: z.number().int().min(30).max(252).default(40),
      fee_bps: z.number().min(0).max(100).default(10),
      borrow_pct: z.number().min(0).max(100).default(3),
    }),
    output: z.record(z.string(), z.unknown()),
    label: ({symbols,mode,method}) => mode + " " + method + " / " + symbols.join(" / "),
    async run(input, context) {
      const args: string[] = ["--symbols", ...input.symbols, "--source",input.source,"--mode",input.mode,
        "--method",input.method,"--period",input.period,"--train-days",String(input.train_days),
        "--test-days",String(input.test_days),"--fee-bps",String(input.fee_bps),"--borrow-pct",String(input.borrow_pct)];
      const result = await execute(args, context.signal);
      return {
        payload: result,
        provenance: {
          source: input.source === "repaired" ? "Saved Yahoo/EODHD original and reconstructed histories / local Python statsmodels" : "Yahoo Finance / local Python statsmodels",
          subject: input.symbols.join(" / "),
          notes: ["Research only. Rejected models are exploratory; no signal eligibility. Candidate data may contain unresolved price conflicts."],
        },
        summary: "Backtest diagnostics completed; distinguish rejected, no-entry and active simulations",
      };
    },
  });
}
