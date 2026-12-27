"""Research-only pairs signal: fixed training model, validation gates, no orders."""
import argparse
import json
import math
from datetime import date, datetime
from pathlib import Path
import numpy as np
import yfinance as yf
from tradingagents_quant import (
    fetch_prices, aligned, fit, adf_p, half_life, rolling, backtest,
    yahoo_ticker, sanitize, json_default,
)

def classify(z, beta, failures, position, entry, exit, stop, first, second):
    """A deterministic state machine. Position is supplied, not broker-detected."""
    base = {"long_candidate": None, "short_candidate": None, "illustrative_gross_weights": None}
    if failures:
        return dict(base, status="INVALID", reason="; ".join(failures),
                    position_review_required=position != "flat")
    if position != "flat":
        crossed_exit = (z >= -exit if position == "long_spread" else z <= exit)
        adverse_stop = (z <= -stop if position == "long_spread" else z >= stop)
        if crossed_exit or adverse_stop:
            return dict(base, status="EXIT", reason="Mean-reversion exit threshold reached" if crossed_exit
                        else "Adverse spread stop threshold reached (not a guaranteed stop price)")
        return dict(base, status="WAIT", reason="Existing hypothetical position: no exit threshold reached")
    if abs(z) >= stop:
        return dict(base, status="WAIT", reason="Spread exceeds extreme-deviation safety threshold; no new entry")
    if abs(z) < entry:
        return dict(base, status="WAIT", reason="Spread has not reached entry threshold")
    direction = 1 if z < 0 else -1
    w1 = direction / (1 + beta)
    w2 = -direction * beta / (1 + beta)
    return dict(base, status="LONG_SHORT_CANDIDATE",
                reason="Validated research gates and spread entry threshold met",
                spread_direction="long_spread" if direction > 0 else "short_spread",
                long_candidate=first if direction > 0 else second,
                short_candidate=second if direction > 0 else first,
                illustrative_gross_weights={first: w1, second: w2})

def normalized_currency(s):
    if not s:
        return None
    return {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}.get(s, s)

def analyze(a):
    first, second = map(yahoo_ticker, a.pair)
    if first == second:
        raise ValueError("Choose two different companies.")
    cutoff = date.today().isoformat()
    data, errors = fetch_prices([first, second], a.period, cutoff)
    report = {"pair": [first, second], "exclusive_cutoff": cutoff, "download_errors": errors,
              "position_supplied": a.position, "entry_z": a.entry, "exit_z": a.exit,
              "stop_z": a.stop, "screen_adjusted_pvalue_supplied": a.screen_p,
              "limitations": [
                  "Research classification, not an order or a prediction of absolute price direction.",
                  "Daily adjusted closes, not live quotes; no current-day bar.",
                  "Training model uses first 70% of matched observations, validation uses intervening 30% excluding latest bar.",
                  "Rolling and validation gates are conservative heuristic diagnostics, not proof of structural stability or future profit.",
                  "Illustrative signed gross weights approximate log-price elasticities, not share quantities or capital recommendations.",
                  "Historical fixed-split simulation excludes stock borrowing, financing, slippage and taxes. No broker connection.",
                  "Current universe and pair selection may introduce survivorship or selection bias. Single-pair testing does not correct across a search."
              ]}
    failures = []
    if a.screened and a.screen_p is None:
        failures.append("Screen-selected pair lacks a supplied multiple-testing-adjusted p-value")
    if a.screen_p is not None and a.screen_p >= .05:
        failures.append("Screen-adjusted p-value fails 5% threshold")
    prices = aligned(data, first, second)
    last = prices.index[-1].date()
    report["as_of"] = last.isoformat()
    report["matched_observations"] = len(prices)
    if any(data[s].index[-1].date() != last for s in [first, second]):
        failures.append("Latest available dates are not aligned")
    if (date.today() - last).days > 7:
        failures.append("Latest matched adjusted close is more than seven calendar days old")
    currencies = {}
    for s in [first, second]:
        try:
            currencies[s] = normalized_currency(yf.Ticker(s).get_history_metadata().get("currency"))
        except Exception:
            currencies[s] = None
    report["currencies"] = currencies
    if not all(currencies.values()) or len(set(currencies.values())) != 1:
        failures.append("Same quote currency could not be confirmed; no FX conversion")
    logp = np.log(prices)
    split = int(len(logp)*.7)
    train, val = logp.iloc[:split], logp.iloc[split:-1]
    if len(train) < 252 or len(val) < 252:
        failures.append("At least 252 training and 252 validation observations required; increase the period")
        report.update(classify(0, 1, failures, a.position, a.entry, a.exit, a.stop, first, second))
        return report
    train_fit, train_spread = fit(train)
    beta = train_fit["hedge_coefficient"]
    sd = train_fit["spread_sd"]
    report.update(training_end=str(train.index[-1].date()), validation_start=str(val.index[0].date()),
                  validation_end=str(val.index[-1].date()), training_fit=train_fit)
    if not (math.isfinite(beta) and beta > 0 and math.isfinite(sd) and sd > 1e-9
            and math.isfinite(train_fit["pvalue"])):
        failures.append("Degenerate or non-positive estimated hedge coefficient")
        report.update(classify(0, 1, failures, a.position, a.entry, a.exit, a.stop, first, second))
        return report
    if not train_fit["cointegration_supported_5pct"]:
        failures.append("Training Engle-Granger or I(1) checks failed")
    fixed = logp.iloc[:, 0] - train_fit["intercept"] - beta*logp.iloc[:, 1]
    zseries = (fixed-train_fit["spread_mean"])/sd
    z = float(zseries.iloc[-1])
    if not math.isfinite(z):
        failures.append("Latest z-score not finite")
    valid_p = adf_p(fixed.iloc[split:-1])
    recent, _ = fit(val.iloc[-252:], tests=False)
    rel_beta = abs(recent["hedge_coefficient"]-beta)/beta
    hl = half_life(train_spread)
    if not math.isfinite(valid_p) or valid_p >= .05:
        failures.append("Held-out fixed-parameter spread failed ADF stationarity diagnostic")
    if not math.isfinite(recent["pvalue"]) or recent["pvalue"] >= .05:
        failures.append("Most recent 252-day validation window failed cointegration")
    if not math.isfinite(rel_beta) or rel_beta > .30:
        failures.append("Recent hedge coefficient differs by more than 30% from training coefficient")
    if hl["half_life_trading_days"] is None:
        failures.append("Training mean-reversion half-life could not be estimated")
    # Rolling windows entirely within the validation set, before most recent close.
    roll = rolling(val, 252, 21)
    fraction = float((roll["pvalue"] < .05).mean()) if len(roll) else 0.0
    expected_windows = 1 + (len(val)-252)//21
    if len(roll) < max(3, math.ceil(expected_windows*.8)) or fraction < .5:
        failures.append("Insufficient rolling-window evidence: require at least 3 tests, 80% coverage and 50% raw significance")
    report.update(latest_zscore=z, hedge_coefficient=beta, half_life=hl,
                  validation={"fixed_spread_adf_pvalue": valid_p,
                              "recent_252_day_cointegration_pvalue": recent["pvalue"],
                              "recent_hedge_coefficient": recent["hedge_coefficient"],
                              "relative_hedge_change": rel_beta,
                              "rolling_windows": len(roll),
                              "rolling_windows_expected": expected_windows,
                              "rolling_significant_fraction": fraction})
    report.update(classify(z, beta, failures, a.position, a.entry, a.exit, a.stop, first, second))
    # Backtest is descriptive only; uses existing fixed training/test engine.
    try:
        report["historical_simulation"], _ = backtest(prices, .7, 10, a.entry, a.exit)
        report["historical_simulation_note"] = "Existing simulator does not apply signal validation gates or 4-sigma stop; not a backtest of this classifier."
    except Exception as e:
        report["historical_simulation_error"] = str(e)
    return report

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", nargs=2, required=True)
    p.add_argument("--period", choices=["5y","10y"], default="5y")
    p.add_argument("--position", choices=["flat","long_spread","short_spread"], default="flat")
    p.add_argument("--entry", type=float, default=2.)
    p.add_argument("--exit", type=float, default=.5)
    p.add_argument("--stop", type=float, default=4.)
    p.add_argument("--screened", action="store_true")
    p.add_argument("--screen-p", type=float)
    p.add_argument("--output", type=Path, default=Path("quant_results"))
    a=p.parse_args()
    if not (0 <= a.exit < a.entry < a.stop <= 10) or (a.screen_p is not None and not 0 <= a.screen_p <= 1):
        p.error("Require 0 <= exit < entry < stop <= 10 and 0 <= screen-p <= 1.")
    try:
        report = analyze(a)
    except Exception as e:
        report = {"pair": a.pair, "status": "INVALID", "reason": "Analysis unavailable: " + str(e),
                  "long_candidate": None, "short_candidate": None,
                  "position_review_required": a.position != "flat"}
    a.output.mkdir(parents=True, exist_ok=True)
    f=a.output/("pairs_signal_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
    report["report_file"]=str(f.resolve())
    s=json.dumps(sanitize(report),default=json_default,indent=2,allow_nan=False)
    f.write_text(s, encoding="utf-8")
    print(s)
    return 0

if __name__=="__main__":
    raise SystemExit(main())
