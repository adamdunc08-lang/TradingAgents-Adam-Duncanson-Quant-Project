"""Cointegration research companion for TradingAgents. Requires pandas, numpy,
statsmodels, scipy, yfinance and matplotlib. Data: Yahoo Finance, adjusted closes.
No orders are placed. This is an exploratory research tool, not trading advice.
"""
import argparse
import itertools
import json
import math
import re
import tempfile
import warnings
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller, coint
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning, module="statsmodels")
DEFAULT_TICKERS = ["RR.L", "BA.L", "BAB.L", "QQ.L", "CHG.L"]


def yahoo_ticker(ticker):
    t = ticker.strip().upper()
    if t.startswith("XLON:"):
        return t.split(":", 1)[1].rstrip(".") + ".L"
    if t.startswith(("XNYS:", "XNAS:")):
        return t.split(":", 1)[1].replace(".", "-")
    return t


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (pd.Timestamp, datetime, date)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def sanitize(obj):
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)) and not math.isfinite(float(obj)):
        return None
    return obj


def fetch_prices(tickers, period, end, verify=True):
    # Independent cache and sequential requests avoid local SQLite lock.
    yf.set_tz_cache_location(tempfile.mkdtemp(prefix="ta_quant_"))
    data, errors = {}, {}
    match = re.fullmatch(r"(\d+)(y|mo|d)", period)
    if not match or int(match[1]) <= 0:
        raise ValueError("Period must be positive, e.g. 5y, 18mo or 500d")
    unit = {"y":"years", "mo":"months", "d":"days"}[match[2]]
    start = (pd.Timestamp(end) - pd.DateOffset(**{unit:int(match[1])})).date().isoformat()
    for t in dict.fromkeys(map(yahoo_ticker, tickers)):
        try:
            frame = yf.download(t, start=start, end=end, auto_adjust=True,
                                threads=False, progress=False, multi_level_index=False)
            close = frame["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            close = close.dropna().astype(float)
            close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
            close = close[~close.index.duplicated(keep="last")].sort_index()
            close = close[close > 0]
            if len(close) < 100:
                raise ValueError("Fewer than 100 valid closes")
            data[t] = close.rename(t)
        except Exception as e:
            errors[t] = str(e)
    if verify:
        from tradingagents_data_verify import gate
        return gate(data, errors, list(dict.fromkeys(map(yahoo_ticker, tickers))), period, end)
    return data, errors


def aligned(data, x, y):
    if x not in data or y not in data:
        raise ValueError(f"Missing price history for {x} or {y}")
    frame = pd.concat([data[x], data[y]], axis=1, join="inner").dropna()
    if len(frame) < 150:
        raise ValueError("Fewer than 150 matched dates")
    return frame


def adf_p(s):
    s = s.dropna()
    return float(adfuller(s, regression="c", autolag="AIC")[1])


def fit(logp, tests=True):
    y, x = logp.iloc[:, 0], logp.iloc[:, 1]
    mdl = sm.OLS(y, sm.add_constant(x, has_constant="add")).fit()
    a, b = map(float, mdl.params.iloc[:2])
    spread = y - a - b*x
    stat, p, crit = coint(y, x, trend="c", autolag="aic")
    result = dict(intercept=a, hedge_coefficient=b, statistic=float(stat),
                  pvalue=float(p),
                  critical_values=dict(zip(["1%", "5%", "10%"], map(float, crit))),
                  spread_mean=float(spread.mean()), spread_sd=float(spread.std(ddof=1)))
    result["last_zscore"] = float((spread.iloc[-1]-spread.mean())/spread.std(ddof=1))
    if tests:
        result["adf_levels"] = {str(y.name): adf_p(y), str(x.name): adf_p(x)}
        result["adf_differences"] = {str(y.name): adf_p(y.diff()), str(x.name): adf_p(x.diff())}
        result["consistent_with_I1"] = (
            all(p >= .05 for p in result["adf_levels"].values())
            and all(p < .05 for p in result["adf_differences"].values()))
        result["cointegration_supported_5pct"] = bool(p < .05 and result["consistent_with_I1"])
    return result, spread


def half_life(spread):
    frame = pd.concat([spread.rename("spread"), spread.shift(1).rename("lag")], axis=1).dropna()
    mdl = sm.OLS(frame["spread"], sm.add_constant(frame["lag"])).fit()
    phi = float(mdl.params["lag"])
    return {"ar1_phi": phi, "half_life_trading_days": float(-math.log(2)/math.log(phi))
            if 0 < phi < 1 else None,
            "note": "AR(1) approximation; interpretable only for a stable mean-reverting spread."}


def ecm(logp, spread):
    # Each equation includes lagged error correction and one lag of both changes.
    dy, dx = logp.iloc[:, 0].diff(), logp.iloc[:, 1].diff()
    frame = pd.concat([dy.rename("dy"), dx.rename("dx"), spread.shift(1).rename("ect"),
                       dy.shift(1).rename("dy_lag"), dx.shift(1).rename("dx_lag")], axis=1).dropna()
    regressors = sm.add_constant(frame[["ect", "dy_lag", "dx_lag"]])
    result = {}
    for key, col in zip(logp.columns, ["dy", "dx"]):
        m = sm.OLS(frame[col], regressors).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        result[str(key)] = {"coefficients": m.params.to_dict(), "pvalues": m.pvalues.to_dict(),
                            "r_squared": float(m.rsquared), "observations": int(m.nobs)}
    return result


def rolling(logp, window, step=21):
    out = []
    for stop in range(window, len(logp)+1, step):
        sample = logp.iloc[stop-window:stop]
        try:
            r, _ = fit(sample, tests=False)
            out.append({"date": sample.index[-1], "pvalue": r["pvalue"],
                        "hedge_coefficient": r["hedge_coefficient"], "n": len(sample)})
        except Exception:
            continue
    return pd.DataFrame(out, columns=["date", "pvalue", "hedge_coefficient", "n"])


def backtest(prices, train_fraction, fee_bps, entry, exit):
    split = int(len(prices)*train_fraction)
    if split < 100 or len(prices)-split < 30:
        return {"status": "insufficient training or test data"}, pd.DataFrame()
    logp = np.log(prices)
    train = logp.iloc[:split]
    r, _ = fit(train)
    report = {"training_start": str(train.index[0].date()),
              "training_end": str(train.index[-1].date()),
              "test_start": str(logp.index[split].date()),
              "test_end": str(logp.index[-1].date()), "training_test": r,
              "entry_z": entry, "exit_z": exit, "fee_bps_per_unit_turnover": fee_bps,
              "note": "Fixed training parameters; no test-period refitting. Signal at close, next-close execution, then subsequent close-to-close P&L. Normalised gross exposure one, no leverage, no borrow costs or financing; shorting feasibility and slippage may change results."}
    if not r["cointegration_supported_5pct"]:
        report["status"] = "no strategy run: training sample failed I(1) or cointegration checks"
        return report, pd.DataFrame()
    beta = r["hedge_coefficient"]
    z = (logp.iloc[:,0]-r["intercept"]-beta*logp.iloc[:,1]-r["spread_mean"])/r["spread_sd"]
    test = z.iloc[split:]
    signal = []
    pos = 0
    for v in test:
        if pos == 0:
            if v <= -entry: pos = 1
            elif v >= entry: pos = -1
        elif abs(v) <= exit or (pos == 1 and v > 0) or (pos == -1 and v < 0):
            pos = 0
        signal.append(pos)
    sig = pd.Series(signal, index=test.index, dtype=float)
    # Signal at t, execute at t+1 close. Returns ending t+2 first accrue.
    executed = sig.shift(1).fillna(0)
    held = executed.shift(1).fillna(0)
    w1 = 1/(1+abs(beta))
    w2 = -beta/(1+abs(beta))
    returns = prices.pct_change().loc[test.index].fillna(0)
    gross = held*(w1*returns.iloc[:,0]+w2*returns.iloc[:,1])
    turnover = executed.diff().abs().fillna(executed.abs())
    # Liquidate at the final close and charge closing turnover.
    turnover.iloc[-1] += abs(executed.iloc[-1])
    net = gross - turnover*fee_bps/10000
    equity = (1+net).cumprod()
    equity_peak = equity.cummax().clip(lower=1)
    maxdd = float((equity/equity_peak-1).min())
    vol = float(net.std(ddof=1))
    report.update(status="completed", trading_days=len(test),
                  entries=int(((executed != 0) & (executed.shift(1).fillna(0) == 0)).sum()),
                  cumulative_return=float(equity.iloc[-1]-1),
                  annualised_return=float(equity.iloc[-1]**(252/len(test))-1) if equity.iloc[-1]>0 else None,
                  max_drawdown=maxdd, annualised_volatility=vol*math.sqrt(252),
                  sharpe_zero_rf=float(net.mean()/vol*math.sqrt(252)) if vol else None)
    return report, pd.DataFrame({"zscore": test, "signal": sig, "executed_position": executed,
                                 "held_position": held, "gross_return": gross,
                                 "net_return": net, "equity": equity})


def plot_pair(out, price, spread, z, roll, bt):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True, constrained_layout=True)
    ax[0].plot(spread, color="#344a3e"); ax[0].set_title("Full-sample log-price residual spread (in sample)")
    ax[0].axhline(spread.mean(), color="gray", linestyle="--")
    ax[1].plot(z, color="#344a3e"); ax[1].set_title("Full-sample spread z-score (in sample)")
    for level in [-2, -0.5, 0, .5, 2]:
        ax[1].axhline(level, color="#a14440" if abs(level)==2 else "gray", linestyle="--", alpha=.65)
    fig.savefig(out/"spread_zscore.png", dpi=150); plt.close(fig)
    if len(roll):
        fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True, constrained_layout=True)
        ax[0].plot(roll["date"], roll["pvalue"], color="#344a3e")
        ax[0].axhline(.05, color="#a14440", linestyle="--"); ax[0].set_title("Rolling Engle–Granger p-values (overlapping windows)")
        ax[1].plot(roll["date"], roll["hedge_coefficient"], color="#344a3e")
        ax[1].set_title("Rolling hedge coefficient")
        fig.savefig(out/"rolling_cointegration.png", dpi=150); plt.close(fig)
    if len(bt):
        fig, ax = plt.subplots(figsize=(11, 4), constrained_layout=True)
        ax.plot(bt["equity"], color="#344a3e"); ax.axhline(1, color="gray", linestyle="--")
        ax.set_title("Out-of-sample simulated equity (after specified fees)")
        fig.savefig(out/"out_of_sample.png", dpi=150); plt.close(fig)


def pair_report(data, x, y, args, out):
    prices = aligned(data, x, y)
    logp = np.log(prices)
    result, spread = fit(logp)
    z = (spread-spread.mean())/spread.std(ddof=1)
    roll = rolling(logp, args.window, args.step)
    bt_report, bt = backtest(prices, args.train, args.fee_bps, args.entry, args.exit)
    out.mkdir(parents=True, exist_ok=True)
    pd.concat([prices, spread.rename("spread"), z.rename("zscore")], axis=1).to_csv(out/"spread_data.csv")
    roll.to_csv(out/"rolling_cointegration.csv", index=False)
    if len(bt): bt.to_csv(out/"out_of_sample.csv")
    plot_pair(out, prices, spread, z, roll, bt)
    return {"pair": [x,y], "observations": len(prices), "start": str(prices.index[0].date()),
            "end": str(prices.index[-1].date()), "engle_granger": result,
            "half_life": half_life(spread) if result["cointegration_supported_5pct"] else None,
            "error_correction_model": ecm(logp, spread) if result["cointegration_supported_5pct"] else None,
            "rolling": {"window": args.window, "step": args.step, "windows": len(roll),
                        "fraction_p_below_0_05": float((roll["pvalue"] < .05).mean()) if len(roll) else None,
                        "note": "Exploratory overlapping-window tests; not independent."},
            "out_of_sample": bt_report, "output_directory": str(out.resolve())}


def screen(data, tickers):
    result = []
    for a,b in itertools.combinations(tickers, 2):
        try:
            prices = aligned(data, a, b)
            r, _ = fit(np.log(prices))
            result.append({"first": a,"second": b,"n": len(prices),"pvalue": r["pvalue"],
                           "hedge_coefficient": r["hedge_coefficient"],
                           "consistent_with_I1": r["consistent_with_I1"],"last_zscore": r["last_zscore"]})
        except Exception as e:
            result.append({"first": a,"second": b,"error": str(e)})
    valid = [row for row in result if "pvalue" in row]
    if valid:
        _, adjusted, _, _ = multipletests([row["pvalue"] for row in valid], method="fdr_bh")
        for row, q in zip(valid, adjusted):
            row["fdr_adjusted_pvalue"] = float(q)
            row["supported_after_fdr"] = bool(q < .05 and row["consistent_with_I1"])
    return sorted(result, key=lambda row: row.get("pvalue", float("inf")))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pair", nargs=2, default=["RR.L", "BA.L"], metavar=("Y", "X"))
    p.add_argument("--screen", nargs="*", metavar="TICKER",
                   help="Screen all combinations. With no tickers uses UK aerospace/industrial examples.")
    p.add_argument("--period", default="5y")
    p.add_argument("--end", default=date.today().isoformat(), help="Exclusive cutoff (YYYY-MM-DD); defaults to today.")
    p.add_argument("--window", type=int, default=252)
    p.add_argument("--step", type=int, default=21)
    p.add_argument("--train", type=float, default=.70)
    p.add_argument("--fee-bps", type=float, default=10)
    p.add_argument("--entry", type=float, default=2.)
    p.add_argument("--exit", type=float, default=.5)
    p.add_argument("--output", type=Path, default=Path("quant_results"))
    p.add_argument("--json", action="store_true", help="Emit JSON suitable for a tool adapter.")
    a=p.parse_args()
    if not (0.5 <= a.train <= .85 and 100 <= a.window and 1 <= a.step and 0 <= a.exit < a.entry and a.fee_bps >= 0):
        p.error("Invalid window/step/train/entry/exit/fee settings.")
    if yahoo_ticker(a.pair[0]) == yahoo_ticker(a.pair[1]): p.error("Choose different symbols.")
    return a


def main():
    a=parse_args()
    x,y=map(yahoo_ticker,a.pair)
    scan_tickers=list(dict.fromkeys(map(yahoo_ticker,a.screen or DEFAULT_TICKERS))) if a.screen is not None else []
    if len(scan_tickers)>20: raise SystemExit("Screen at most 20 securities per run.")
    data, errors=fetch_prices([x,y]+scan_tickers,a.period,a.end)
    out=a.output/(datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + x.replace(".","_")+"_"+y.replace(".","_"))
    out.mkdir(parents=True,exist_ok=True)
    report={"data_source":"Yahoo Finance daily adjusted closing prices", "exclusive_end":a.end,
            "download_errors":errors,
            "limitations":"Statistical association is not proof of a profitable strategy. In-sample spread is descriptive; fixed-split backtest is separate. Same-currency securities recommended; no FX conversion. Screening is exploratory, orientation fixed by input order."}
    try: report["pair_analysis"]=pair_report(data,x,y,a,out)
    except Exception as e: report["pair_error"]=str(e)
    if scan_tickers:
        report["screening"]=screen(data,scan_tickers)
        pd.DataFrame(report["screening"]).to_csv(out/"pair_screening.csv",index=False)
    report["report_file"]=str((out/"report.json").resolve())
    serialized=json.dumps(sanitize(report),default=json_default,indent=2,allow_nan=False)
    (out/"report.json").write_text(serialized,encoding="utf-8")
    print(serialized)
    return 0 if "pair_analysis" in report else 1

if __name__ == "__main__":
    raise SystemExit(main())
