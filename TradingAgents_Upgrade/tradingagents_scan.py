"""Automatically discover equity pairs for exploratory cointegration research."""
import argparse
import itertools
import json
import math
import re
from datetime import date, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.stats.multitest import multipletests
from tradingagents_quant import fetch_prices, aligned, fit, pair_report, sanitize, json_default

def discover(market, limit, sector):
    Q = yf.EquityQuery
    filters = [Q("eq", ["region", "gb" if market == "UK" else "us"]),
               Q("eq", ["exchange", "LSE"]) if market == "UK" else Q("is-in", ["exchange", "NMS", "NYQ"]),
               Q("gt", ["intradaymarketcap", 0])]
    if sector:
        filters.append(Q("eq", ["sector", sector]))
    response = yf.screen(Q("and", filters), size=min(100, limit * 2),
                         sortField="intradaymarketcap", sortAsc=False)
    if not isinstance(response, dict):
        raise ValueError("Yahoo did not return a screener result")
    rows = []
    seen = set()
    for q in response.get("quotes", []):
        s = q.get("symbol", "")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,31}", s) or s in seen or q.get("quoteType") != "EQUITY":
            continue
        if market == "UK" and not s.endswith(".L"):
            continue
        if q.get("currency") not in ({"GBp", "GBX", "GBP"} if market == "UK" else {"USD"}):
            continue
        seen.add(s)
        rows.append({"ticker": s, "name": q.get("longName") or q.get("shortName") or s,
                     "market_cap_reported": q.get("marketCap"), "currency": q.get("currency")})
        if len(rows) == limit:
            break
    if len(rows) < 2:
        raise ValueError("Fewer than two eligible equities returned by Yahoo; try no sector filter.")
    return rows

def run(a):
    universe = discover(a.market, a.limit, a.sector)
    tickers = [r["ticker"] for r in universe]
    data, errors = fetch_prices(tickers, a.period, date.today().isoformat())
    if len(data) < 2:
        raise ValueError("Fewer than two usable price histories: " + str(errors))
    rows = []
    for x, y in itertools.combinations(sorted(tickers), 2):
        row = {"first": x, "second": y}
        try:
            prices = aligned(data, x, y)
            split = int(len(prices) * a.train)
            if split < 250 or len(prices) - split < 60:
                raise ValueError("Insufficient aligned training/test history")
            r, _ = fit(np.log(prices.iloc[:split]))
            if not math.isfinite(r["pvalue"]) or not math.isfinite(r["spread_sd"]) or r["spread_sd"] <= 0:
                raise ValueError("Degenerate statistical fit")
            row.update(training_observations=split, test_observations=len(prices)-split,
                       training_end=str(prices.index[split-1].date()),
                       pvalue=r["pvalue"], consistent_with_I1=r["consistent_with_I1"],
                       hedge_coefficient=r["hedge_coefficient"])
        except Exception as e:
            row["error"] = str(e)
        rows.append(row)
    valid = [r for r in rows if "pvalue" in r]
    if not valid:
        raise ValueError("No pair had sufficient usable history for testing.")
    # Include failed pairs as p=1, conservatively correcting across attempted tests.
    _, qs, _, _ = multipletests([r.get("pvalue", 1.) for r in rows], method="fdr_by")
    for r, q in zip(rows, qs):
        if "pvalue" in r:
            r["adjusted_pvalue"] = float(q)
            r["passes"] = bool(q < .05 and r["consistent_with_I1"])
    valid.sort(key=lambda r: (not r["passes"], r["adjusted_pvalue"], r["pvalue"]))
    winners = [r for r in valid if r["passes"]]
    out = a.output / ("scan_" + a.market + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "all_pairs.csv", index=False)
    pd.DataFrame(universe).to_csv(out / "universe.csv", index=False)
    detailed = []
    for r in winners[:a.details]:
        x, y = r["first"], r["second"]
        try:
            detailed.append(pair_report(data, x, y, a, out / (x + "_" + y)))
        except Exception as e:
            detailed.append({"pair": [x, y], "error": str(e)})
    report = {
        "market": a.market, "sector": a.sector, "universe": universe,
        "download_errors": errors, "attempted_pairs": len(rows), "tested_pairs": len(valid),
        "passing_pairs": len(winners), "training_fraction": a.train,
        "period": a.period, "adjustment": "Benjamini-Yekutieli FDR, 5%, across all attempted pairs",
        "shortlist": valid[:20], "detailed_analyses": detailed,
        "all_pairs_csv": str((out / "all_pairs.csv").resolve()), "report_file": str((out / "report.json").resolve()),
        "limitations": "Current Yahoo equity universe selected by market capitalisation (not an index membership list). Survivorship and present-day universe selection bias remain. Tests use one fixed alphabetical regression orientation. Pair training fraction determines selection; full-sample charts are descriptive. Test-period simulation is not live performance; no borrow costs. No result guarantees future cointegration or profits. No orders placed."
    }
    s = json.dumps(sanitize(report), default=json_default, indent=2, allow_nan=False)
    (out / "report.json").write_text(s, encoding="utf-8")
    print(s)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--market", choices=["UK", "US"], default="UK")
    p.add_argument("--limit", type=int, choices=range(2,21), default=15)
    p.add_argument("--sector")
    p.add_argument("--period", choices=["3y","5y","10y"], default="5y")
    p.add_argument("--details", type=int, choices=range(4), default=2)
    p.add_argument("--output", type=Path, default=Path("quant_results"))
    a = p.parse_args()
    a.train, a.window, a.step, a.fee_bps, a.entry, a.exit = .7, 252, 21, 10, 2., .5
    try:
        run(a)
    except Exception as e:
        print(json.dumps({"scan_error": str(e)}))
        return 1
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
