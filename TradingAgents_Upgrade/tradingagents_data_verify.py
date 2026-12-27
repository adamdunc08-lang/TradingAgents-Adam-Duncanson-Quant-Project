"""Read-only end-of-day data audit; no orders or automatic price substitution."""
import argparse
import getpass
import json
import os
import re
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data_verification"
KEY = Path.home() / ".ta-data-verification" / "eodhd.key"
MAX_SYMBOLS = 10
THRESHOLDS = {"minimum_common_sessions": 100, "minimum_date_agreement": .98,
              "return_difference_bps": 25, "max_exception_fraction": .01,
              "maximum_rebased_difference_pct": 1.0, "max_latest_gap_days": 3}

def ticker(value):
    s = value.strip().upper()
    if s.startswith("XLON:"): s = s[5:].rstrip(".") + ".L"
    elif s.startswith(("XNYS:", "XNAS:")): s = s[5:].replace(".", "-")
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,29}", s): raise ValueError("Unsupported ticker spelling")
    if s.endswith(".L") and re.fullmatch(r"[A-Z0-9-]+\.L",s):
        return s, s[:-2]+".LSE"
    if "." not in s: return s, s+".US"
    raise ValueError("Only London and US listed equities/ETFs are supported in this version")

def key():
    value = os.environ.get("EODHD_API_KEY", "").strip()
    if not value and KEY.exists(): value = KEY.read_text(encoding="utf-8").strip()
    if not value: raise ValueError("EODHD key missing; run py tradingagents_data_verify.py --set-key")
    return value

def eod_prices(symbol, start, end):
    token = key()
    cache = OUT / "cache" / date.today().isoformat()
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / (symbol+"_"+start+"_"+end+".json")
    if path.exists():
        rows = json.loads(path.read_text(encoding="utf-8"))
    else:
        query = urlencode({"api_token":token,"fmt":"json","period":"d","from":start,"to":end})
        try:
            with urlopen("https://eodhd.com/api/eod/"+symbol+"?"+query, timeout=35) as response:
                rows = json.loads(response.read(4_000_000))
        except HTTPError as e:
            raise ValueError("EODHD HTTP "+str(e.code)+"; check symbol, key, subscription or daily quota") from None
        except Exception:
            raise ValueError("EODHD request failed; check connection and quota") from None
        if not isinstance(rows,list) or not rows:
            raise ValueError("EODHD returned no usable daily bars")
        # Never cache API errors or credentials.
        if any(not isinstance(r,dict) or not all(k in r for k in ("date","close","adjusted_close")) for r in rows):
            raise ValueError("EODHD response lacks required fields")
        path.write_text(json.dumps([{k:r[k] for k in ("date","close","adjusted_close")} for r in rows]),encoding="utf-8")
    frame = pd.DataFrame(rows)
    return clean(pd.Series(frame["adjusted_close"].to_numpy(),index=pd.to_datetime(frame["date"])))

def clean(s):
    s = pd.Series(s).copy()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    if s.index.has_duplicates: raise ValueError("Duplicate daily timestamps")
    s = pd.to_numeric(s,errors="coerce").sort_index()
    if not np.isfinite(s).all() or (s<=0).any(): raise ValueError("Missing/nonpositive/nonfinite closing prices")
    return s

def compare(yahoo, eod, start, end):
    a=clean(yahoo).loc[start:end]; b=clean(eod).loc[start:end]
    ix=a.index.intersection(b.index); union=a.index.union(b.index)
    agreement=len(ix)/len(union) if len(union) else 0
    result={"yahoo_sessions":len(a),"eodhd_sessions":len(b),"common_sessions":len(ix),
            "date_agreement":round(agreement,6),"yahoo_only":len(a.index.difference(b.index)),
            "eodhd_only":len(b.index.difference(a.index)),"issues":[]}
    issues=result["issues"]
    if len(ix)<THRESHOLDS["minimum_common_sessions"]: issues.append("Insufficient overlapping sessions")
    if agreement<THRESHOLDS["minimum_date_agreement"]: issues.append("Date coverage mismatch")
    if len(a) and len(b):
        if abs((a.index[-1]-b.index[-1]).days)>THRESHOLDS["max_latest_gap_days"]: issues.append("Latest session mismatch")
        if (pd.Timestamp(end)-min(a.index[-1],b.index[-1])).days>7: issues.append("Both sources must have recent completed sessions")
        if (max(a.index[0],b.index[0])-pd.Timestamp(start)).days>10: issues.append("Incomplete beginning of requested verification window")
    if len(ix)<2:
        result["status"]="unverified";return result
    x=a.loc[ix]; y=b.loc[ix]
    # Compare equivalent dated returns and rebase to remove constant unit/adjustment scales.
    delta=(x.pct_change()-y.pct_change()).abs().dropna()*10000
    rebased=((x/x.iloc[-1])/(y/y.iloc[-1])-1).abs()*100
    bad=delta[delta>THRESHOLDS["return_difference_bps"]]
    result.update(first_common=str(ix[0].date()),last_common=str(ix[-1].date()),
                  median_return_difference_bps=round(float(delta.median()),5),
                  max_return_difference_bps=round(float(delta.max()),5),
                  exceptional_return_dates=int(len(bad)),exception_fraction=round(float(len(bad)/len(delta)),6),
                  max_rebased_difference_pct=round(float(rebased.max()),5),
                  latest_adjusted_price_ratio_yahoo_to_eodhd=float(x.iloc[-1]/y.iloc[-1]),
                  largest_discrepancies=[{"date":str(d.date()),"return_difference_bps":round(float(v),4)} for d,v in delta.nlargest(5).items()])
    if len(bad)/len(delta)>THRESHOLDS["max_exception_fraction"]: issues.append("Too many return discrepancies")
    if rebased.max()>THRESHOLDS["maximum_rebased_difference_pct"]: issues.append("Rebased adjusted-price discrepancy")
    # Individual extreme differences are flagged even if rare.
    if delta.max()>100: issues.append("At least one return discrepancy exceeds 100 bps")
    result["status"]="corroborated_overlap" if not issues else "conflict_or_incomplete"
    return result

def window(end):
    # Conservative: omit today, and the prior calendar day (may be provisional overseas).
    cap=min(pd.Timestamp(end)-pd.Timedelta(days=1),pd.Timestamp(date.today())-pd.Timedelta(days=2))
    begin=max(cap-pd.DateOffset(months=11),pd.Timestamp(date.today())-pd.DateOffset(years=1))
    if begin>cap: raise ValueError("Requested end date is outside free-plan recent coverage")
    return str(begin.date()),str(cap.date())

def audit(data, symbols, end, requested_period):
    start, last = window(end)
    rows=[]
    for t in symbols:
        try:
            y,e=ticker(t)
            if y not in data: raise ValueError("Yahoo series unavailable")
            result=compare(data[y],eod_prices(e,start,last),start,last)
            rows.append({"yahoo_symbol":y,"eodhd_symbol":e,**result})
        except Exception as exc:
            rows.append({"yahoo_symbol":t,"status":"unverified","issues":[str(exc)]})
    report={"providers":["Yahoo Finance","EODHD"],"requested_model_period":requested_period,
            "verification_start":start,"verification_end":last,"thresholds":THRESHOLDS,
            "results":rows,"all_overlap_corroborated":bool(rows) and all(r["status"]=="corroborated_overlap" for r in rows),
            "limitations":["Only adjusted-close return and date overlap checked; constant price-unit or adjustment scales are removed, not independently authenticated.",
              "Ticker mappings are heuristic, not independently confirmed by ISIN. Compare listing identity manually.",
              "Free tier cannot corroborate multi-year history. No raw price levels, live quotes, dividends, splits, fundamentals or trading signals are certified.",
              "Agreement cannot prove accuracy or source independence; no data substituted."]}
    OUT.mkdir(parents=True,exist_ok=True)
    p=OUT/("audit_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
    report["report_file"]=str(p)
    p.write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    return report

def gate(data, errors, symbols, period, end):
    if os.environ.get("TA_VERIFY_RECENT","").strip()!="1": return data,errors
    symbols=list(dict.fromkeys(symbols))
    if len(symbols)>MAX_SYMBOLS: raise ValueError("Recent verification accepts at most 10 symbols per operation; free API quota is limited")
    report=audit(data,symbols,end,period)
    print("Recent EODHD audit (not full-history verification): "+report["report_file"],file=sys.stderr)
    for r in report["results"]:
        if r["status"]!="corroborated_overlap":
            t=r["yahoo_symbol"];data.pop(t,None)
            errors[t]="Recent EODHD verification rejected: "+ "; ".join(r["issues"])
    # Fail closed for the operation, including paper monitor; avoid changing candidate universe silently.
    if not report["all_overlap_corroborated"]:
        raise ValueError("Recent EODHD verification did not pass for every requested instrument. See "+report["report_file"])
    return data,errors

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--set-key",action="store_true")
    p.add_argument("--symbols",nargs="+")
    a=p.parse_args()
    if a.set_key:
        value=getpass.getpass("EODHD API key (hidden): ").strip()
        if not value: p.error("Empty key")
        KEY.parent.mkdir(parents=True,exist_ok=True)
        KEY.write_text(value,encoding="utf-8")
        try: KEY.chmod(0o600)
        except OSError: pass
        print("Key stored locally. It has not yet been tested.")
        return
    if not a.symbols or len(a.symbols)>MAX_SYMBOLS: p.error("Specify 1-10 symbols")
    try:
        symbols=list(dict.fromkeys(ticker(t)[0] for t in a.symbols))
        key()
        from tradingagents_quant import fetch_prices
        end=date.today().isoformat()
        data,errors=fetch_prices(symbols,"1y",end,verify=False)
        report=audit(data,symbols,end,"1y")
        print(json.dumps(report,indent=2,allow_nan=False))
    except Exception as e:
        print(json.dumps({"error":str(e)}));raise SystemExit(1)
if __name__=="__main__": main()
