"""Read-only Yahoo/EODHD reconciliation. No automatic repairs or orders."""
import argparse
import json
import math
import re
import sys
import tempfile
from datetime import date, datetime
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tradingagents_data_verify as v

OUT=Path(__file__).resolve().parent/"data_reconciliation"

def actions(kind,symbol,start,end):
    assert kind in ("div","splits")
    cache=v.OUT/"cache"/date.today().isoformat()
    cache.mkdir(parents=True,exist_ok=True)
    p=cache/(kind+"_"+symbol+"_"+start+"_"+end+".json")
    if p.exists():
        rows=json.loads(p.read_text(encoding="utf-8"))
    else:
        q=urlencode({"api_token":v.key(),"fmt":"json","from":start,"to":end})
        try:
            with urlopen("https://eodhd.com/api/"+kind+"/"+symbol+"?"+q,timeout=35) as r:
                rows=json.loads(r.read(4_000_000))
        except HTTPError as exc:
            raise ValueError(kind+" HTTP "+str(exc.code)+" (check quota, coverage or key)") from None
        except Exception:
            raise ValueError(kind+" request failed") from None
    fields=("date","value","currency") if kind=="div" else ("date","split")
    if not isinstance(rows,list) or any(not isinstance(r,dict) or not all(k in r for k in fields) for r in rows):
        raise ValueError("Invalid "+kind+" response")
    parsed=[]
    for r in rows:
        d=date.fromisoformat(r["date"]).isoformat()
        if not start<=d<=end: continue
        if kind=="div":
            amount=float(r["value"])
            if not math.isfinite(amount) or amount<0: raise ValueError("Invalid dividend")
            parsed.append({"date":d,"amount":amount,"currency":r["currency"]})
        else:
            a,b=map(float,r["split"].split("/"))
            if not math.isfinite(a) or not math.isfinite(b) or a<=0 or b<=0: raise ValueError("Invalid split")
            parsed.append({"date":d,"ratio":a/b})
    if len({r["date"] for r in parsed})!=len(parsed):
        raise ValueError("Multiple action records on same date; manual review required")
    if not p.exists():p.write_text(json.dumps([{k:r[k] for k in fields} for r in rows]),encoding="utf-8")
    return parsed

def get_yahoo(t,start,end):
    import yfinance as yf
    yf.set_tz_cache_location(tempfile.mkdtemp(prefix="ta_reconcile_"))
    obj=yf.Ticker(t)
    # Include recent events after last completed session so split basis can be compared.
    df=obj.history(start=start,end=(pd.Timestamp(date.today())+pd.Timedelta(days=1)).date().isoformat(),
                   interval="1d",auto_adjust=False,back_adjust=False,repair=False,actions=True,raise_errors=True)
    df.index=pd.to_datetime(df.index).tz_localize(None).normalize()
    if df.index.has_duplicates or not {"Close","Adj Close","Dividends","Stock Splits"}.issubset(df.columns):
        raise ValueError("Yahoo response missing required prices or actions")
    currency=obj.get_history_metadata().get("currency")
    div=[{"date":str(d.date()),"amount":float(x),"currency":currency} for d,x in df["Dividends"].items() if pd.notna(x) and x!=0]
    splits=[{"date":str(d.date()),"ratio":float(x)} for d,x in df["Stock Splits"].items() if pd.notna(x) and x!=0]
    return df.loc[start:end],div,splits,currency

def prices_eod(symbol,start,end):
    # Reuse verifier's daily cache, including raw close values.
    v.eod_prices(symbol,start,end)
    p=v.OUT/"cache"/date.today().isoformat()/(symbol+"_"+start+"_"+end+".json")
    f=pd.DataFrame(json.loads(p.read_text(encoding="utf-8")))
    f.index=pd.DatetimeIndex(pd.to_datetime(f.pop("date"))).normalize()
    return f.sort_index()

def major_amount(amount,currency):
    if currency in ("GBp","GBX"):return float(amount)/100,"GBP"
    if currency in ("GBP","USD"):return float(amount),currency
    return None,None

def compare_events(y,e,kind):
    if e is None:return {"status":"unavailable","events":[]}
    yy={r["date"]:r for r in y}; ee={r["date"]:r for r in e}
    records=[]
    for d in sorted(yy.keys()|ee.keys()):
        a,b=yy.get(d),ee.get(d)
        status="missing_from_one_source"
        if a is not None and b is not None:
            if kind=="split":
                status="match" if np.isclose(a["ratio"],b["ratio"],rtol=1e-6,atol=1e-8) else "different_ratio"
            else:
                x,c=major_amount(a["amount"],a["currency"]); z,k=major_amount(b["amount"],b["currency"])
                status="currency_unverified" if x is None or z is None or c!=k else ("match" if np.isclose(x,z,rtol=.005,atol=.0001) else "different_amount")
        records.append({"date":d,"yahoo":a,"eodhd":b,"status":status})
    return {"status":"reported_events_agree" if all(r["status"]=="match" for r in records) else "disagree_or_uncertain",
            "events":records,"note":"Empty matching lists mean no events returned, not proof no actions occurred."}

def split_adjust(raw,events):
    s=v.clean(raw)
    for r in events:
        ratio=r["ratio"]
        if not math.isfinite(ratio) or ratio<=0:raise ValueError("Invalid split factor")
        s.loc[s.index<pd.Timestamp(r["date"])]=s.loc[s.index<pd.Timestamp(r["date"])]/ratio
    return s

def analyse(y,e,yd,ys,ed,es,start,end):
    a=v.clean(y["Adj Close"]); b=v.clean(e["adjusted_close"])
    yclose=v.clean(y["Close"]); eraw=v.clean(e["close"])
    overlap=v.compare(a,b,start,end)
    dividends=compare_events(yd,ed,"dividend"); splits=compare_events(ys,es,"split")
    ix=a.index.intersection(b.index).intersection(yclose.index).intersection(eraw.index)
    if len(ix)<2: raise ValueError("Fewer than two common observations")
    f=pd.DataFrame({"yahoo_close_reported":yclose.loc[ix],"eodhd_raw_close":eraw.loc[ix],
                    "yahoo_adjusted":a.loc[ix],"eodhd_adjusted":b.loc[ix]})
    f["adjusted_return_difference_bps"]=(f.yahoo_adjusted.pct_change()-f.eodhd_adjusted.pct_change())*10000
    # Yahoo Close normally split-adjusted; EODHD raw must first use matching split histories.
    # Never claim a raw price comparison on unknown or disagreeing split basis.
    raw_comparable=splits["status"]=="reported_events_agree"
    if raw_comparable:
        adjclose=split_adjust(eraw,es).loc[ix]
        f["eodhd_split_adjusted_close"]=adjclose
        ratio=float(f.yahoo_close_reported.iloc[-1]/adjclose.iloc[-1])
        unit=min([.01,1.,100.],key=lambda x:abs(math.log(ratio/x)))
        if abs(ratio/unit-1)>.02:
            raw_comparable=False
        else:
            f["eodhd_close_in_inferred_yahoo_units"]=adjclose*unit
            f["close_return_difference_bps"]=(f.yahoo_close_reported.pct_change()-adjclose.pct_change())*10000
            f["close_level_difference_pct"]=(f.yahoo_close_reported/(adjclose*unit)-1)*100
    if not raw_comparable:
        unit=None
        f["close_return_difference_bps"]=np.nan
        f["close_level_difference_pct"]=np.nan
    f["rebased_adjusted_difference_pct"]=((f.yahoo_adjusted/f.yahoo_adjusted.iloc[-1])/(f.eodhd_adjusted/f.eodhd_adjusted.iloc[-1])-1)*100
    event_records=dividends["events"]+splits["events"]
    flags=[]
    for d,row in f.iloc[1:].iterrows():
        x=row.adjusted_return_difference_bps
        raw=row.close_return_difference_bps
        level=row.close_level_difference_pct
        if abs(x)<=25 and (pd.isna(raw) or abs(raw)<=25) and (pd.isna(level) or abs(level)<=.25):continue
        nearby=[r for r in event_records if abs((pd.Timestamp(r["date"])-d).days)<=3]
        if pd.isna(raw):reason="split basis or unit comparison unavailable"
        elif abs(raw)>25 or abs(level)>.25:reason="closing-price conflict; unresolved"
        elif any(r["status"]=="match" for r in nearby):reason="possible corporate-action adjustment difference; not proven"
        else:reason="adjusted-price conflict; no corroborated nearby corporate action"
        flags.append({"date":str(d.date()),"adjusted_return_difference_bps":float(x),
                      "close_return_difference_bps":None if pd.isna(raw) else float(raw),
                      "close_level_difference_pct":None if pd.isna(level) else float(level),
                      "nearby_events":nearby,"classification":reason})
    # Heuristic score, not a probability. No automatic gate override.
    frac=len(flags)/max(1,len(f)-1)
    score=40*overlap["date_agreement"]+40*(1-min(1,frac*10))
    score+=10 if dividends["status"]=="reported_events_agree" else 0
    score+=10 if raw_comparable else 0
    if overlap["status"]!="corroborated_overlap" or flags or not raw_comparable or dividends["status"]!="reported_events_agree":score=min(score,69)
    if len(ix)<100:score=min(score,39)
    return {"overlap":overlap,"dividends":dividends,"splits":splits,
            "close_comparison_available":raw_comparable,"inferred_eodhd_to_yahoo_unit_multiplier":unit,
            "flagged_dates":len(flags),"largest_flags":sorted(flags,key=lambda r:abs(r["adjusted_return_difference_bps"]),reverse=True)[:12],
            "heuristic_data_quality_score_out_of_100":round(score,1),
            "score_note":"Heuristic: 40 date agreement, 40 discrepancy-rate component, 10 dividend event agreement, 10 comparable split/close basis; capped 69 for unresolved/unavailable checks and 39 for <100 sessions. Cannot certify identity, correctness or full history."},f,flags

def plot(f,out):
    fig,ax=plt.subplots(3,1,figsize=(11,9),sharex=True,constrained_layout=True)
    for col,label in [("yahoo_adjusted","Yahoo"),("eodhd_adjusted","EODHD")]:
        ax[0].plot(f.index,f[col]/f[col].iloc[-1]*100,label=label)
    ax[0].set_title("Adjusted close rebased to 100 on final common date");ax[0].legend()
    ax[1].plot(f.index,f.adjusted_return_difference_bps,label="Adjusted return delta",color="#a14440")
    ax[1].plot(f.index,f.close_return_difference_bps,label="Comparable close return delta",color="#344a3e")
    for vline in [-25,25]:ax[1].axhline(vline,linestyle="--",color="gray")
    ax[1].set_ylabel("Difference (bps)");ax[1].legend()
    ax[2].plot(f.index,f.rebased_adjusted_difference_pct,color="#344a3e")
    ax[2].set_ylabel("Rebased difference (%)")
    fig.savefig(out,dpi=150);plt.close(fig)

def compare_models(frames,symbols,out):
    # Separate fixed-hedge models fitted on identical dates, no pooling or source substitution.
    from tradingagents_quant import fit,backtest
    a,b=symbols; cols=["yahoo_adjusted","eodhd_adjusted"]
    joined=pd.concat([frames[a][cols].add_prefix(a+"|"),frames[b][cols].add_prefix(b+"|")],axis=1,join="inner").dropna()
    if len(joined)<150:return {"status":"insufficient common history"}
    report={"common_sessions":len(joined),"first":str(joined.index[0].date()),"last":str(joined.index[-1].date()),
            "method":"Fixed hedge Engle-Granger; chronological 70/30 split, same dates and settings. Entry 2, exit 0.5, 10 bps turnover. No borrowing, financing or realistic execution/slippage costs. Diagnostic only, not walk-forward or seven-model comparison."}
    curves={}
    for name,col in [("Yahoo Finance","yahoo_adjusted"),("EODHD","eodhd_adjusted")]:
        try:
            price=joined[[a+"|"+col,b+"|"+col]].copy();price.columns=[a,b]
            train=price.iloc[:int(.7*len(price))]
            r,_=fit(np.log(train))
            if not r["cointegration_supported_5pct"] or r["hedge_coefficient"]<=0 or r["spread_sd"]<=1e-9:
                report[name]={"status":"no strategy run: training gate failed","training_test":r};continue
            result,bt=backtest(price,.7,10,2,.5)
            report[name]=result
            if not bt.empty:
                label="yahoo" if name=="Yahoo Finance" else "eodhd"
                bt.to_csv(out/(label+"_backtest.csv"))
                curves[name]=bt.equity
        except Exception as exc: report[name]={"status":"unavailable","reason":str(exc)}
    if curves:
        fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
        for name,curve in curves.items():ax.plot(curve.index,curve,label=name)
        ax.axhline(1,color="gray",linestyle="--");ax.legend();ax.set_title("Separate diagnostic backtests (not trading advice)")
        fig.savefig(out/"provider_backtests.png",dpi=150);plt.close(fig)
        report["chart"]=str(out/"provider_backtests.png")
    return report

def run(symbols):
    v.key()
    symbols=list(dict.fromkeys(v.ticker(t)[0] for t in symbols))
    if len(symbols)!=2:raise ValueError("Choose 2 distinct UK or US equities or ETFs")
    start,end=v.window(date.today().isoformat())
    out=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    report={"start":start,"end":end,"symbols":symbols,"results":{},"limitations":[
        "Free recent overlap only. Yahoo Close is generally split-adjusted; EODHD Close is as traded. Reconstructed comparable closes and inferred unit scaling are not independently authenticated.",
        "Nearby actions are hypotheses, never automatic explanations. No correction, trading signal, paper trade or verification gate override.",
        "Provider agreement and heuristic scores are not proof of accuracy, identity or profitability."]}
    frames={}; currencies={}
    for t in symbols:
        try:
            _,eod=v.ticker(t)
            y,yd,ys,currency=get_yahoo(t,start,end);currencies[t]={"GBp":"GBP","GBX":"GBP"}.get(currency,currency)
            e=prices_eod(eod,start,end)
            errors={}
            try:ed=actions("div",eod,start,date.today().isoformat())
            except Exception as exc:ed=None;errors["dividends"]=str(exc)
            try:es=actions("splits",eod,start,date.today().isoformat())
            except Exception as exc:es=None;errors["splits"]=str(exc)
            r,f,flags=analyse(y,e,yd,ys,ed,es,start,end)
            name=t.replace(".","_")
            f.to_csv(out/(name+"_comparison.csv"))
            (out/(name+"_flags.json")).write_text(json.dumps(flags,indent=2,allow_nan=False),encoding="utf-8")
            plot(f,out/(name+"_discrepancy.png"))
            r.update(eodhd_symbol=eod,yahoo_quote_currency=currency,action_errors=errors,chart=str(out/(name+"_discrepancy.png")),csv=str(out/(name+"_comparison.csv")),flags_file=str(out/(name+"_flags.json")))
            report["results"][t]=r;frames[t]=f
        except Exception as exc:report["results"][t]={"status":"unavailable","reason":str(exc)}
    if len(frames)==2 and len(set(currencies.values()))==1 and None not in currencies.values():
        report["separate_backtests"]=compare_models(frames,symbols,out)
    else:report["separate_backtests"]={"status":"unavailable: both histories and matching quote currencies required"}
    report["report_file"]=str(out/"report.json")
    from tradingagents_quant import sanitize,json_default
    report=sanitize(report)
    (out/"report.json").write_text(json.dumps(report,indent=2,default=json_default,allow_nan=False),encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument("--symbols",nargs=2,required=True);a=p.parse_args()
    try:
        from tradingagents_quant import json_default
        print(json.dumps(run(a.symbols),indent=2,default=json_default,allow_nan=False))
    except Exception as exc:
        print(json.dumps({"error":str(exc)}));raise SystemExit(1)
if __name__=="__main__":main()

