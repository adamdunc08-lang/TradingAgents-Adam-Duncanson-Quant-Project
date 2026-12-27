"""Local, auditable dividend reconstruction. Never edits source prices or trading state."""
import argparse
import json
import math
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tradingagents_data_reconcile as reconcile
import tradingagents_data_verify as verify

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"data_repair"
CLOSE_TOL_PCT=.01
ADJUSTMENT_TOL_PCT=.01

def major_unit(c):
    if c in ("GBp","GBX"):return "GBP",.01
    if c in ("GBP","USD"):return c,1.
    raise ValueError("Unsupported or missing currency")

def normalized_amount(amount,currency,quote_currency):
    base,scale=major_unit(currency);qb,qs=major_unit(quote_currency)
    val=float(amount)*scale/qs
    if base!=qb or not math.isfinite(val) or val<0:raise ValueError("Dividend currency/amount cannot be validated")
    return val

def rebuild(close,dividends):
    x=verify.clean(close); result=x.copy(); records=[]
    for date,amount in sorted(dividends.items()):
        d=pd.Timestamp(date)
        if d<=x.index[0] or d>x.index[-1]:
            continue # Outside anchor interval: constant scaling is removed from all originals.
        if d not in x.index:raise ValueError("Dividend ex-date missing from close history: "+date)
        previous=float(x.loc[x.index<d].iloc[-1])
        if not 0<=amount<previous:raise ValueError("Invalid dividend/previous-close ratio: "+date)
        factor=1-amount/previous
        result.loc[result.index<d]*=factor
        records.append({"date":date,"dividend_in_quote_units":amount,"previous_close":previous,"factor":factor})
    return result,records

def implied(close,adjusted,d):
    pos=close.index.get_loc(pd.Timestamp(d))
    if pos==0:return None
    a=adjusted/close
    return float(close.iloc[pos-1]*(1-a.iloc[pos-1]/a.iloc[pos]))

def repair_one(frame,meta):
    needed=["yahoo_close_reported","eodhd_close_in_inferred_yahoo_units","yahoo_adjusted","eodhd_adjusted"]
    if not all(c in frame for c in needed):raise ValueError("Comparable close or adjusted history missing")
    f=pd.DataFrame({c:verify.clean(frame[c]) for c in needed})
    if len(f)<100:raise ValueError("Fewer than 100 common sessions")
    if not meta.get("close_comparison_available") or meta.get("overlap",{}).get("date_agreement")!=1:
        raise ValueError("Both exact trading-date coverage and comparable close basis required")
    if len(f)!=meta["overlap"]["common_sessions"]:raise ValueError("CSV and reconciliation report observation counts differ")
    if str(f.index[0].date())!=meta["overlap"]["first_common"] or str(f.index[-1].date())!=meta["overlap"]["last_common"]:
        raise ValueError("CSV dates do not match report")
    split=meta.get("splits",{})
    div=meta.get("dividends",{})
    if split.get("status")!="reported_events_agree" or div.get("status")!="reported_events_agree":
        raise ValueError("Independent dividend and split records must agree")
    if split.get("events"):
        raise ValueError("Reported splits/share-count events require separate share-basis review; not repaired automatically")
    currency=meta["yahoo_quote_currency"];major_unit(currency)
    unit=float(meta["inferred_eodhd_to_yahoo_unit_multiplier"])
    if unit not in (.01,1.,100.):raise ValueError("Unknown EODHD quote conversion")
    dividends={}
    for event in div.get("events",[]):
        if event.get("status")!="match":raise ValueError("Unmatched dividend")
        a,b=event["yahoo"],event["eodhd"]
        d=event["date"]
        x=normalized_amount(a["amount"],a["currency"],currency)
        y=normalized_amount(b["amount"],b["currency"],currency)
        if not math.isclose(x,y,rel_tol=.005,abs_tol=1e-6):raise ValueError("Dividend mismatch after currency conversion")
        if d in dividends:raise ValueError("Duplicate dividend date")
        dividends[d]=y
    yc=f.yahoo_close_reported;ec=f.eodhd_close_in_inferred_yahoo_units
    # Remove constant scale from original adjusted series by anchoring to respective final raw closes.
    ya=f.yahoo_adjusted/f.yahoo_adjusted.iloc[-1]*yc.iloc[-1]
    ea=f.eodhd_adjusted/f.eodhd_adjusted.iloc[-1]*ec.iloc[-1]
    yr,records=rebuild(yc,dividends);er,_=rebuild(ec,dividends)
    # Compare against reference before making a repair claim.
    eod_diff=float(((er/ea-1)*100).abs().max())
    yahoo_diff=float(((yr/ya-1)*100).abs().max())
    close_delta=(yc/ec-1)*100
    return_delta=(yc.pct_change()-ec.pct_change())*10000
    dispute=close_delta.abs()>CLOSE_TOL_PCT
    return_flag=return_delta.abs()>25
    f["yahoo_adjusted_reconstructed"]=yr
    f["eodhd_adjusted_reconstructed"]=er
    f["closing_price_difference_pct"]=close_delta
    f["closing_return_difference_bps"]=return_delta
    f["disputed_close"]=dispute
    f["flagged_close_return"]=return_flag
    f["reconstructed_difference_pct"]=(yr/er-1)*100
    audit=[]
    for item in records:
        d=item["date"];amount=item["dividend_in_quote_units"]
        yi=implied(yc,ya,d);ei=implied(ec,ea,d)
        ratio=yi/amount if amount>0 else None
        kind="matches_reported_dividend" if math.isclose(yi,amount,rel_tol=.005,abs_tol=.001) else (
            "approximately_100x_underadjusted" if ratio is not None and .009<=ratio<=.011 else "adjustment_mismatch")
        audit.append({**item,"yahoo_implied_dividend":yi,"eodhd_implied_dividend":ei,"yahoo_implied_to_reported_ratio":ratio,"classification":kind})
    status="reconstructed_review_required"
    if eod_diff>ADJUSTMENT_TOL_PCT:
        status="reference_adjustment_disagrees_review_required"
    elif dispute.any() or return_flag.any():
        status="dividend_reconstruction_matches_reference_method_closes_disputed"
    else:
        status="candidate_reconstructed_history_no_material_close_conflicts"
    info={"status":status,"quote_currency":currency,"observations":len(f),
          "dividend_audit":audit,"maximum_yahoo_original_vs_reconstruction_pct":yahoo_diff,
          "maximum_eodhd_original_vs_reconstruction_pct":eod_diff,
          "maximum_reconstructed_cross_source_difference_pct":float(f.reconstructed_difference_pct.abs().max()),
          "disputed_close_dates":int(dispute.sum()),"flagged_close_return_dates":int(return_flag.sum()),
          "close_tolerance_pct":CLOSE_TOL_PCT,"adjustment_tolerance_pct":ADJUSTMENT_TOL_PCT,
          "disputes":[{"date":str(d.date()),"yahoo_close":float(yc.loc[d]),"eodhd_close_in_yahoo_units":float(ec.loc[d]),"difference_pct":float(close_delta.loc[d])} for d in f.index[dispute]],
          "candidate_not_certified":True}
    return f,info

def chart(f,path):
    fig,ax=plt.subplots(2,1,figsize=(11,7),sharex=True,constrained_layout=True)
    for col,label in [("yahoo_adjusted","Yahoo original"),("yahoo_adjusted_reconstructed","Yahoo reconstructed"),("eodhd_adjusted_reconstructed","EODHD reconstructed")]:
        ax[0].plot(f.index,f[col]/f[col].iloc[-1]*100,label=label)
    ax[0].set_ylabel("Rebased price");ax[0].legend()
    ax[1].plot(f.index,f.reconstructed_difference_pct,color="#344a3e",label="Reconstructed cross-source difference")
    ix=f.index[f.disputed_close]
    ax[1].scatter(ix,f.reconstructed_difference_pct.loc[ix],color="#b95353",label="Disputed close")
    ax[1].axhline(0,color="grey");ax[1].set_ylabel("Difference (%)");ax[1].legend()
    fig.savefig(path,dpi=150);plt.close(fig)

def sensitivity(frames,symbols):
    from tradingagents_quant import fit,backtest
    cols=["yahoo_adjusted","yahoo_adjusted_reconstructed","eodhd_adjusted","eodhd_adjusted_reconstructed"]
    a,b=symbols
    x=pd.concat([frames[a][cols].add_prefix(a+"|"),frames[b][cols].add_prefix(b+"|")],axis=1,join="inner").dropna()
    if len(x)<150:return {"status":"insufficient common observations"}
    report={"observations":len(x),"first":str(x.index[0].date()),"last":str(x.index[-1].date()),
            "method":"Identical matched dates, 70/30 split, independent fixed-hedge fits, 10 bps turnover, entry 2 / exit .5. Original and reconstructed adjusted closes tested separately. No borrowing or financing costs. Disputed closes retained in all scenarios; no investment signals."}
    for col in cols:
        try:
            p=x[[a+"|"+col,b+"|"+col]].copy();p.columns=[a,b]
            train=p.iloc[:int(.7*len(p))]
            r,_=fit(np.log(train))
            if not r["cointegration_supported_5pct"] or r["hedge_coefficient"]<=0 or r["spread_sd"]<=1e-9:
                report[col]={"status":"no strategy run: training gate failed","training_test":r};continue
            result,_=backtest(p,.7,10,2,.5);report[col]=result
        except Exception as e:report[col]={"status":"unavailable","reason":str(e)}
    return report

def latest_report(symbols):
    for p in sorted(reconcile.OUT.glob("*/report.json"),reverse=True):
        try:
            d=json.loads(p.read_text(encoding="utf-8"))
            if d.get("symbols")==symbols and all("overlap" in d.get("results",{}).get(t,{}) for t in symbols):return p
        except (ValueError,OSError):continue
    raise ValueError("No completed matching reconciliation report. Use --refresh to obtain one.")

def check_third(path,frames,infos):
    # Optional manually supplied, authorized closes in explicit units. A match is corroboration, not substitution.
    rows=pd.read_csv(path,dtype={"symbol":str,"date":str,"source":str,"currency":str})
    required={"symbol","date","close","currency","source"}
    if not required.issubset(rows.columns):raise ValueError("Third-source CSV requires symbol,date,close,currency,source")
    if rows[["symbol","date"]].duplicated().any():raise ValueError("Duplicate third-source entries")
    found=[]
    for _,r in rows.iterrows():
        t=verify.ticker(r.symbol)[0];d=pd.Timestamp(r.date)
        if t not in frames or d not in frames[t].index:raise ValueError("Third-source row outside repaired datasets")
        if pd.isna(r.source) or not str(r.source).strip():raise ValueError("Missing source reference")
        ref=normalized_amount(r.close,r.currency,infos[t]["quote_currency"])
        if ref<=0:raise ValueError("Invalid third-source close")
        x=frames[t].loc[d]
        y,e=float(x.yahoo_close_reported),float(x.eodhd_close_in_inferred_yahoo_units)
        my=abs(y/ref-1)*100<=CLOSE_TOL_PCT;me=abs(e/ref-1)*100<=CLOSE_TOL_PCT
        found.append({"symbol":t,"date":str(d.date()),"source":str(r.source),"close_in_quote_units":ref,
                      "corroborates":"both" if my and me else "Yahoo" if my else "EODHD" if me else "neither"})
    return found

def run(symbols,report_path=None,refresh=False,third=None,models=True):
    symbols=[verify.ticker(t)[0] for t in symbols]
    if len(symbols)!=2 or len(set(symbols))!=2:raise ValueError("Choose two distinct symbols")
    if refresh:
        r=reconcile.run(symbols); report_path=Path(r["report_file"])
    p=Path(report_path) if report_path else latest_report(symbols)
    source=json.loads(p.read_text(encoding="utf-8"))
    if source.get("symbols")!=symbols:raise ValueError("Requested symbols/order do not match report")
    out=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    infos={};frames={}; template=[]
    report={"symbols":symbols,"source_reconciliation_report":str(p.resolve()),"source_window":[source.get("start"),source.get("end")],
            "results":infos,"limitations":["Recent overlap only. No automatic price replacement or integration into production screening. Existing strict verification gate remains unchanged.",
              "Dividend reconstruction is on each provider's own closing series; neither is assumed to be the true close.",
              "Third-source records are local user-supplied evidence, not independently authenticated; no web scraping. Historical normalized prices are not executable trade prices."]}
    for t in symbols:
        try:
            meta=source["results"][t]
            f=pd.read_csv(p.parent/(t.replace(".","_")+"_comparison.csv"),index_col=0,parse_dates=True)
            f,info=repair_one(f,meta)
            stem=t.replace(".","_")
            csv=out/(stem+"_reconstructed.csv");png=out/(stem+"_repair.png")
            f.to_csv(csv);chart(f,png)
            info.update(csv=str(csv),chart=str(png));infos[t]=info;frames[t]=f
            for item in info["disputes"]:template.append({"symbol":t,"date":item["date"],"close":"","currency":info["quote_currency"],"source":""})
        except Exception as e:infos[t]={"status":"unavailable","reason":str(e)}
    if template:
        q=out/"third_source_template.csv";pd.DataFrame(template).to_csv(q,index=False);report["third_source_template"]=str(q)
    if third:report["third_source_checks"]=check_third(third,frames,infos)
    if models and len(frames)==2 and len({major_unit(infos[t]["quote_currency"])[0] for t in symbols})==1:
        report["sensitivity"]=sensitivity(frames,symbols)
    else:report["sensitivity"]={"status":"not run or comparable histories unavailable"}
    report["report_file"]=str(out/"report.json")
    from tradingagents_quant import sanitize,json_default
    report=sanitize(report)
    (out/"report.json").write_text(json.dumps(report,indent=2,default=json_default,allow_nan=False),encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--symbols",nargs=2,required=True)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--report",type=Path)
    mode.add_argument("--refresh",action="store_true")
    p.add_argument("--third-source",type=Path)
    a=p.parse_args()
    try:
        from tradingagents_quant import json_default
        print(json.dumps(run(a.symbols,a.report,a.refresh,a.third_source),indent=2,default=json_default,allow_nan=False))
    except Exception as e:
        print(json.dumps({"error":str(e)}));raise SystemExit(1)
if __name__=="__main__":main()
