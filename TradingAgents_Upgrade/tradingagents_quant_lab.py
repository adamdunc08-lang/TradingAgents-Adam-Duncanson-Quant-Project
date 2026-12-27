"""Local equity research and virtual paper portfolio. No broker, orders or live execution."""
import argparse
import csv
import io
import itertools
import json
import math
import os
import re
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
import yfinance as yf
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.diagnostic import breaks_cusumolsresid
from tradingagents_quant import fetch_prices, aligned, fit, adf_p, rolling, sanitize, json_default, yahoo_ticker

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "quant_lab"
INDEX = {
    "FTSE100": ("https://en.wikipedia.org/wiki/FTSE_100_Index", 90, True),
    "FTSE250": ("https://en.wikipedia.org/wiki/FTSE_250_Index", 225, True),
    "SP500": ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", 450, False),
    "NASDAQ100": ("https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies", 90, False),
}
FEE = .001
BORROW = .03
ALLOCATION = .20
MAX_POSITIONS = 3

def write_json(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(sanitize(result), default=json_default, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(temporary, path)

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def emit(result):
    print(json.dumps(sanitize(result), default=json_default, indent=2, allow_nan=False))

def clean_text(v):
    return re.sub(r"\[[^\]]*\]", "", str(v)).strip()

def ticker_value(v, uk):
    t = clean_text(v).upper()
    if uk:
        t = t[:-2] if t.endswith(".L") else t
        t = t.rstrip(".").replace(".", "-") + ".L"
    else:
        t = t.replace(".", "-")
    if not re.fullmatch(r"[A-Z0-9][A-Z0-9.-]{0,19}", t):
        return None
    return t

def universe(index, csv_path=None):
    url, minimum, uk = INDEX[index]
    if csv_path:
        df = pd.read_csv(csv_path, dtype=str)
        if not {"ticker","sector"}.issubset(df.columns):
            raise ValueError("Universe CSV must have ticker and sector columns; company is optional")
        ticker_col, sector_col, name_col = "ticker", "sector", "company"
        source = str(Path(csv_path).resolve())
    else:
        req = Request(url, headers={"User-Agent": "TradingAgentsQuantLab/1.0 (personal research; educational)"})
        with urlopen(req, timeout=30) as response:
            body = response.read()
        tables = pd.read_html(io.BytesIO(body))
        candidates=[]
        for df in tables:
            df.columns = [str(c[-1] if isinstance(c,tuple) else c).strip() for c in df.columns]
            tk = next((c for c in df.columns if c.lower() in ("ticker","symbol","epic")), None)
            sec = next((c for c in df.columns if c.lower() in ("gics sector","icb industry","sector") or
                        "classification benchmark sector" in c.lower()), None)
            nm = next((c for c in df.columns if c.lower() in ("company","security","name")), None)
            if tk and sec and len(df) >= minimum:
                candidates.append((len(df),df,tk,sec,nm))
        if not candidates:
            raise ValueError("Unable to identify current constituent table. Use --universe-file with ticker,sector,company CSV.")
        _,df,ticker_col,sector_col,name_col = max(candidates,key=lambda x:x[0])
        source=url
    rows={}
    for _,r in df.iterrows():
        ticker=ticker_value(r[ticker_col],uk)
        sector=clean_text(r[sector_col])
        if ticker and sector and sector.lower() not in ("nan","none"):
            rows[ticker]={"ticker":ticker,"sector":sector,"company":clean_text(r.get(name_col,ticker))}
    if not csv_path and len(rows)<minimum:
        raise ValueError("Constituent list incomplete; refusing to label it as the complete index.")
    if len(rows)<2:
        raise ValueError("Fewer than two index constituents")
    return list(rows.values()), source

def balanced(rows, limit):
    groups={}
    for row in sorted(rows,key=lambda r:r["ticker"]):
        groups.setdefault(row["sector"],[]).append(row)
    result=[]
    # Round robin from sectors with pairs, selecting two initially so small screens retain pair candidates.
    groups={k:v for k,v in groups.items() if len(v)>=2}
    while groups and (not limit or len(result)<limit):
        for k in sorted(list(groups)):
            for _ in range(2):
                if groups[k] and (not limit or len(result)<limit):
                    result.append(groups[k].pop(0))
            if not groups[k]: del groups[k]
            if limit and len(result)>=limit: break
    return result

def quote_currency(ticker):
    try:
        c=yf.Ticker(ticker).get_history_metadata().get("currency")
        return {"GBp":"GBP","GBX":"GBP"}.get(c,c)
    except Exception:
        return None

def cached_prices(tickers, period, asof, refresh=False):
    # Cache per day and lookback. Sequential calls in existing helper avoid SQLite locks.
    cache=BASE/"cache"/asof/period
    cache.mkdir(parents=True,exist_ok=True)
    data,errors={},{}
    missing=[]
    for t in sorted(set(tickers)):
        if not re.fullmatch(r"[A-Za-z0-9^][A-Za-z0-9.^=_-]{0,31}",t):
            raise ValueError("Unsupported ticker spelling: "+t)
        path=cache/(t+".csv")
        try:
            if refresh: raise FileNotFoundError()
            frame=pd.read_csv(path, index_col=0, parse_dates=True)
            data[t]=frame["close"].astype(float).rename(t)
        except Exception:
            missing.append(t)
    for i in range(0,len(missing),20):
        batch=missing[i:i+20]
        print("Downloading histories "+str(i+1)+"-"+str(i+len(batch))+" of "+str(len(missing)),file=sys.stderr,flush=True)
        result,err=fetch_prices(batch,period,asof,verify=False)
        errors.update(err);data.update(result)
        for t,s in result.items():
            s.rename("close").to_csv(cache/(t+".csv"))
    from tradingagents_data_verify import gate
    return gate(data, errors, sorted(set(tickers)), period, asof)

def model(logp):
    r,spread=fit(logp)
    keys=("intercept","hedge_coefficient","spread_mean","spread_sd","pvalue","consistent_with_I1","cointegration_supported_5pct")
    m={k:r[k] for k in keys}
    m["train_end"]=str(logp.index[-1].date())
    if not all(math.isfinite(float(m[k])) for k in ("intercept","hedge_coefficient","spread_mean","spread_sd","pvalue")) or m["spread_sd"]<=1e-9 or m["hedge_coefficient"]<=0:
        raise ValueError("Degenerate/non-positive hedge")
    return m

def spread_for(logp,m):
    return logp.iloc[:,0]-m["intercept"]-m["hedge_coefficient"]*logp.iloc[:,1]

def validate(prices,m, include_latest=False):
    logp=np.log(prices)
    before=logp if include_latest else logp.iloc[:-1]
    val=before.loc[before.index>pd.Timestamp(m["train_end"])]
    issues=[]
    if not m["cointegration_supported_5pct"]: issues.append("Training I(1)/cointegration failed")
    if len(val)<252: return {"valid":False,"issues":issues+["Less than 252 validation observations"],"validation_observations":len(val)}
    r,_=fit(val.iloc[-252:],tests=False)
    fixed=spread_for(val,m)
    p=adf_p(fixed)
    bchange=abs(r["hedge_coefficient"]-m["hedge_coefficient"])/m["hedge_coefficient"]
    recent=fixed.iloc[-126:]
    shift=abs(recent.iloc[-63:].mean()-recent.iloc[:63].mean())/m["spread_sd"]
    ro=rolling(val,252,21)
    expected=1+(len(val)-252)//21
    fraction=float((ro["pvalue"]<.05).mean()) if len(ro) else 0.
    if not math.isfinite(p) or p>=.05: issues.append("Fixed spread failed held-out stationarity")
    if not math.isfinite(r["pvalue"]) or r["pvalue"]>=.05: issues.append("Recent 252-day cointegration failed")
    if not math.isfinite(bchange) or bchange>.30: issues.append("Hedge changed over 30%")
    if not math.isfinite(shift) or shift>1.5: issues.append("Residual mean shift exceeds 1.5 training standard deviations")
    if len(ro)<max(3,math.ceil(expected*.8)) or fraction<.5: issues.append("Rolling support insufficient")
    # CUSUM is an additional diagnostic only: serial dependence and I(1) regressors complicate p-value inference.
    try:
        import statsmodels.api as sm
        sample=val.iloc[-252:]
        ols=sm.OLS(sample.iloc[:,0],sm.add_constant(sample.iloc[:,1])).fit()
        _,cusum_p,_=breaks_cusumolsresid(ols.resid,ddof=2)
    except Exception: cusum_p=None
    return {"valid":not issues,"issues":issues,"validation_observations":len(val),
            "heldout_adf_p":p,"recent_coint_p":r["pvalue"],"recent_beta":r["hedge_coefficient"],
            "relative_beta_change":bchange,"mean_shift_in_training_sd":float(shift),
            "rolling_tests":len(ro),"rolling_fraction":fraction,"cusum_diagnostic_p":cusum_p,
            "cusum_note":"Descriptive only; standard CUSUM assumptions may not hold for serially dependent cointegrated prices."}

def zlatest(prices,m):
    return float((spread_for(np.log(prices),m).iloc[-1]-m["spread_mean"])/m["spread_sd"])

def decision(z, valid, position=0):
    if not valid: return ("EXIT" if position else "INVALID",0)
    if position:
        if (position==1 and (z>=-.5 or z<=-4)) or (position==-1 and (z<=.5 or z>=4)): return "EXIT",0
        return "HOLD",position
    if abs(z)>=4 or abs(z)<2: return "WAIT",0
    return "LONG_SHORT",1 if z<0 else -1

def scan(a):
    rows,source=universe(a.index,a.universe_file)
    if a.sector: rows=[r for r in rows if a.sector.lower() in r["sector"].lower()]
    if len(rows)<2: raise ValueError("Insufficient members for selected sector")
    selected=balanced(rows,a.limit)
    if len(selected)<2: raise ValueError("No sector has two eligible members")
    cutoff=date.today().isoformat()
    data,errors=cached_prices([r["ticker"] for r in selected],a.period,cutoff,a.refresh)
    start=pd.Timestamp(cutoff)-pd.DateOffset(years=int(a.period[:-1]))
    end=pd.Timestamp(cutoff)
    discovery_end=start+(end-start)*.30
    train_end=start+(end-start)*.70
    groups={}
    for r in selected:
        if r["ticker"] in data: groups.setdefault(r["sector"],[]).append(r["ticker"])
    pre=[];possible=0
    for sector,tickers in sorted(groups.items()):
        for x,y in itertools.combinations(sorted(tickers),2):
            possible+=1
            try:
                prices=aligned(data,x,y)
                disc=np.log(prices.loc[prices.index<discovery_end]).diff().dropna()
                if len(disc)<180:continue
                c=float(disc.iloc[:,0].corr(disc.iloc[:,1]))
                if math.isfinite(c) and c>=a.min_corr: pre.append((c,x,y,sector))
            except Exception:continue
    pre.sort(reverse=True)
    # Allocate formal test budget across sectors rather than allowing a single
    # high-correlation sector to consume all available tests.
    queues={}
    for candidate in pre: queues.setdefault(candidate[3],[]).append(candidate)
    choices=[]
    from collections import deque
    queues={k:deque(v) for k,v in queues.items()}
    while queues and len(choices)<a.max_tests:
        for sec in sorted(list(queues)):
            choices.append(queues[sec].popleft())
            if not queues[sec]:del queues[sec]
            if len(choices)>=a.max_tests:break
    results=[];watch=[];currencies={}
    expected_currency="GBP" if INDEX[a.index][2] else "USD"
    for _,(c,x,y,sector) in enumerate(choices):
        row={"first":x,"second":y,"sector":sector,"discovery_return_correlation":c}
        try:
            for ticker in (x,y):
                if ticker not in currencies: currencies[ticker]=quote_currency(ticker)
            if currencies[x]!=expected_currency or currencies[y]!=expected_currency:
                raise ValueError("Quote currency unavailable or different from index currency")
            prices=aligned(data,x,y)
            logp=np.log(prices.loc[(prices.index>=discovery_end)&(prices.index<train_end)])
            if len(logp)<252: raise ValueError("Insufficient training observations")
            m=model(logp)
            row.update(training_p=m["pvalue"], model=m)
        except Exception as e:row["error"]=str(e)
        results.append(row)
    if results:
        _,qs,_,_=multipletests([r.get("training_p",1.) for r in results],method="fdr_by")
        for r,q in zip(results,qs):
            r["adjusted_p"]=float(q)
            r["fdr_pass"]=bool(q<.05 and r.get("model",{}).get("cointegration_supported_5pct",False))
            if r["fdr_pass"]:
                m=r["model"]; x,y=r["first"],r["second"]
                try:
                    prices=aligned(data,x,y)
                    v=validate(prices,m)
                    z=zlatest(prices,m)
                    r.update(validation=v,z=z,signal=decision(z,v["valid"])[0])
                    watch.append({"first":x,"second":y,"sector":r["sector"],"model":m,"adjusted_p":float(q),"period":a.period})
                except Exception as e:
                    r["validation_error"]=str(e)
    results.sort(key=lambda r:r.get("training_p",1.))
    watch.sort(key=lambda r:r["adjusted_p"])
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder=BASE/a.index/"scans"/stamp
    folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(selected).to_csv(folder/"universe.csv",index=False)
    pd.DataFrame(results).to_csv(folder/"pairs.csv",index=False)
    # Scoped sector/subset scans still replace the watchlist only when explicitly requested.
    if a.watch and results:
        write_json(BASE/a.index/"watchlist.json",{"index":a.index,"created":cutoff,"source":str(folder),"pairs":watch[:a.max_watch]})
    sector_results=[]
    for sec in sorted(groups):
        rsec=[r for r in results if r["sector"]==sec]
        sector_results.append({"sector":sec,"members_with_history":len(groups[sec]),
                               "pairs_tested":sum("training_p" in r for r in rsec),
                               "pairs_fdr_pass":sum(bool(r.get("fdr_pass")) for r in rsec)})
    report={"index":a.index,"source":source,"scope":a.sector or "all sectors","universe_members":len(rows),
            "sampled_members":len(selected),"downloaded_members":len(data),"download_errors":errors,
            "within_sector_pairs_with_data":possible,"passed_discovery_prefilter":len(pre),
            "attempted_formal_tests":len(choices),"completed_formal_tests":sum("training_p" in r for r in results),
            "fdr_passing_pairs":len(watch),"watchlist_written":bool(a.watch and results),
            "watchlist_pairs":len(watch[:a.max_watch]),"latest_watchlist_path":str(BASE/a.index/"watchlist.json"),
            "sector_results":sector_results,"top_pairs":results[:15],"full_pair_csv":str(folder/"pairs.csv"),
            "report_file":str(folder/"report.json"),
            "method":"Current index membership; sector-balanced symbol sample and formal test budget; same-sector pairing; first 30% history correlation prefilter; next 40% Engle-Granger/I(1); BY FDR over attempted formal tests (failed tests p=1); final 30% validation. Prefilter/test separation reduces data reuse but does not eliminate time-series dependence or current-universe survivorship bias. No historic membership reconstruction. No orders."}
    write_json(folder/"report.json",report)
    return report

def metrics(returns):
    if not len(returns): return {"sessions":0}
    r=pd.Series(returns,dtype=float);eq=(1+r).cumprod()
    vol=r.std(ddof=1); dd=(eq/eq.cummax().clip(lower=1)-1).min()
    return {"sessions":len(r),"total_return":float(eq.iloc[-1]-1),
            "annualized_return":float(eq.iloc[-1]**(252/len(r))-1) if eq.iloc[-1]>0 else None,
            "annualized_volatility":float(vol*math.sqrt(252)) if len(r)>1 else None,
            "sharpe_zero_rf":float(r.mean()/vol*math.sqrt(252)) if vol>0 else None,"max_drawdown":float(dd)}

def walk(a):
    x,y=map(yahoo_ticker,a.pair)
    if x==y:raise ValueError("Different symbols required")
    # Enforce a shared quote currency; do not convert FX.
    cash=[quote_currency(t) for t in (x,y)]
    if None in cash or cash[0]!=cash[1]: raise ValueError("Unconfirmed or different quote currencies")
    d,err=cached_prices([x,y],a.period,date.today().isoformat())
    prices=aligned(d,x,y)
    train_n,val_n,test_n=504,315,63
    folds=[];daily=[];entries=0
    # Fixed non-overlapping test folds. Only prior observations used for fitting and validation.
    for stop in range(train_n+val_n,len(prices),test_n):
        train=prices.iloc[stop-val_n-train_n:stop-val_n]
        val=prices.iloc[stop-val_n:stop]
        test=prices.iloc[stop:stop+test_n]
        row={"train_end":str(train.index[-1].date()),"test_start":str(test.index[0].date()),"test_end":str(test.index[-1].date())}
        allowed=False;direction=0;pending=0;vals=[]
        try:
            m=model(np.log(train));v=validate(pd.concat([train,val]),m,include_latest=True)
            allowed=v["valid"];row.update(validation=v,training_p=m["pvalue"])
        except Exception as e:row["error"]=str(e)
        prev=val.iloc[-1];funds=1.;signed=np.zeros(2)
        for i,(day,px) in enumerate(test.iterrows()):
            before=funds
            if allowed:
                pnl=float(np.sum(signed*(px.to_numpy()/prev.to_numpy()-1)))
                short=float(np.abs(signed[signed<0]).sum())
                funds+=pnl-short*BORROW*max(1,(day-pd.Timestamp(prev.name)).days)/365
                signed*=px.to_numpy()/prev.to_numpy()
                if pending!=direction:
                    funds-=float(np.abs(signed).sum())*FEE
                    signed*=0
                    if pending and funds>0:
                        beta=m["hedge_coefficient"]
                        signed=np.array([pending,-pending*beta])*funds/(1+beta)
                        funds-=float(np.abs(signed).sum())*FEE;entries+=1
                    direction=pending
                z=float((np.log(float(px.iloc[0]))-m["intercept"]-m["hedge_coefficient"]*np.log(float(px.iloc[1]))-m["spread_mean"])/m["spread_sd"])
                _,pending=decision(z,True,direction)
                if i==len(test)-1: # liquidate at fold boundary; no overnight positions between folds
                    funds-=float(np.abs(signed).sum())*FEE;signed*=0;direction=0;pending=0
            value=funds/before-1 if before>0 else 0
            vals.append(value);daily.append({"date":str(day.date()),"return":value,"fold_pass":allowed})
            prev=px
            if funds<=0:break
        row.update(eligible=allowed,performance=metrics(vals));folds.append(row)
        if funds<=0:break
    folder=BASE/"walk_forward"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(daily).to_csv(folder/"daily_returns.csv",index=False)
    result={"pair":[x,y],"folds":folds,"metrics":metrics([r["return"] for r in daily]),"entries":entries,
            "passing_folds":sum(r["eligible"] for r in folds),"fold_count":len(folds),
            "costs":{"turnover_fee":FEE,"annual_short_borrow_assumption":BORROW},
            "report_file":str(folder/"report.json"),"note":"504 train / 315 validation / 63 non-overlapping test days. Fixed model per fold. Signals at close, next-close execution; exit at fold boundary. Gates evaluated before fold, not daily within fold. Single-pair descriptive test, not entire universe selection or independent confirmation; current selection may introduce bias. Borrow cost illustrative, no actual quotes."}
    write_json(folder/"report.json",result)
    return result

def pair_key(x,y):return x+"__"+y

def monitor(a):
    folder=BASE/a.index
    watchfile=folder/"watchlist.json"
    if not watchfile.exists(): raise ValueError("No watchlist yet. Run scan with --watch first.")
    watch=read_json(watchfile)["pairs"]
    bookfile=folder/"paper_book.json"
    book=read_json(bookfile) if bookfile.exists() else {"equity":100000.,"positions":{},"pending":{},"events":[],"last_marks":{},"peak_equity":100000.}
    entries={pair_key(w["first"],w["second"]):w for w in watch}
    # Existing positions and pending orders retain their original frozen model.
    for k,record in list(book["positions"].items())+list(book["pending"].items()):
        entries[k]=record["watch"]
    tickers=sorted({r[s] for r in entries.values() for s in ("first","second")})
    data,errors=cached_prices(tickers,"10y",date.today().isoformat()) if tickers else ({},{})
    latest={};warnings=[];signals=[]
    def event(day,key,kind,extra=None):
        book["events"].append({"date":day,"pair":key,"event":kind,**(extra or {})})
    # Process mark-to-market and previously queued orders for each observed trading date.
    histories={}
    currency={t:quote_currency(t) for t in tickers}
    expected="GBP" if INDEX[a.index][2] else "USD"
    for k,w in entries.items():
        try:
            if currency[w["first"]]!=expected or currency[w["second"]]!=expected:raise ValueError("Quote currency unconfirmed or changed")
            p=aligned(data,w["first"],w["second"])
            if any(data[t].index[-1]!=p.index[-1] for t in (w["first"],w["second"])):raise ValueError("Unaligned latest session")
            if (date.today()-p.index[-1].date()).days>7:raise ValueError("Stale history")
            histories[k]=p
        except Exception as e:warnings.append(k+": "+str(e))
    # Entry/exit orders can only execute on a close AFTER their creation date.
    later_dates=set()
    for k,p in histories.items():
        marker=book["last_marks"].get(k)
        if marker:
            later_dates.update(str(t.date()) for t in p.index if str(t.date())>marker)
        elif k in book["pending"]:
            later_dates.update(str(t.date()) for t in p.index if str(t.date())>book["pending"][k]["signal_date"])
    for day in sorted(later_dates):
        for k,p in histories.items():
            timestamp=pd.Timestamp(day)
            if timestamp not in p.index:continue
            marker=book["last_marks"].get(k)
            if marker and day<=marker:continue
            if k in book["positions"]:
                pos=book["positions"][k]
                if marker is None or pd.Timestamp(marker) not in p.index:
                    warnings.append(k+": missing mark history; position frozen")
                    continue
                ratio=p.loc[timestamp].to_numpy()/p.loc[pd.Timestamp(marker)].to_numpy()
                exp=np.array(pos["exposures"],dtype=float)
                pnl=float(np.sum(exp*(ratio-1)))
                cost=float(np.abs(exp[exp<0]).sum())*BORROW*(timestamp-pd.Timestamp(marker)).days/365
                book["equity"]+=pnl-cost
                pos["exposures"]=(exp*ratio).tolist()
                event(day,k,"MARK",{"pnl":pnl,"borrow":cost})
            order=book["pending"].get(k)
            if order and day>order["signal_date"]:
                if k in book["positions"] and order["direction"]==0:
                    fee=sum(abs(v) for v in book["positions"][k]["exposures"])*FEE
                    book["equity"]-=fee;del book["positions"][k]
                    event(day,k,"PAPER_EXIT",{"fee":fee})
                elif order["direction"] and k not in book["positions"] and book["equity"]>0 and len(book["positions"])<MAX_POSITIONS:
                    held_symbols={s for pos in book["positions"].values() for s in (pos["watch"]["first"],pos["watch"]["second"])}
                    if not ({order["watch"]["first"],order["watch"]["second"]}&held_symbols):
                        gross=book["equity"]*ALLOCATION
                        beta=order["watch"]["model"]["hedge_coefficient"];direction=order["direction"]
                        ex=[direction*gross/(1+beta),-direction*gross*beta/(1+beta)]
                        book["equity"]-=gross*FEE
                        book["positions"][k]={"direction":direction,"exposures":ex,"watch":order["watch"]}
                        event(day,k,"PAPER_ENTRY",{"gross":gross,"direction":direction,"fee":gross*FEE})
                    else:event(day,k,"SKIPPED_OVERLAPPING_SYMBOL")
                else:event(day,k,"SKIPPED_ORDER")
                del book["pending"][k]
            book["last_marks"][k]=day
        book["peak_equity"]=max(book["peak_equity"],book["equity"])
    for k,w in entries.items():
        if k not in histories:continue
        p=histories[k];day=str(p.index[-1].date())
        if k in book["positions"] and book["last_marks"].get(k)!=day:
            warnings.append(k+": outstanding mark discrepancy; no new signal");continue
        if k in book["pending"]:continue
        pos=book["positions"].get(k)
        direction=pos["direction"] if pos else 0
        try:
            m=w["model"]
            val=validate(p,m)
            z=zlatest(p,m)
            status,target=decision(z,val["valid"] and w["adjusted_p"]<.05,direction)
        except Exception as e:
            # Data/computation failure is not a reliable mark or an exit price.
            warnings.append(k+": validation unavailable: "+str(e));continue
        signals.append({"pair":k,"date":day,"status":status,"z":z,"validation":val,
                        "long_candidate":w["first"] if status=="LONG_SHORT" and target==1 else w["second"] if status=="LONG_SHORT" else None,
                        "short_candidate":w["second"] if status=="LONG_SHORT" and target==1 else w["first"] if status=="LONG_SHORT" else None})
        book["last_marks"][k]=day
        if target!=direction:
            # One queued next-close action per pair/date. Re-running same session never duplicates fills.
            book["pending"][k]={"signal_date":day,"direction":target,"watch":w}
            event(day,k,"QUEUED_VIRTUAL_ACTION",{"direction":target})
    book["updated"]=datetime.now().isoformat()
    book["peak_equity"]=max(book["peak_equity"],book["equity"])
    book.setdefault("equity_history",{})[date.today().isoformat()]=book["equity"]
    write_json(bookfile,book)
    pd.DataFrame([{"date":d,"paper_equity":v} for d,v in sorted(book["equity_history"].items())]).to_csv(folder/"paper_equity.csv",index=False)
    pd.DataFrame(book["events"]).to_csv(folder/"paper_events.csv",index=False)
    result={"index":a.index,"watchlist_pairs":len(watch),"paper_equity_in_virtual_units":book["equity"],
            "paper_return":book["equity"]/100000-1,"paper_drawdown_from_recorded_peak":book["equity"]/book["peak_equity"]-1,
            "paper_equity_csv":str(folder/"paper_equity.csv"),"paper_events_csv":str(folder/"paper_events.csv"),"paper_open_positions":book["positions"],
            "pending_virtual_actions":book["pending"],"signals":signals,"warnings":warnings,"download_errors":errors,
            "recent_ledger_events":book["events"][-20:],"book_file":str(bookfile),
            "note":"Virtual only. Fixed scan model; signals observed at completed close, pending actions execute at next available close. Missed dates mark existing positions, not retroactively generating signals. 20% gross per entry, max 3 concurrent positions, no shared symbols, 10 bps turnover fee, illustrative 3% annual borrow. No FX conversion, actual volume, slippage, financing, margin or broker order execution. Run each index as separate virtual book."}
    write_json(folder/"latest_monitor.json",result)
    return result

def schedule(a):
    if os.name!="nt":raise ValueError("Windows Task Scheduler is available only on Windows")
    if not (BASE/a.index/"watchlist.json").exists():raise ValueError("Run scan with --watch before creating the daily monitoring task.")
    if not re.fullmatch(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]",a.time):raise ValueError("Use HH:MM local time")
    name="TradingAgentsQuantLab_"+a.index
    if subprocess.run(["schtasks","/Query","/TN",name],capture_output=True).returncode==0:
        raise ValueError("Task already exists: "+name+"; edit or delete it in Windows Task Scheduler before changing.")
    action=subprocess.list2cmdline([sys.executable,str(Path(__file__).resolve()),"monitor","--index",a.index])
    subprocess.run(["schtasks","/Create","/TN",name,"/TR",action,"/SC","DAILY","/ST",a.time,"/IT"],check=True)
    return {"scheduled_task":name,"time_local":a.time,"note":"Runs only while user is signed in and PC is available. Reads existing watchlist; no live orders. Last report saved under quant_lab."}

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    sc=sub.add_parser("scan")
    sc.add_argument("--index",choices=INDEX,default="FTSE100")
    sc.add_argument("--sector")
    sc.add_argument("--universe-file",type=Path)
    sc.add_argument("--limit",type=int,default=50,help="0 for all eligible index members")
    sc.add_argument("--period",choices=["5y","10y"],default="5y")
    sc.add_argument("--max-tests",type=int,default=200)
    sc.add_argument("--min-corr",type=float,default=.3)
    sc.add_argument("--max-watch",type=int,default=10)
    sc.add_argument("--watch",action="store_true",help="Save FDR passing pairs as the daily watchlist")
    sc.add_argument("--refresh",action="store_true")
    wa=sub.add_parser("walk-forward");wa.add_argument("--pair",nargs=2,required=True);wa.add_argument("--period",choices=["5y","10y"],default="10y")
    mo=sub.add_parser("monitor");mo.add_argument("--index",choices=INDEX,default="FTSE100")
    sh=sub.add_parser("schedule");sh.add_argument("--index",choices=INDEX,default="FTSE100");sh.add_argument("--time",default="07:15")
    return p
def main():
    a=parser().parse_args()
    lock=None
    try:
        if a.action=="scan" and not (0<=a.limit<=550 and 1<=a.max_tests<=2000 and 0<=a.min_corr<=1 and 1<=a.max_watch<=50):
            raise ValueError("Invalid scan limits")
        # Single lock protects cache, paper state and watchlist from concurrent monitor/scan.
        BASE.mkdir(parents=True,exist_ok=True)
        path=BASE/"research.lock"
        try:
            fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError:raise ValueError("Another quant lab job is active. If a previous process crashed, remove research.lock only after confirming it stopped.")
        lock=path
        os.write(fd,str(os.getpid()).encode());os.close(fd)
        result={"scan":scan,"walk-forward":walk,"monitor":monitor,"schedule":schedule}[a.action](a)
        emit(result)
        return 0
    except Exception as e:
        err={"error":str(e),"action":a.action,"time":datetime.now().isoformat()}
        if a.action=="monitor" and lock:
            try:write_json(BASE/a.index/"latest_monitor_error.json",err)
            except Exception:pass
        emit(err)
        return 1
    finally:
        if lock:lock.unlink(missing_ok=True)
if __name__=="__main__":raise SystemExit(main())
