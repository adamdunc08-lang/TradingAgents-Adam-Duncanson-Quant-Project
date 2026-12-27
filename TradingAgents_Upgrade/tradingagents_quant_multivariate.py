"""Research-only multivariate discovery; no orders, watchlist writes or data substitution."""
import argparse
import itertools
import json
import math
import sys
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
INDEXES = ("FTSE100", "FTSE250", "SP500", "NASDAQ100")


def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k,v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)): return [plain(v) for v in x]
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating, float)): return float(x) if math.isfinite(x) else None
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, pd.Timestamp): return x.isoformat()
    return x


def write(path, obj):
    path.write_text(json.dumps(plain(obj), indent=2, allow_nan=False), encoding="utf-8")


def frame(data, group, start, end):
    # Only slice the requested research interval before joining.
    p = pd.concat([data[t].loc[(data[t].index >= start) & (data[t].index < end)].rename(t)
                   for t in group], axis=1, join="inner").dropna().sort_index()
    if p.index.has_duplicates or not np.isfinite(p.to_numpy()).all() or (p<=0).any().any():
        raise ValueError("Invalid aligned adjusted closes")
    return p


def choose(data, meta, bounds, sizes, budget, scope, neighbors):
    """Rank baskets only on discovery-period returns; fixed one orientation per basket."""
    pool = {}
    for t in sorted(data):
        s = data[t].loc[(data[t].index>=bounds[0]) & (data[t].index<bounds[1])]
        if len(s)>=150 and (s>0).all() and np.isfinite(s).all():
            pool[t] = np.log(s).diff()
    by_currency = {}
    for t in pool: by_currency.setdefault(meta[t]["currency"], []).append(t)
    all_groups = {}
    for names in by_currency.values():
        corr = pd.concat([pool[t].rename(t) for t in names], axis=1).corr(min_periods=125)
        for anchor in names:
            eligible = [t for t in names if t!=anchor and
                        (scope!="same" or meta[t]["sector"]==meta[anchor]["sector"])
                        and np.isfinite(corr.at[anchor,t])]
            near = sorted(eligible, key=lambda t:(-float(corr.at[anchor,t]),t))[:neighbors]
            for size in sizes:
                for members in itertools.combinations(near,size-1):
                    g = tuple(sorted((anchor,*members)))
                    if g in all_groups: continue
                    sectors = {meta[t]["sector"] for t in g}
                    if scope=="cross" and len(sectors)==1: continue
                    values = [float(corr.at[a,b]) for a,b in itertools.combinations(g,2)]
                    if not np.isfinite(values).all(): continue
                    all_groups[g] = float(np.mean(values))
    # Round robin basket sizes, fixed budget; avoid inspecting training/final data.
    ranked = {k:sorted(((g,s) for g,s in all_groups.items() if len(g)==k),
                       key=lambda x:(-x[1],x[0])) for k in sizes}
    chosen = []
    while len(chosen)<budget and any(ranked.values()):
        for k in sorted(ranked):
            if ranked[k]: chosen.append(ranked[k].pop(0))
            if len(chosen)>=budget: break
    return chosen, {"discovery_eligible_symbols":len(pool),"generated_unique_baskets":len(all_groups),
                    "selected_by_size":dict(Counter(len(g) for g,_ in chosen)),
                    "method":"Nearest neighbors on discovery-period return correlation; arithmetic mean correlation ranks groups; no hard correlation cutoff; lexicographic dependent series; round-robin sizes."}


def adf(x):
    from statsmodels.tsa.stattools import adfuller
    p=float(adfuller(np.asarray(x,float),regression="c",autolag="AIC")[1])
    if not math.isfinite(p): raise ValueError("Nonfinite ADF")
    return p


def fit(p, check_vecm=False):
    from statsmodels.tsa.stattools import coint
    from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM
    if len(p)<252: raise ValueError("Fewer than 252 common training sessions")
    x=np.log(p.to_numpy(float)); k=x.shape[1]
    X=np.column_stack([np.ones(len(x)),x[:,1:]])
    if np.linalg.matrix_rank(X)<k: raise ValueError("Rank deficient hedge regression")
    coef=np.linalg.lstsq(X,x[:,0],rcond=None)[0]
    vector=np.r_[1.,-coef[1:]]
    r=x@vector-coef[0]; sd=float(r.std(ddof=1))
    if not np.isfinite(sd) or sd<1e-8: raise ValueError("Degenerate spread")
    stat,pv,_=coint(x[:,0],x[:,1:],trend="c",autolag="aic")
    if not np.isfinite([stat,pv]).all(): raise ValueError("Nonfinite EG result")
    levels=[adf(v) for v in x.T]; diffs=[adf(np.diff(v)) for v in x.T]
    phi=float(np.linalg.lstsq(np.column_stack([np.ones(len(r)-1),r[:-1]]),r[1:],rcond=None)[0][1])
    half=-math.log(2)/math.log(phi) if 0<phi<1 else None
    w=vector/np.abs(vector).sum()
    # Fixed deterministic specification and lag count (not optimized after seeing results).
    j=coint_johansen(x, det_order=0, k_ar_diff=1)
    trace=np.asarray(j.lr1); critical=np.asarray(j.cvt)[:,1]
    max_eig=np.asarray(j.lr2); max_crit=np.asarray(j.cvm)[:,1]
    if not np.isfinite(np.r_[trace,critical,max_eig,max_crit]).all(): raise ValueError("Nonfinite Johansen result")
    rank=0
    while rank<k and trace[rank]>critical[rank]: rank+=1
    maxrank=0
    while maxrank<k and max_eig[maxrank]>max_crit[maxrank]: maxrank+=1
    jv=np.asarray(j.evec[:,0],float)
    similarity=abs(float(vector@jv/(np.linalg.norm(vector)*np.linalg.norm(jv))))
    if not math.isfinite(similarity): raise ValueError("Nonfinite Johansen vector")
    issues=[]
    if not all(v>=.05 for v in levels) or not all(v<.05 for v in diffs): issues.append("I(1) check failed")
    if rank != 1: issues.append("Johansen trace rank not exactly one")
    if maxrank != 1: issues.append("Johansen maximum eigenvalue rank not exactly one")
    if similarity<.80: issues.append("Johansen/EG hedge direction alignment below 0.80")
    if half is None or not 2<=half<=63: issues.append("Half-life outside 2–63 sessions")
    if not (min(w)<0<max(w)): issues.append("No opposing long/short legs")
    if min(abs(w))<.05: issues.append("At least one leg below 5% gross weight")
    m={"symbols":list(p.columns),"intercept":float(coef[0]),"vector":vector.tolist(),
       "gross_weights":w.tolist(),"spread_mean":float(r.mean()),"spread_sd":sd,
       "raw_p":float(pv),"eg_statistic":float(stat),"level_adf_p":levels,"difference_adf_p":diffs,
       "half_life_sessions":half,"johansen":{"trace_rank_5pct":rank,"max_eigen_rank_5pct":maxrank,
       "trace_statistics":trace.tolist(),"trace_critical_5pct":critical.tolist(),
       "max_eigen_statistics":max_eig.tolist(),"max_eigen_critical_5pct":max_crit.tolist(),
       "vector_alignment":similarity,"det_order":0,"lagged_differences":1},
       "issues":issues,"training_sessions":len(p)}
    if check_vecm and rank==1:
        try:
            v=VECM(x,k_ar_diff=1,coint_rank=1,deterministic="ci").fit()
            m["vecm"]={"alpha":v.alpha[:,0].tolist(),"beta":v.beta[:,0].tolist(),
                       "alpha_pvalues":v.pvalues_alpha[:,0].tolist(),
                       "note":"Training diagnostic only; not a separate discovery test."}
        except Exception as e: m["vecm"]={"status":"unavailable","reason":str(e)}
    return m


def spread(p,m):
    return np.log(p.to_numpy(float))@np.asarray(m["vector"])-m["intercept"]


def validate(p,m):
    if len(p)<252: return {"valid":False,"issues":["Fewer than 252 stability sessions"]}
    r=spread(p,m); pv=adf(r); issues=[]
    if pv>=.05: issues.append("Frozen spread ADF failed")
    shift=abs(float(r.mean())-m["spread_mean"])/m["spread_sd"]
    if shift>1.5: issues.append("Mean shift above 1.5 training SD")
    support=[]
    for i in range(0,len(p)-125,42):
        try: support.append(adf(r[i:i+126])<.05)
        except Exception: support.append(False)
    f=sum(support)/len(support) if support else 0
    if len(support)<3 or f<.5: issues.append("Rolling fixed-spread ADF support below 50% or insufficient windows")
    recent=fit(p.iloc[-252:])
    drift=float(np.linalg.norm(np.asarray(recent["gross_weights"])-m["gross_weights"])/np.linalg.norm(m["gross_weights"]))
    if drift>.30: issues.append("Gross hedge vector drift above 30%")
    if recent["raw_p"]>=.05 or recent["issues"]: issues.append("Recent EG/Johansen/hedge checks failed")
    return {"valid":not issues,"issues":issues,"fixed_spread_adf_p":pv,"mean_shift_training_sd":shift,
            "rolling_adf_support":f,"rolling_windows":len(support),"relative_weight_drift":drift,
            "recent_model":recent,"sessions":len(p)}


def simulate(p,m,fee_bps,borrow_pct,active=True):
    """Signal at close t, execution at t+1 close, then exposure earns later moves.
    Fixed quantities until exit, 1x gross at entry, both long and short legs, last-close liquidation."""
    w=np.asarray(m["gross_weights"]); zs=(spread(p,m)-m["spread_mean"])/m["spread_sd"]
    nav=1.; exposure=np.zeros(len(w)); direction=pending=0; previous=None; prev_date=None
    rows=[]; trades=[]; entries=0; fee_total=borrow_total=0.; opened=None; opened_i=None
    for i,(day,row) in enumerate(p.iterrows()):
        px=row.to_numpy(float); start=nav; fee=borrow=0.
        if previous is not None and direction:
            borrow=float(-exposure[exposure<0].sum())*borrow_pct/100*max(1,(day-prev_date).days)/365
            nav+=float(exposure@(px/previous-1))-borrow
            exposure*=px/previous
        final=i==len(p)-1
        target=0 if final or not active or nav<=0 else pending
        if direction and (direction!=target):
            fee=float(abs(exposure).sum())*fee_bps/10000
            nav-=fee
            trades.append({"entry_date":str(opened[0].date()),"exit_date":str(day.date()),
                           "direction":direction,"return_on_entry_nav":nav/opened[1]-1})
            exposure[:]=0;direction=0;opened=None;opened_i=None
        if not direction and target and nav>0 and not final:
            opened=(day,nav);opened_i=i;direction=target;entries+=1
            exposure=target*w*nav
            cost=float(abs(exposure).sum())*fee_bps/10000;nav-=cost;fee+=cost
        z=float(zs[i])
        if not active or nav<=0 or final:pending=0
        elif direction==0:pending=1 if z<=-2 else (-1 if z>=2 else 0)
        elif direction==1:pending=0 if z>=-.5 or z<=-4 or i-opened_i>=63 else 1
        else:pending=0 if z<=.5 or z>=4 or i-opened_i>=63 else -1
        fee_total+=fee;borrow_total+=borrow
        rows.append({"date":day,"zscore":z,"direction":direction,"net_return":nav/start-1,
                     "equity":nav,"fee":fee,"borrow":borrow,"gross_exposure":float(abs(exposure).sum()),
                     **{"notional_"+t:float(v) for t,v in zip(p.columns,exposure)}})
        previous=px;prev_date=day
        if nav<=0:break
    return pd.DataFrame(rows).set_index("date"),trades,{"entries":entries,"fees_initial_nav":fee_total,
        "borrow_initial_nav":borrow_total,"insolvent":nav<=0}


def performance(d,trades):
    if d.empty:return None
    r=d.net_return.to_numpy();eq=np.cumprod(1+r);n=len(r)
    sd=float(r.std(ddof=1)) if n>1 else 0.
    down=float(np.sqrt(np.mean(np.minimum(r,0)**2)))
    gains=[t["return_on_entry_nav"] for t in trades if t["return_on_entry_nav"]>0]
    losses=[t["return_on_entry_nav"] for t in trades if t["return_on_entry_nav"]<0]
    return {"sessions":n,"cumulative_return":float(eq[-1]-1),
        "annualised_return":float(eq[-1]**(252/n)-1) if eq[-1]>0 else None,
        "annualised_volatility":sd*math.sqrt(252),"sharpe_zero_rf":float(r.mean()/sd*math.sqrt(252)) if sd>1e-12 else None,
        "sortino_zero_target":float(r.mean()/down*math.sqrt(252)) if down>1e-12 else None,
        "maximum_drawdown":float(min(eq/np.maximum.accumulate(np.r_[1.,eq])[1:]-1)),
        "closed_trades":len(trades),"win_rate":len(gains)/len(trades) if trades else None,
        "profit_factor_trade_returns":sum(gains)/abs(sum(losses)) if losses else None,
        "note":"Ratios undefined without requisite volatility/losses; profit factor uses trade returns, not currency P&L."}


def final_tests(history,bounds,m,fee,borrow,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    final=history.loc[history.index>=bounds[3]]
    if len(final)<63: return {"status":"unavailable","reason":"Fewer than 63 final sessions"}
    frozen,trades,sim=simulate(final,m,fee,borrow)
    frozen.to_csv(out/"frozen_daily.csv");write(out/"frozen_trades.json",trades)
    frozen_result={**sim,"status":"insolvent" if sim["insolvent"] else ("simulated" if sim["entries"] else "no_entries"),
                    "performance":performance(frozen,trades)}
    pos=len(history)-len(final);folds=[];parts=[];all_trades=[];nav=1.;entries=0;fees=borrows=0.
    for i in range(pos,len(history),63):
        test=history.iloc[i:i+63]; train=history.iloc[max(0,i-504):i]
        gate=False; reason=[]; model=None
        try:
            model=fit(train);reason=list(model["issues"])
            if model["raw_p"]>=.05:reason.append("Nominal rolling EG failed")
            gate=not reason
        except Exception as e:reason=[str(e)]
        # Rejected folds are explicitly cash; no missing/fabricated returns.
        if gate:d,ts,s=simulate(test,model,fee,borrow)
        else:
            d=pd.DataFrame({"net_return":0.,"equity":1.},index=test.index)
            ts=[];s={"entries":0,"fees_initial_nav":0.,"borrow_initial_nav":0.,"insolvent":False}
        fees+=nav*s["fees_initial_nav"];borrows+=nav*s["borrow_initial_nav"]
        nav*=float(d.equity.iloc[-1]);entries+=s["entries"]
        parts.append(d);all_trades.extend(ts)
        folds.append({"start":str(test.index[0].date()),"end":str(test.index[-1].date()),
                      "training_end":str(train.index[-1].date()),"gate":gate,"issues":reason,**s})
        if s["insolvent"]:break
    daily=pd.concat(parts);daily["combined_equity"]=(1+daily.net_return).cumprod()
    daily.to_csv(out/"walk_forward_daily.csv");write(out/"walk_forward_trades.json",all_trades)
    walk={"status":"insolvent" if nav<=0 else ("no_eligible_folds" if not any(f["gate"] for f in folds) else ("simulated" if entries else "no_entries")),
          "entries":entries,"fees_initial_nav":fees,"borrow_initial_nav":borrows,"folds":folds,"performance":performance(daily,all_trades)}
    fig,axes=plt.subplots(2,1,figsize=(10,7),sharex=True)
    axes[0].plot(frozen.index,frozen.zscore,label="Frozen z-score")
    for v in (-2,2):axes[0].axhline(v,ls="--",color="gray")
    axes[0].legend();axes[1].plot(frozen.index,frozen.equity,label="Frozen");axes[1].plot(daily.index,daily.combined_equity,label="Walk-forward");axes[1].legend()
    fig.tight_layout();fig.savefig(out/"final_validation.png",dpi=140);plt.close(fig)
    return {"status":"completed","frozen":frozen_result,"walk_forward":walk,"directory":str(out),
            "long_spread_weights":dict(zip(m["symbols"],m["gross_weights"])),
            "short_spread_weights":dict(zip(m["symbols"],[-v for v in m["gross_weights"]]))}


def run(a):
    from statsmodels.stats.multitest import multipletests
    from tradingagents_quant_lab import universe,cached_prices,quote_currency
    from tradingagents_quant_discovery import select,calendar_cutoffs
    merged={};sources={};errors={}
    for idx in a.indices:
        try:
            rows,source=universe(idx);sources[idx]={"source":source,"members":len(rows)}
            for r in rows:merged.setdefault(r["ticker"],{**r,"market":"UK" if idx.startswith("FTSE") else "US"})
        except Exception as e:errors[idx]=str(e)
    if not merged:raise ValueError("No constituent universe: "+str(errors))
    chosen=select(list(merged.values()),a.limit);asof=date.today().isoformat()
    prices,download_errors=cached_prices([r["ticker"] for r in chosen],a.period,asof)
    meta={};data={};currency_errors={}
    for row in chosen:
        t=row["ticker"]
        if t not in prices:continue
        cur=quote_currency(t);expected="GBP" if row["market"]=="UK" else "USD"
        if cur!=expected:currency_errors[t]=str(cur);continue
        try:
            s=prices[t].astype(float).sort_index()
            if s.index.has_duplicates or not np.isfinite(s).all() or (s<=0).any():raise ValueError("Invalid series")
            data[t]=s;meta[t]={**row,"currency":cur}
        except Exception as e:currency_errors[t]=str(e)
    bounds=calendar_cutoffs(a.period,asof)
    groups,sampling=choose(data,meta,bounds,a.sizes,a.budget,a.scope,a.neighbors)
    records=[]
    for i,(g,score) in enumerate(groups):
        if i%10==0:print(f"Testing basket {i+1}/{len(groups)}",file=sys.stderr,flush=True)
        r={"symbols":list(g),"size":len(g),"discovery_mean_return_correlation":score}
        try:
            m=fit(frame(data,g,bounds[1],bounds[2]),check_vecm=True)
            r.update(model=m,raw_p=m["raw_p"])
        except Exception as e:r.update(raw_p=1.,error=str(e))
        records.append(r)
    if records:
        qs=multipletests([r["raw_p"] for r in records],alpha=.05,method="fdr_by")[1]
        for r,q in zip(records,qs):
            r["adjusted_p"]=float(q)
            r["fdr_significant"]=bool(q<.05 and "model" in r)
            r["training_qualified"]=bool(r["fdr_significant"] and not r["model"]["issues"])
    ranked=sorted(records,key=lambda r:(r.get("adjusted_p",1),r["raw_p"],r["symbols"]))
    passing=[]
    for r in ranked:
        if not r["training_qualified"]:continue
        try:r["validation"]=validate(frame(data,r["symbols"],bounds[2],bounds[3]),r["model"])
        except Exception as e:r["validation"]={"valid":False,"issues":[str(e)]}
        if r["validation"]["valid"]:passing.append(r)
    shortlist=passing[:a.top]
    out=ROOT/"quant_multivariate_results"/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    # Freeze shortlist and all statistical decisions before reading aligned final-period prices.
    write(out/"selection_before_final.json",{"bounds":bounds,"shortlist":shortlist,"all_tests":ranked})
    for i,r in enumerate(shortlist,1):
        dest=out/f"basket_{i}";dest.mkdir()
        try:r["final_test"]=final_tests(frame(data,r["symbols"],bounds[0],bounds[4]),bounds,r["model"],a.fee_bps,a.borrow_pct,dest)
        except Exception as e:r["final_test"]={"status":"unavailable","reason":str(e)}
    write(out/"all_tests.json",ranked)
    pd.DataFrame([{"basket":"/".join(r["symbols"]),"raw_p":r["raw_p"],"adjusted_p":r.get("adjusted_p"),
                   "training_qualified":r.get("training_qualified"),"validation_pass":r.get("validation",{}).get("valid"),
                   "issues":r.get("error") or "; ".join(r.get("model",{}).get("issues",[])+r.get("validation",{}).get("issues",[]))}
                  for r in ranked]).to_csv(out/"leaderboard.csv",index=False)
    report={"indices":a.indices,"universe_sources":sources,"universe_errors":errors,"selected":len(chosen),
            "usable":len(data),"download_errors":download_errors,"currency_errors":currency_errors,
            "bounds":bounds,"sampling":sampling,"basket_budget":a.budget,"attempted":len(records),
            "completed":sum("model" in r for r in records),"fdr_passing":sum(r["fdr_significant"] for r in records),
            "training_passing":sum(r["training_qualified"] for r in records),"stability_passing":len(passing),
            "final_selected":len(shortlist),"shortlist":shortlist,"top_diagnostics":ranked[:5],
            "fee_bps":a.fee_bps,"borrow_pct_annual":a.borrow_pct,"report_file":str(out/"report.json"),
            "limitations":["Current constituents, survivorship bias; Yahoo adjusted closes only, no independent multi-year verification.",
            "Discovery selection uses return correlations only in first 20%; one pre-fixed alphabetical EG orientation per basket. All attempted EG tests (failures p=1) in one BY family. Johansen critical-value diagnostics and VECM are secondary, not separately FDR-controlled.",
            "Rank-one conservative gate; other ranks and near-zero legs rejected. 20/35/25/20 percent calendar split. Final segment may overlap prior research and is not pristine.",
            "Walk-forward is a secondary fixed-rule experiment, 504 trailing sessions, 63-session blocks, nominal EG/Johansen gates, no tuning or selecting by performance. Rejected folds held in cash.",
            "Adjusted-close total-return proxy, fixed quantities at 1x gross on entry, next-close fills, fee and borrow assumptions, no actual borrow availability, liquidity or financing simulation. Entry z=2, exit z=0.5, stop z=4, max hold 63 sessions. No trades placed."]}
    write(out/"report.json",report);return report


def selftest(full=False):
    rng=np.random.default_rng(73);n=850;index=pd.bdate_range("2018-01-01",periods=n)
    base=np.cumsum(rng.normal(0,.02,(n,3)),axis=0)
    noise=np.zeros(n)
    for i in range(1,n):noise[i]=.82*noise[i-1]+rng.normal(0,.01)
    logp=np.column_stack([5+base@np.array([.4,.3,.3])+noise,5+base])
    p=pd.DataFrame(np.exp(logp),index=index,columns=list("ABCD"))
    m={"symbols":list(p.columns),"vector":[1,-.4,-.3,-.3],"gross_weights":[.5,-.2,-.15,-.15],
       "intercept":0.,"spread_mean":0.,"spread_sd":.015}
    d,t,s=simulate(p,m,10,3); assert len(d)==n and d.iloc[-1].gross_exposure==0 and s["entries"]>0
    assert np.allclose((1+d.net_return).cumprod(),d.equity)
    assert sum(abs(x) for x in m["gross_weights"])==1.
    cash,ts,cs=simulate(p,m,10,3,False);assert cash.equity.eq(1.).all() and not ts
    assert performance(cash,ts)["sharpe_zero_rf"] is None
    bounds=[index[0],index[200],index[500],index[650],index[-1]+pd.Timedelta(days=1)]
    data={c:p[c] for c in p};meta={c:{"currency":"USD","sector":"X"} for c in p}
    g,_=choose(data,meta,bounds,[3,4],5,"all",3)
    changed={c:s.where(s.index<bounds[1],s*10) for c,s in data.items()}
    assert g==choose(changed,meta,bounds,[3,4],5,"all",3)[0] and len(g)==5
    if full:
        model=fit(p,True)
        assert model["raw_p"]<.05 and model["johansen"]["trace_rank_5pct"]>=1
        assert np.isfinite(model["gross_weights"]).all()
    return {"status":"passed","synthetic_trade_count":s["entries"],"statistical_fit_tested":full}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--indices",nargs="+",choices=INDEXES,default=["FTSE100"])
    ap.add_argument("--limit",type=int,default=100);ap.add_argument("--period",choices=["5y","10y"],default="10y")
    ap.add_argument("--sizes",nargs="+",type=int,choices=[3,4],default=[3,4]);ap.add_argument("--budget",type=int,default=50)
    ap.add_argument("--neighbors",type=int,default=6);ap.add_argument("--scope",choices=["same","cross","all"],default="all")
    ap.add_argument("--top",type=int,default=5);ap.add_argument("--fee-bps",type=float,default=10);ap.add_argument("--borrow-pct",type=float,default=3)
    ap.add_argument("--self-test",action="store_true");ap.add_argument("--full-self-test",action="store_true")
    a=ap.parse_args();a.sizes=sorted(set(a.sizes))
    try:
        if not 4<=a.limit<=250 or not 1<=a.budget<=200 or not 3<=a.neighbors<=10 or not 1<=a.top<=10 or not 0<=a.fee_bps<=100 or not 0<=a.borrow_pct<=100:raise ValueError("Parameter outside supported bounds")
        result=selftest(a.full_self_test) if a.self_test or a.full_self_test else run(a)
        print(json.dumps(plain(result),allow_nan=False))
    except Exception as e:
        print(json.dumps({"error":str(e)}));sys.exit(1)


if __name__=="__main__":main()
