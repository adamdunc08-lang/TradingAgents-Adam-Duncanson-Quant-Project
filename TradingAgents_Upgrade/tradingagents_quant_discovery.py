"""Broad, bounded statistical discovery. Selection and frozen final evaluation are separate.
No watchlists, orders, or automatically substituted data."""
import argparse
import hashlib
import itertools
import json
import math
import sys
from datetime import date,datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import coint,adfuller
from statsmodels.stats.multitest import multipletests
from tradingagents_quant import sanitize,json_default
from tradingagents_quant_lab import universe,cached_prices,quote_currency
from tradingagents_quant_backtest import simulate,metrics,evaluate

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"quant_discovery_results"
INDEXES=("FTSE100","FTSE250","SP500","NASDAQ100")

def select(rows,limit):
    # Round-robin, retains singleton sectors (unlike Quant Lab).
    groups={}
    for r in sorted(rows,key=lambda r:r["ticker"]):groups.setdefault((r["market"],r["sector"]),[]).append(r)
    result=[]
    while groups and len(result)<limit:
        for k in sorted(list(groups)):
            result.append(groups[k].pop(0))
            if not groups[k]:del groups[k]
            if len(result)>=limit:break
    return result

def calendar_cutoffs(period,asof):
    end=pd.Timestamp(asof);start=end-pd.DateOffset(years=int(period[:-1]))
    width=end-start
    return start,start+width*.20,start+width*.55,start+width*.80,end

def date_parts(p,cutoffs):
    return [p.loc[(p.index>=a)&(p.index<b)] for a,b in zip(cutoffs[:-1],cutoffs[1:])]

def make_frame(data,symbols):
    result=pd.concat([data[t].rename(t) for t in symbols],axis=1,join="inner").dropna().sort_index()
    if result.index.has_duplicates or not np.isfinite(result.to_numpy()).all() or (result<=0).any().any():raise ValueError("Invalid aligned prices")
    return result

def stable_key(symbols,seed):
    return hashlib.sha256((str(seed)+"|"+"|".join(symbols)).encode()).hexdigest()

def eligible_pair(a,b,metadata,scope):
    if metadata[a]["currency"]!=metadata[b]["currency"]:return False
    same=metadata[a]["sector"]==metadata[b]["sector"]
    return scope=="all" or (scope=="same" and same) or (scope=="cross" and not same)

def choose_pairs(data,metadata,scope,budget,min_corr,seed,cutoffs):
    keys=sorted(data);eligible=[];excluded={"currency":0,"sector":0,"discovery_coverage":0,"correlation":0}
    same=cross=0
    for a,b in itertools.combinations(keys,2):
        if metadata[a]["currency"]!=metadata[b]["currency"]:excluded["currency"]+=1;continue
        if not eligible_pair(a,b,metadata,scope):excluded["sector"]+=1;continue
        if metadata[a]["sector"]==metadata[b]["sector"]:same+=1
        else:cross+=1
        # If correlation filter disabled, select by fixed hash without touching later prices.
        corr=None
        if min_corr is not None:
            try:
                discovery=date_parts(make_frame(data,(a,b)),cutoffs)[0]
                ret=np.log(discovery).diff().dropna()
                if len(ret)<100:excluded["discovery_coverage"]+=1;continue
                corr=float(ret.iloc[:,0].corr(ret.iloc[:,1]))
                if not math.isfinite(corr) or corr<min_corr:excluded["correlation"]+=1;continue
            except Exception:excluded["discovery_coverage"]+=1;continue
        eligible.append(((a,b),corr))
    # With prefilter, rank using discovery data only; otherwise deterministic sample across all candidates.
    eligible.sort(key=lambda row:(-row[1] if row[1] is not None else 0,stable_key(row[0],seed)))
    return eligible[:budget],{"same_sector_pairs":same,"cross_sector_pairs":cross,
                              "pairs_passing_scope_and_prefilter":len(eligible),"budget_excluded":max(0,len(eligible)-budget),"excluded":excluded}

def choose_baskets(data,metadata,scope,budget,seed):
    # Deterministic bounded sample from currency groups, fixed before examining training.
    # Avoid materialising C(500,3) possibilities: seeded random unique group draws, cap attempts.
    rng=np.random.default_rng(seed);by={}
    for t in sorted(data):by.setdefault(metadata[t]["currency"],[]).append(t)
    groups=[g for g in by.values() if len(g)>=3]
    chosen=set()
    if not groups or not budget:return []
    for j in range(max(1000,budget*100)):
        g=groups[j%len(groups)]
        triple=tuple(sorted(rng.choice(g,3,replace=False).tolist()))
        sectors={metadata[t]["sector"] for t in triple}
        if scope=="same" and len(sectors)!=1:continue
        if scope=="cross" and len(sectors)==1:continue
        chosen.add(triple)
        if len(chosen)>=budget:break
    return sorted(chosen,key=lambda x:stable_key(x,seed))

def p_adf(a):
    p=float(adfuller(np.asarray(a,float),regression="c",autolag="AIC")[1])
    if not math.isfinite(p):raise ValueError("Nonfinite ADF result")
    return p

def fit_group(train):
    logs=np.log(train.to_numpy(float))
    y=logs[:,0];x=logs[:,1:]
    X=np.column_stack([np.ones(len(y)),x])
    if np.linalg.matrix_rank(X)<X.shape[1]:raise ValueError("Rank deficient regression")
    coeff=np.linalg.lstsq(X,y,rcond=None)[0];res=y-X@coeff
    sd=float(np.std(res,ddof=1))
    if not math.isfinite(sd) or sd<=1e-8:raise ValueError("Degenerate residual")
    stat,p,_=coint(y,x,trend="c",autolag="aic")
    if not math.isfinite(p) or not math.isfinite(stat):raise ValueError("Nonfinite EG test")
    levels=[p_adf(v) for v in logs.T];diffs=[p_adf(np.diff(v)) for v in logs.T]
    lag=res[:-1];delta=np.diff(res)
    slope=float(np.linalg.lstsq(np.column_stack([np.ones(len(lag)),lag]),delta,rcond=None)[0][1])
    phi=1+slope
    half=float(-math.log(2)/math.log(phi)) if 0<phi<1 else None
    return {"intercept":float(coeff[0]),"betas":coeff[1:].tolist(),"spread_mean":float(res.mean()),"spread_sd":sd,
            "statistic":float(stat),"raw_p":float(p),"level_adf":levels,"difference_adf":diffs,
            "i1":all(v>=.05 for v in levels) and all(v<.05 for v in diffs),
            "positive_pair_hedge":bool(coeff[1]>0) if len(coeff)==2 else None,
            "half_life_sessions":half}

def residual(prices,m):
    arr=np.log(prices.to_numpy(float))
    return arr[:,0]-m["intercept"]-arr[:,1:]@np.array(m["betas"])

def validate(val,m):
    issues=[]
    if len(val)<252:return {"valid":False,"issues":["Less than 252 validation sessions"]}
    r=residual(val,m);p=p_adf(r)
    recent=np.log(val.iloc[-252:].to_numpy(float))
    _,recent_p,_=coint(recent[:,0],recent[:,1:],trend="c",autolag="aic")
    coefficient=np.linalg.lstsq(np.column_stack([np.ones(len(recent)),recent[:,1:]]),recent[:,0],rcond=None)[0][1:]
    old=np.asarray(m["betas"])
    drift=float(np.linalg.norm(coefficient-old)/max(np.linalg.norm(old),1e-8))
    shift=abs(float(r[-63:].mean()-r[-126:-63].mean()))/m["spread_sd"]
    support=[]
    for i in range(0,len(val)-125,21):
        try:
            x=np.log(val.iloc[i:i+126].to_numpy(float))
            _,pv,_=coint(x[:,0],x[:,1:],trend="c",autolag="aic")
            support.append(bool(math.isfinite(pv) and pv<.05))
        except Exception:support.append(False)
    rolling_fraction=sum(support)/len(support) if support else 0.
    if p>=.05:issues.append("Held-out fixed spread not stationary")
    if not math.isfinite(recent_p) or recent_p>=.05:issues.append("Recent validation EG failed")
    if drift>.30:issues.append("Hedge vector drift exceeds 30%")
    if shift>1.5:issues.append("Mean shift exceeds 1.5 training SD")
    if len(support)<3 or rolling_fraction<.5:issues.append("Rolling EG support below 50% or insufficient windows")
    if len(old)==1 and coefficient[0]<=0:issues.append("Validation hedge nonpositive")
    return {"valid":not issues,"issues":issues,"heldout_residual_adf_p":p,"recent_eg_p":float(recent_p),
            "hedge_vector_relative_drift":drift,"residual_mean_shift_sd":shift,
            "rolling_test_count":len(support),"rolling_fraction":rolling_fraction,"validation_sessions":len(val)}

def orientations(group,reverse):
    return [tuple([t]+[x for x in group if x!=t]) for t in (group if reverse else group[:1])]

def formal_tests(pairs,baskets,data,cutoffs,reverse):
    rows=[]
    total=sum(len(orientations(g,reverse)) for g,_ in pairs+[(x,None) for x in baskets])
    print("Formal orientation tests planned: "+str(total),file=sys.stderr,flush=True)
    for group,corr in pairs+[(x,None) for x in baskets]:
        for orient in orientations(group,reverse):
            if len(rows)%25==0:print("Testing "+str(len(rows)+1)+" / "+str(total),file=sys.stderr,flush=True)
            rec={"group":list(group),"orientation":list(orient),"size":len(group),"discovery_correlation":corr}
            try:
                parts=date_parts(make_frame(data,orient),cutoffs)
                if len(parts[0])<100 or len(parts[1])<252 or len(parts[2])<252 or len(parts[3])<63:
                    raise ValueError("Insufficient observations in one or more disjoint windows")
                m=fit_group(parts[1]);rec["model"]=m;rec["raw_p"]=m["raw_p"]
                rec["sessions"]={k:len(p) for k,p in zip(("discovery","training","validation","final"),parts)}
            except Exception as e:rec["error"]=str(e);rec["raw_p"]=1.
            rows.append(rec)
    if rows:
        qs=multipletests([r["raw_p"] for r in rows],alpha=.05,method="fdr_by")[1]
        for row,q in zip(rows,qs):
            m=row.get("model",{})
            row["adjusted_p"]=float(q)
            row["fdr_significant"]=bool(q<.05 and "model" in row)
            row["training_qualified"]=bool(row["fdr_significant"] and m.get("i1") and
                (row["size"]==3 or m.get("positive_pair_hedge")) and m.get("half_life_sessions") is not None)
    return rows

def shortlist(rows,data,cutoffs,top):
    passing=[]
    for r in sorted(rows,key=lambda r:(r.get("adjusted_p",1),r["raw_p"],r["orientation"])):
        if not r.get("training_qualified"):continue
        try:r["validation"]=validate(date_parts(make_frame(data,r["orientation"]),cutoffs)[2],r["model"])
        except Exception as e:r["validation"]={"valid":False,"issues":[str(e)]}
        if r["validation"]["valid"]:passing.append(r)
    # One orientation per unordered group, selected on training/validation only, NOT final returns.
    unique={}
    for r in passing:unique.setdefault(tuple(r["group"]),r)
    unique=list(unique.values())
    return unique[:top],len(passing),len(unique)

def final_test(r,data,cutoffs,out):
    if r["size"]!=2:return {"status":"basket statistical diagnostics only; no basket trading simulation"}
    history=make_frame(data,r["orientation"])
    p=date_parts(history,cutoffs)[3]
    m=r["model"];params={"intercept":m["intercept"],"hedge_coefficient":m["betas"][0],
                          "spread_mean":m["spread_mean"],"spread_sd":m["spread_sd"]}
    daily,trades,sim=simulate(p,params,10,3,entry=2,exit=.5)
    name="_".join(r["orientation"]).replace(".","_")
    daily.to_csv(out/(name+"_final_daily.csv"));pd.DataFrame(trades).to_csv(out/(name+"_final_trades.csv"),index=False)
    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
    ax.plot(daily.index,daily.equity,color="#344a3e");ax.axhline(1,color="gray",linestyle="--")
    ax.set_title(name+" frozen final-period simulation");png=out/(name+"_final_equity.png")
    fig.savefig(png,dpi=150);plt.close(fig)
    result={"status":"frozen_final_test",**sim,"performance":metrics(daily,trades),"chart":str(png),
            "first":str(p.index[0].date()),"last":str(p.index[-1].date()),"note":"No refit or selection on final segment; no trade is not evidence of profitability. 10 bps, 3% annual borrow, next-close; disputed source data may affect results."}
    # Secondary specification: first 504 rows end just before the final segment.
    # Refit only on observations preceding each disjoint 63-day final-period fold.
    warm=history.loc[history.index<cutoffs[3]].tail(504)
    if len(warm)==504 and len(p)>=63:
        try:
            w,d,tr=evaluate(pd.concat([warm,p]),"strict","walk-forward",504,63,10,3)
            if len(d):
                d.to_csv(out/(name+"_walkforward_daily.csv"))
                pd.DataFrame(tr).to_csv(out/(name+"_walkforward_trades.csv"),index=False)
            # Full fold-level details kept locally; summary in tool payload.
            (out/(name+"_walkforward.json")).write_text(json.dumps(sanitize(w),default=json_default,indent=2,allow_nan=False),encoding="utf-8")
            result["secondary_walk_forward"]={k:v for k,v in w.items() if k!="folds"}
            result["secondary_walk_forward"]["details_file"]=str(out/(name+"_walkforward.json"))
        except Exception as e:result["secondary_walk_forward"]={"status":"unavailable","reason":str(e)}
    else:result["secondary_walk_forward"]={"status":"insufficient prior/final observations"}
    return result

def run(a):
    merged={};sources={};universe_errors={}
    for index in a.indices:
        try:
            rows,source=universe(index)
            sources[index]={"source":source,"members":len(rows)}
            for r in rows:
                t=r["ticker"]
                if t in merged:merged[t]["indices"].append(index);continue
                merged[t]={**r,"market":"UK" if index.startswith("FTSE") else "US","indices":[index]}
        except Exception as e:universe_errors[index]=str(e)
    if not merged:raise ValueError("No constituent universe loaded: "+str(universe_errors))
    chosen=select(list(merged.values()),a.limit)
    cutoff=date.today().isoformat()
    prices,errors=cached_prices([r["ticker"] for r in chosen],a.period,cutoff)
    meta={};data={};currency_errors={}
    print("Confirming quote currencies for downloaded securities...",file=sys.stderr,flush=True)
    for r in chosen:
        t=r["ticker"]
        if t not in prices:continue
        cur=quote_currency(t)
        expected="GBP" if r["market"]=="UK" else "USD"
        if cur!=expected:
            currency_errors[t]="Unknown/different currency: "+str(cur);continue
        try:
            s=prices[t].astype(float).sort_index()
            if s.index.has_duplicates or not np.isfinite(s).all() or (s<=0).any():raise ValueError("Invalid close series")
            data[t]=s;meta[t]={**r,"currency":cur}
        except Exception as e:currency_errors[t]=str(e)
    cutoffs=calendar_cutoffs(a.period,cutoff)
    pairs,sampling=choose_pairs(data,meta,a.scope,a.pair_budget,a.min_corr,a.seed,cutoffs)
    baskets=choose_baskets(data,meta,a.scope,a.basket_budget,a.seed)
    rows=formal_tests(pairs,baskets,data,cutoffs,a.reverse)
    candidates,passed_orient,passed_groups=shortlist(rows,data,cutoffs,a.top)
    out=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    pd.DataFrame(chosen).to_csv(out/"universe.csv",index=False)
    # JSONL keeps all nested statistics intact.
    (out/"all_tests.json").write_text(json.dumps(sanitize(rows),default=json_default,indent=2,allow_nan=False),encoding="utf-8")
    ranked=sorted(rows,key=lambda r:(r.get("adjusted_p",1),r["raw_p"]))
    pd.DataFrame([{"group":"/".join(r["group"]),"orientation":"/".join(r["orientation"]),"raw_p":r["raw_p"],
                   "adjusted_p":r.get("adjusted_p"),"training_qualified":r.get("training_qualified"),
                   "validation_pass":r.get("validation",{}).get("valid"),"half_life":r.get("model",{}).get("half_life_sessions"),
                   "failure":r.get("error") or "; ".join(r.get("validation",{}).get("issues",[]))} for r in ranked]).to_csv(out/"leaderboard.csv",index=False)
    for r in candidates:
        try:r["final_test"]=final_test(r,data,cutoffs,out)
        except Exception as e:r["final_test"]={"status":"unavailable","reason":str(e)}
    # Optional recent cross-source audit on at most two shortlisted pairs; no automatic source substitution.
    audits=[]
    if a.verify_top:
        import tradingagents_data_reconcile as rec
        import tradingagents_data_repair as repair
        for r in [x for x in candidates if x["size"]==2][:a.verify_top]:
            try:
                result=rec.run(r["orientation"])
                fixed=repair.run(r["orientation"],Path(result["report_file"]),models=False)
                audits.append({"pair":r["orientation"],"reconcile_report":result["report_file"],"repair_report":fixed["report_file"],
                    "status":"recent audit only; no multi-year verification or replacement",
                    "repair_statuses":{t:x.get("status") for t,x in fixed["results"].items()}})
            except Exception as e:audits.append({"pair":r["orientation"],"status":"unavailable","reason":str(e)})
    report={"indices":a.indices,"universe_sources":sources,"universe_errors":universe_errors,"unique_constituents":len(merged),
        "selected":len(chosen),"downloaded":len(prices),"currency_confirmed_usable":len(data),
        "all_unordered_pairs_in_usable_sample":len(data)*(len(data)-1)//2,"scope":a.scope,"selection_seed":a.seed,
        "min_discovery_correlation":a.min_corr,"pair_budget":a.pair_budget,"basket_budget":a.basket_budget,"all_orientations":a.reverse,"sampling":sampling,"pairs_sampled":len(pairs),"triples_sampled":len(baskets),
        "formal_orientation_tests_attempted":len(rows),"completed":sum("model" in r for r in rows),
        "fdr_significant_orientations":sum(r.get("fdr_significant",False) for r in rows),
        "training_qualified_orientations":sum(r.get("training_qualified",False) for r in rows),
        "validation_passing_orientations":passed_orient,"validation_passing_unique_groups":passed_groups,
        "window_boundaries":[str(x.date()) for x in cutoffs],"candidate_shortlist":candidates,"top_diagnostic_tests":ranked[:10],
        "recent_source_audits":audits,"download_errors":errors,"currency_errors":currency_errors,
        "all_tests_file":str(out/"all_tests.json"),"leaderboard":str(out/"leaderboard.csv"),"report_file":str(out/"report.json"),
        "limitations":["Current constituents, survivorship and historical membership bias. Same confirmed currency only. Sector labels are source-specific.",
                       "Pair budget fixed in advance; no filter uses deterministic hash sample, optional correlation uses discovery data only. Triple group sample bounded, not exhaustive.",
                       "20% discovery /35% training /25% validation /20% final by calendar boundaries. All attempted orientations counted in one BY FDR family; failures p=1. Basket tests use multivariate Engle-Granger, not Johansen.",
                       "Validation p-values and rolling support are heuristic secondary gates, not independent multiplicity-controlled discoveries. Final shortlist ordered before final returns, frozen models; final results exploratory, not truly pristine if previously researched.",
                       "Only pairs receive automatic frozen and secondary strict walk-forward final-period backtests; triples receive statistical diagnostics. No final-period model selection, watchlist updates, orders or data substitution.",
                       "Yahoo histories may contain known dividend errors. Optional recent audits cannot verify multi-year history. Backtest returns are adjusted-price proxies and omit execution slippage/financing/tax."]}
    (out/"report.json").write_text(json.dumps(sanitize(report),default=json_default,indent=2,allow_nan=False),encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--indices",nargs="+",choices=INDEXES,default=["FTSE100"])
    p.add_argument("--limit",type=int,default=100)
    p.add_argument("--period",choices=["5y","10y"],default="10y")
    p.add_argument("--scope",choices=["all","same","cross"],default="all")
    p.add_argument("--pair-budget",type=int,default=300)
    p.add_argument("--basket-budget",type=int,default=0)
    p.add_argument("--min-corr",type=float)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--top",type=int,default=5)
    p.add_argument("--verify-top",type=int,default=0)
    p.add_argument("--one-direction",dest="reverse",action="store_false")
    a=p.parse_args();a.indices=list(dict.fromkeys(a.indices))
    if not (2<=a.limit<=500 and 0<=a.pair_budget<=1000 and 0<=a.basket_budget<=100 and a.pair_budget+a.basket_budget>0 and
            1<=a.top<=10 and 0<=a.verify_top<=2 and 0<=a.seed<2**32 and (a.min_corr is None or 0<=a.min_corr<=1)):
        p.error("Invalid discovery budgets/settings")
    try:print(json.dumps(sanitize(run(a)),default=json_default,indent=2,allow_nan=False))
    except Exception as e:print(json.dumps({"error":str(e)}));raise SystemExit(1)
if __name__=="__main__":main()
