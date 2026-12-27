"""Research-only fixed-hedge backtesting. Never modifies screening or order state."""
import argparse
import json
import math
from datetime import date,datetime
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tradingagents_data_verify import ticker,clean

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"quant_backtest_results"
REPAIR=ROOT/"data_repair"
COLS=("yahoo_adjusted","yahoo_adjusted_reconstructed","eodhd_adjusted","eodhd_adjusted_reconstructed")

def fit_train(train):
    from tradingagents_quant import fit
    r,_=fit(np.log(train))
    for key in ("intercept","hedge_coefficient","spread_mean","spread_sd","pvalue"):
        if not math.isfinite(float(r[key])):raise ValueError("Nonfinite fit: "+key)
    if r["spread_sd"]<=1e-8:raise ValueError("Degenerate training spread")
    return r

def simulate(test,params,fee_bps=10,borrow_pct=3,entry=2,exit=.5,active=True):
    """At t close observe signal; at t+1 close execute; exposure earns subsequent price moves.
    Fixed quantities within each position, normalized gross notional at entry, calendar-day borrow.
    Liquidate at last close. One trade episode ends at exit; entry and exit costs included.
    """
    beta=float(params["hedge_coefficient"])
    w=np.array([1.,-beta])/(1+abs(beta))
    fee=fee_bps/10000; borrow=borrow_pct/100
    equity=1.; exposure=np.zeros(2);direction=0;pending=0;trade_start=None;trade_date=None
    prev_px=None;prev_day=None;rows=[];trades=[];total_fees=total_borrow=0.;entries=0;ruin=False
    for i,(day,row) in enumerate(test.iterrows()):
        px=row.to_numpy(float);previous_equity=equity;gross_pnl=0.;borrow_cost=0.;fee_cost=0.
        if prev_px is not None and direction:
            ratio=px/prev_px
            gross_pnl=float(exposure@(ratio-1))
            borrow_cost=float(np.abs(exposure[exposure<0]).sum())*borrow*max(1,(day-prev_day).days)/365
            equity+=gross_pnl-borrow_cost;exposure*=ratio
        total_borrow+=borrow_cost
        # Cash out at final close, or if prior close decided to exit.
        final=i==len(test)-1
        target=0 if final or not active or equity<=0 else pending
        if direction and target!=direction:
            charge=float(np.abs(exposure).sum())*fee
            equity-=charge;fee_cost+=charge;exposure[:]=0
            trades.append({"entry_date":str(trade_date.date()),"exit_date":str(day.date()),
                           "direction":direction,"return_on_entry_nav":equity/trade_start-1})
            direction=0;trade_start=None;trade_date=None
        if not direction and target and equity>0 and not final:
            trade_start=equity;trade_date=day
            exposure=target*w*equity
            charge=float(np.abs(exposure).sum())*fee
            equity-=charge;fee_cost+=charge;direction=target;entries+=1
        total_fees+=fee_cost
        if equity<=0:
            # Stop rather than invent returns beyond insolvency.
            ruin=True
        z=(math.log(px[0])-params["intercept"]-beta*math.log(px[1])-params["spread_mean"])/params["spread_sd"]
        if active and not ruin:
            if direction==0:
                pending=1 if z<=-entry else -1 if z>=entry else 0
            elif direction==1:pending=0 if z>=-exit else direction
            else:pending=0 if z<=exit else direction
        else:pending=0
        rows.append({"date":day,"zscore":float(z),"position":direction,"signal_for_next_close":pending if not final else 0,
                     "gross_pnl":gross_pnl,"borrow_cost":borrow_cost,"transaction_cost":fee_cost,
                     "net_return":equity/previous_equity-1,"equity":equity,"gross_exposure":float(np.abs(exposure).sum())})
        prev_px=px;prev_day=day
        if ruin:break
    f=pd.DataFrame(rows).set_index("date")
    return f,trades,{"entries":entries,"transaction_cost_initial_nav":total_fees,"borrowing_cost_initial_nav":total_borrow,"insolvent":ruin}

def metrics(daily,trades):
    r=daily.net_return.to_numpy(float);eq=np.cumprod(1+r);n=len(r)
    vol=float(np.std(r,ddof=1)) if n>1 else 0.
    downside=float(np.sqrt(np.mean(np.minimum(r,0)**2)))
    gains=[t["return_on_entry_nav"] for t in trades if t["return_on_entry_nav"]>0]
    losses=[t["return_on_entry_nav"] for t in trades if t["return_on_entry_nav"]<0]
    # Daily returns include cash days. Profit factor uses positive/negative trade return on entry NAV.
    return {"sessions":n,"cumulative_return":float(eq[-1]-1),
            "annualised_return":float(eq[-1]**(252/n)-1) if eq[-1]>0 else None,
            "annualised_volatility":vol*math.sqrt(252),
            "sharpe_zero_rf":float(r.mean()/vol*math.sqrt(252)) if vol>1e-12 else None,
            "sortino_zero_target":float(r.mean()/downside*math.sqrt(252)) if downside>1e-12 else None,
            "maximum_drawdown":float(np.min(eq/np.maximum.accumulate(np.r_[1.,eq])[1:]-1)),
            "closed_trades":len(trades),"win_rate":len(gains)/len(trades) if trades else None,
            "profit_factor_trade_returns":sum(gains)/abs(sum(losses)) if losses else None,
            "profit_factor_note":"Undefined without losing trades; trade-return based, not currency P&L."}

def evaluate(price,mode,method,train_days,test_days,fee,borrow):
    if len(price)<150:raise ValueError("At least 150 common observations required")
    if method=="split":
        split=int(.7*len(price));windows=[(0,split,len(price))]
    else:
        windows=[(i-train_days,i,i+test_days) for i in range(train_days,len(price)-test_days+1,test_days)]
        if not windows:raise ValueError("Insufficient observations for complete walk-forward fold")
    folds=[];parts=[];trades=[];entries=0;eligible_count=0;simulated=0;failures=0;fees=costs=0.;ruin=False
    combined_nav=1.
    for l,m,h in windows:
        train=price.iloc[l:m];test=price.iloc[m:h]
        meta={"train_start":str(train.index[0].date()),"train_end":str(train.index[-1].date()),
              "test_start":str(test.index[0].date()),"test_end":str(test.index[-1].date()),"test_sessions":len(test)}
        try:
            p=fit_train(train)
            issues=[]
            if not p["cointegration_supported_5pct"]:issues.append("Training I(1)/cointegration gate failed")
            if p["hedge_coefficient"]<=0:issues.append("Nonpositive hedge; spread may have same-side exposure")
            eligible=not issues;eligible_count+=int(eligible)
            active=eligible or mode=="exploratory"
            daily,ts,sim=simulate(test,p,fee,borrow,active=active)
            meta.update(training_test=p,statistically_eligible=eligible,gate_issues=issues,
                        exposure_type="opposing legs" if p["hedge_coefficient"]>0 else "same-side/one-leg diagnostic",
                        status="simulated" if active else "strict_gate_rejected",**sim)
            parts.append(daily.assign(fold=len(folds)+1))
            trades.extend([dict(t,fold=len(folds)+1) for t in ts])
            entries+=sim["entries"];simulated+=int(active)
            fees+=combined_nav*sim["transaction_cost_initial_nav"];costs+=combined_nav*sim["borrowing_cost_initial_nav"]
            combined_nav*=float(daily.equity.iloc[-1])
            ruin=sim["insolvent"]
            folds.append(meta)
            if ruin:break
        except Exception as exc:
            failures+=1;folds.append(dict(meta,status="unavailable",reason=str(exc)))
    report={"mode":mode,"method":method,"planned_folds":len(windows),"evaluated_folds":len(folds),
            "statistically_eligible_folds":eligible_count,"simulated_folds":simulated,"unavailable_folds":failures,
            "entries":entries,"transaction_cost_fraction_initial_nav":fees,"borrowing_cost_fraction_initial_nav":costs,"insolvent":ruin,
            "folds":folds,"unused_trailing_sessions":len(price)-windows[-1][2]}
    if not parts:return dict(report,status="unavailable",performance=None),pd.DataFrame(),trades
    daily=pd.concat(parts);daily["combined_equity"]=(1+daily.net_return).cumprod()
    if simulated==0:report.update(status="no_strategy_executed",performance=None)
    elif failures or ruin:report.update(status="partial_or_insolvent",performance=metrics(daily,trades),performance_note="Partial tested sessions only; not comparable to complete runs.")
    elif entries==0:report.update(status="simulated_no_entries",performance=metrics(daily,trades))
    else:report.update(status="simulated",performance=metrics(daily,trades))
    return report,daily,trades

def latest_repair(symbols):
    for p in sorted(REPAIR.glob("*/report.json"),reverse=True):
        try:
            r=json.loads(p.read_text(encoding="utf-8"))
            if r.get("symbols")==symbols and all("observations" in r["results"].get(t,{}) for t in symbols):
                return p,r
        except (OSError,ValueError,KeyError):continue
    raise ValueError("No matching completed data_repair report. Run data_repair first, or use source yahoo.")

def load_repaired(symbols):
    p,r=latest_repair(symbols)
    frames=[]
    for t in symbols:
        f=pd.read_csv(p.parent/(t.replace(".","_")+"_reconstructed.csv"),index_col=0,parse_dates=True)
        frames.append(pd.DataFrame({c:clean(f[c]) for c in COLS}).add_prefix(t+"|"))
    currencies=[r["results"][t]["quote_currency"] for t in symbols]
    cc=[{"GBp":"GBP","GBX":"GBP"}.get(c,c) for c in currencies]
    if None in cc or len(set(cc))!=1:raise ValueError("Pair must use the same underlying quote currency")
    joint=pd.concat(frames,axis=1,join="inner").dropna()
    sets={}
    for c in COLS:
        f=joint[[t+"|"+c for t in symbols]].copy();f.columns=symbols;sets[c]=f
    return sets,{"source_report":str(p),"disputed_closes":{t:r["results"][t].get("disputed_close_dates") for t in symbols},
                 "warning":"Saved candidate histories are not verified. Disputed prices are retained. Strict means statistical gate only."}

def load_yahoo(symbols,period):
    from tradingagents_quant import fetch_prices
    from tradingagents_quant_lab import quote_currency
    c=[quote_currency(t) for t in symbols]
    if None in c or len(set(c))!=1:raise ValueError("Confirmed same-currency pair required")
    data,errors=fetch_prices(symbols,period,date.today().isoformat())
    if any(t not in data for t in symbols):raise ValueError("Missing history: "+str(errors))
    f=pd.concat([clean(data[t]).rename(t) for t in symbols],axis=1,join="inner").dropna()
    return {"yahoo_adjusted":f},{"source":"Yahoo Finance adjusted close; original vendor series, no repair",
        "warning":"Existing optional verification gate respected; full historical data not independently corroborated."}

def run(a):
    symbols=[ticker(t)[0] for t in a.symbols]
    if len(set(symbols))!=2:raise ValueError("Choose two distinct securities")
    sets,provenance=load_repaired(symbols) if a.source=="repaired" else load_yahoo(symbols,a.period)
    out=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f");out.mkdir(parents=True)
    modes=["strict","exploratory"] if a.mode=="both" else [a.mode]
    report={"symbols":symbols,"source":a.source,"provenance":provenance,"method":a.method,
            "train_days":a.train_days if a.method=="walk-forward" else None,"test_days":a.test_days if a.method=="walk-forward" else None,
            "fee_bps_per_dollar_traded":a.fee_bps,"annual_borrow_pct":a.borrow_pct,
            "notes":["Strict mode applies training EG/I(1) and positive hedge only; not the original Quant Lab structural/held-out gates, no paper-trading eligibility.",
                     "Exploratory mode simulates statistically rejected but numerically fit-able relationships. Negative beta can imply two long or two short legs, not a conventional pairs trade.",
                     "Signals at close execute at following close, fixed quantities until exit, final liquidation each fold, reset model at fold boundary; no test-period refit.",
                     "Adjusted-price return proxy, 10 bps default turnover, daily prorated short borrow, no slippage/financing/availability/tax. No orders.",
                     "Risk-free and Sortino target are zero; cash days included; undefined ratios are null. No performance when strict rejects every fold. Parameters fixed, experiments not independent final evidence."],"results":{}}
    for name,price in sets.items():
        for mode in modes:
            key=name+"_"+mode
            try:
                result,daily,trades=evaluate(price,mode,a.method,a.train_days,a.test_days,a.fee_bps,a.borrow_pct)
                if len(daily):
                    f=out/(key+"_daily.csv");daily.to_csv(f);result["daily_csv"]=str(f)
                    fig,ax=plt.subplots(figsize=(10,4),constrained_layout=True)
                    ax.plot(daily.index,daily.combined_equity,color="#344a3e")
                    ax.axhline(1,color="gray",linestyle="--");ax.set_title(key.replace("_"," ")+" — simulated equity")
                    png=out/(key+"_equity.png");fig.savefig(png,dpi=150);plt.close(fig);result["equity_chart"]=str(png)
                    t=out/(key+"_trades.csv");pd.DataFrame(trades,columns=["entry_date","exit_date","direction","return_on_entry_nav","fold"]).to_csv(t,index=False);result["trades_csv"]=str(t)
                report["results"][key]=result
            except Exception as e:report["results"][key]={"status":"unavailable","reason":str(e)}
    report["report_file"]=str(out/"report.json")
    from tradingagents_quant import sanitize,json_default
    report=sanitize(report)
    (out/"report.json").write_text(json.dumps(report,indent=2,default=json_default,allow_nan=False),encoding="utf-8")
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--symbols",nargs=2,required=True)
    p.add_argument("--source",choices=["repaired","yahoo"],default="repaired")
    p.add_argument("--mode",choices=["strict","exploratory","both"],default="both")
    p.add_argument("--method",choices=["split","walk-forward"],default="split")
    p.add_argument("--period",choices=["1y","5y","10y"],default="5y")
    p.add_argument("--train-days",type=int,default=150);p.add_argument("--test-days",type=int,default=40)
    p.add_argument("--fee-bps",type=float,default=10);p.add_argument("--borrow-pct",type=float,default=3)
    a=p.parse_args()
    if not (100<=a.train_days<=1000 and 30<=a.test_days<=252 and 0<=a.fee_bps<=100 and 0<=a.borrow_pct<=100):
        p.error("Invalid window or cost setting")
    try:
        from tradingagents_quant import json_default
        print(json.dumps(run(a),indent=2,default=json_default,allow_nan=False))
    except Exception as e:
        print(json.dumps({"error":str(e)}));raise SystemExit(1)
if __name__=="__main__":main()
