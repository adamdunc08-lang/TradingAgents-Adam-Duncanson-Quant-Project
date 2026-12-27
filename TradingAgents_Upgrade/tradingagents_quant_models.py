"""Research-only model comparison. No orders, watchlist or virtual-book changes."""
import argparse
import json
import math
import re
import sys
from datetime import date, datetime
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint
from statsmodels.tsa.vector_ar.vecm import coint_johansen, VECM
from tradingagents_quant import adf_p, sanitize, json_default, yahoo_ticker
from tradingagents_quant_lab import cached_prices, quote_currency, metrics

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"quant_models"
MODELS=("fixed","kalman","johansen","vecm","ou","regime","factor_neutral")
TRAIN,VALID,TEST=504,315,63
FEE,BORROW=.001,.03

def gross(w):
    a=np.asarray(w,dtype=float)
    n=np.abs(a).sum()
    if not np.isfinite(a).all() or n<1e-9:raise ValueError("Invalid hedge vector")
    return a/n

def ols(y,x):
    X=np.column_stack([np.ones(len(y)),x])
    return np.linalg.lstsq(X,y,rcond=None)[0]

def i1(x):
    return all(adf_p(pd.Series(c))>=.05 and adf_p(pd.Series(np.diff(c)))<.05 for c in x.T)

def eg(y,x):
    stat,p,_=coint(y,x,trend="c",autolag="aic")
    if not np.isfinite(p):raise ValueError("Degenerate Engle-Granger result")
    return float(p)

def center_scale(s):
    mean=float(np.mean(s));sd=float(np.std(s,ddof=1))
    if not np.isfinite(sd) or sd<=1e-8:raise ValueError("Degenerate spread standard deviation")
    return mean,sd

def johansen(x):
    r=coint_johansen(x,det_order=0,k_ar_diff=1)
    trace=np.asarray(r.lr1);critical=np.asarray(r.cvt)[:,1]
    if not (np.isfinite(trace).all() and np.isfinite(critical).all()):raise ValueError("Nonfinite Johansen test")
    rank=0
    for stat,cv in zip(trace,critical):
        if stat>cv:rank+=1
        else:break
    return rank,trace.tolist(),critical.tolist(),np.asarray(r.evec[:,0])

class Kalman:
    """Two-dimensional random-walk intercept/slope, sequential predictions."""
    def __init__(self,initial):
        y,x=initial.T
        self.xmean=float(x.mean());self.xscale=float(x.std(ddof=1))
        if self.xscale<1e-8:raise ValueError("Constant initial hedge series")
        xs=(x-self.xmean)/self.xscale
        self.state=ols(y,xs)
        res=y-self.state[0]-self.state[1]*xs
        self.R=max(float(np.var(res,ddof=2)),1e-7)
        self.Q=np.eye(2)*self.R*1e-4 # fixed prior, not tuned on test
        self.P=np.eye(2)*self.R
    def step(self,row):
        y,x=row
        H=np.array([1.,(x-self.xmean)/self.xscale])
        beta=float(self.state[1]/self.xscale)
        P=self.P+self.Q
        residual=float(y-H@self.state)
        K=P@H/(H@P@H+self.R)
        self.state=self.state+K*residual
        A=np.eye(2)-np.outer(K,H)
        self.P=A@P@A.T+np.outer(K,K)*self.R # Joseph update
        return residual,np.array([1.,-beta]),bool(beta>0 and np.isfinite(beta))

class HMM:
    """Two-state Gaussian Markov regime model, trained by scaled EM; forward filter thereafter."""
    def __init__(self,changes):
        self.scale=max(float(np.std(changes)),1e-8)
        x=np.asarray(changes)/self.scale
        self.mu=np.array([0.,0.])
        self.var=np.array([.4,2.])
        self.trans=np.array([[.95,.05],[.05,.95]])
        self.initial=np.array([.5,.5])
        for _ in range(15):
            e=self.emission(x)
            f,sc=self.forward(e)
            b=np.ones_like(f)
            for t in range(len(x)-2,-1,-1):
                b[t]=self.trans@(e[t+1]*b[t+1])/sc[t+1]
            g=f*b;g/=g.sum(axis=1,keepdims=True)
            xi=np.zeros((2,2))
            for t in range(len(x)-1):
                mat=f[t,:,None]*self.trans*(e[t+1]*b[t+1])[None,:]
                xi+=mat/max(mat.sum(),1e-300)
            self.trans=np.clip(xi,1e-6,None);self.trans/=self.trans.sum(axis=1,keepdims=True)
            self.initial=np.maximum(g[0],1e-6);self.initial/=self.initial.sum()
            weight=np.maximum(g.sum(axis=0),1e-6)
            self.mu=(g*x[:,None]).sum(axis=0)/weight
            self.var=np.maximum((g*(x[:,None]-self.mu)**2).sum(axis=0)/weight,1e-4)
        self.low=int(np.argmin(self.var))
        self.distinct=bool(self.var.max()/self.var.min()>=1.5)
        self.prob=self.forward(self.emission(x))[0][-1]
    def emission(self,x):
        x=np.atleast_1d(x)[:,None]
        return np.maximum(np.exp(np.maximum(-.5*(x-self.mu)**2/self.var,-690))/np.sqrt(2*np.pi*self.var),1e-300)
    def forward(self,e):
        f=np.zeros_like(e);sc=np.zeros(len(e))
        for t in range(len(e)):
            pred=self.initial if t==0 else f[t-1]@self.trans
            raw=pred*e[t];sc[t]=max(raw.sum(),1e-300);f[t]=raw/sc[t]
        return f,sc
    def step(self,change):
        raw=(self.prob@self.trans)*self.emission([change/self.scale])[0]
        self.prob=raw/max(raw.sum(),1e-300)
        return float(self.prob[self.low])

class Model:
    def __init__(self,name,train):
        self.name=name;self.n=train.shape[1];self.extra={};self.kalman=None;self.hmm=None;self.vecm=None
        self.last=train[-1].copy()
        self.previous_spread=None
        self.w=None
        self.train_ok=False
        self.i1=i1(train)
        if name in ("fixed","kalman","ou","regime"):
            a,b=ols(train[:,0],train[:,1]);self.w=np.array([1.,-b])
            p=eg(train[:,0],train[:,1])
            self.train_ok=bool(self.i1 and p<.05 and b>0)
            self.extra={"training_engle_granger_p":p,"training_beta":float(b),"training_i1":self.i1}
            raw=train@self.w
            if name=="kalman":
                self.kalman=Kalman(train[:126])
                pred=[self.kalman.step(row) for row in train[126:]]
                raw=np.array([v[0] for v in pred])
                self.w=pred[-1][1]
                self.train_ok=bool(self.train_ok and pred[-1][2])
                self.extra.update(kalman_initialization_days=126,kalman_q_over_r=1e-4,
                                  innovation_note="Adaptive forecast residual stationarity is not a conventional cointegration test; initial fixed EG gate retained.")
            elif name=="ou":
                intercept,phi=ols(raw[1:],raw[:-1])
                if not 0<phi<1:raise ValueError("OU AR(1) coefficient must lie between 0 and 1")
                innovation=raw[1:]-intercept-phi*raw[:-1]
                self.center=float(intercept/(1-phi))
                self.sd=float(np.std(innovation,ddof=1)/np.sqrt(1-phi**2))
                if self.sd<=1e-8 or not np.isfinite(self.sd):raise ValueError("OU stationary variance invalid")
                self.extra.update(ou_phi=float(phi),ou_kappa_per_day=float(-np.log(phi)),ou_half_life_days=float(-np.log(2)/np.log(phi)),ou_equilibrium=self.center,ou_equilibrium_sd=self.sd)
            elif name=="regime":
                self.hmm=HMM(np.diff(raw))
                self.train_ok=bool(self.train_ok and self.hmm.distinct)
                self.previous_spread=float(raw[-1])
                self.extra.update(regime_transition=self.hmm.trans.tolist(),regime_daily_change_sd=(np.sqrt(self.hmm.var)*self.hmm.scale).tolist(),low_variance_state=self.hmm.low,low_regime_entry_probability=.70)
        elif name in ("johansen","vecm"):
            rank,trace,crit,v=johansen(train)
            self.extra={"johansen_rank_5pct":rank,"trace_statistics":trace,"trace_critical_95":crit,"training_i1":self.i1}
            if rank!=1:raise ValueError("Requires exactly one Johansen cointegrating vector; rank="+str(rank))
            self.train_ok=bool(self.i1)
            if name=="vecm":
                fitted=VECM(train,k_ar_diff=1,coint_rank=1,deterministic="ci").fit()
                self.vecm=fitted
                v=np.asarray(fitted.beta[:,0])
                self.extra.update(vecm_alpha=fitted.alpha.tolist(),vecm_beta=fitted.beta.tolist(),vecm_gamma=fitted.gamma.tolist(),vecm_intercept=np.asarray(fitted.det_coef_coint).tolist())
            if abs(v[0])<1e-7:raise ValueError("Cointegration vector has near-zero first loading")
            self.w=v/v[0];raw=train@self.w
            if not (np.any(self.w>0) and np.any(self.w<0)):self.train_ok=False
        elif name=="factor_neutral":
            # Estimate simple-return market betas on training data only.
            returns=np.exp(np.diff(train,axis=0))-1
            ba=ols(returns[:,0],returns[:,2])[1];bb=ols(returns[:,1],returns[:,2])[1]
            ya=train[:,0]-ba*train[:,2];xb=train[:,1]-bb*train[:,2]
            _,b=ols(ya,xb);self.w=np.array([1.,-b,-(ba-b*bb)])
            p=eg(ya,xb)
            self.train_ok=bool(self.i1 and p<.05 and b>0)
            raw=train@self.w
            self.extra={"training_i1":self.i1,"transformed_engle_granger_p_exploratory":p,"first_stock_return_beta":float(ba),"second_stock_return_beta":float(bb),"estimated_training_market_beta":float(gross(self.w)@np.array([ba,bb,1.])),"note":"Factor coefficient constrained using training return betas; transformed EG p-value is exploratory, not a calibrated multivariate test."}
        else:raise ValueError("Unknown model")
        if name!="ou":self.center,self.sd=center_scale(raw)
        self.extra.update(training_spread_center=float(self.center),training_spread_scale=float(self.sd),
                          training_qualified=self.train_ok,train_end_weights=gross(self.w).tolist())
        self.previous_row=train[-2].copy()

    def step(self,row):
        enabled=True;aux={}
        if self.kalman:
            residual,w,enabled=self.kalman.step(row)
        else:
            w=self.w;residual=float(row@w)
        z=(residual-self.center)/self.sd
        if self.hmm:
            prob=self.hmm.step(residual-self.previous_spread)
            self.previous_spread=residual
            enabled=bool(prob>=.70);aux["low_volatility_regime_probability"]=prob
        if self.vecm:
            b=self.vecm.beta;alpha=self.vecm.alpha;gamma=self.vecm.gamma
            ect=b.T@row+np.asarray(self.vecm.det_coef_coint).reshape(-1)
            forecast=alpha@ect+gamma@(row-self.last)
            change=float(w@forecast)
            enabled=bool(z*change<0);aux["forecast_spread_change"]=change
        self.last=row.copy()
        return float(z),gross(w),bool(enabled),float(residual),aux

def validate_model(m,train,val):
    # All observations precede the test fold. For Kalman/HMM, forward updates only.
    records=[m.step(r) for r in val]
    z=np.array([r[0] for r in records]);w=np.array([r[1] for r in records]);raw=np.array([r[3] for r in records])
    issues=[]
    if not m.train_ok:issues.append("Training relationship not qualified")
    p=float(adf_p(pd.Series(raw)))
    if not np.isfinite(p) or p>=.05:issues.append("Held-out spread/innovation ADF failed")
    tests=[float(adf_p(pd.Series(raw[i:i+126]))) for i in range(0,len(raw)-125,21)]
    support=sum(np.isfinite(x) and x<.05 for x in tests)/len(tests) if tests else 0.
    if support<.5:issues.append("Less than 50% rolling residual-stationarity support")
    shift=abs(float(z[-63:].mean()-z[-126:-63].mean()))
    if not np.isfinite(shift) or shift>1.5:issues.append("Residual mean shifted by more than 1.5 training SD")
    ratio=float(np.std(raw,ddof=1)/m.sd)
    if not np.isfinite(ratio) or not .5<=ratio<=2.5:issues.append("Validation spread volatility outside 0.5–2.5 times training scale")
    drift=None
    if m.kalman:
        changes=np.abs(np.diff(w,axis=0)).sum(axis=1)
        drift=float(np.quantile(changes,.95))
        if not np.isfinite(drift) or drift>.15 or np.any(w[:,1]>=0):issues.append("Adaptive hedge became unstable/non-positive")
        drift_type="95th percentile daily gross-weight L1 change; limit 0.15"
    elif m.name=="factor_neutral":
        returns=np.exp(np.diff(val,axis=0))-1
        betas=[ols(returns[:,i],returns[:,2])[1] for i in (0,1)]
        drift=abs(float(gross(m.w)@np.array([*betas,1.])))
        if not np.isfinite(drift) or drift>.15:issues.append("Held-out market beta exceeds 0.15")
        drift_type="absolute held-out portfolio market beta; limit 0.15"
    else:
        try:
            if m.name in ("johansen","vecm"):
                rank,_,_,v=johansen(val[-252:])
                if rank!=1 or abs(v[0])<1e-7:raise ValueError("Recent rank not one")
                new=gross(v/v[0])
            else:
                _,b=ols(val[-252:,0],val[-252:,1]);new=gross([1,-b])
                if b<=0:raise ValueError("Recent hedge non-positive")
                # For pairs use same relative beta drift threshold as Quant Lab.
                old=-m.w[1];drift=abs(float(b-old)/old)
            if drift is None:drift=float(np.abs(new-gross(m.w)).sum())
            if not np.isfinite(drift) or drift>.30:issues.append("Recent hedge drift exceeds 30%")
        except Exception as e:issues.append("Recent hedge unavailable: "+str(e))
        drift_type="relative pair beta drift (or gross vector L1 drift for baskets); limit 0.30"
    return {"eligible":not issues,"issues":issues,"heldout_adf_p":p,"rolling_adf_support":support,"rolling_tests":len(tests),"residual_mean_shift":shift,"validation_scale_ratio":ratio,"hedge_diagnostic":drift,"hedge_diagnostic_type":drift_type}

def simulate(m,test,prev,eligible):
    # All models use same next-close execution and daily gross-target rebalancing.
    equity=1.;exposure=np.zeros(test.shape[1]);pending=None;direction=0
    output=[];entries=0;fees=0.;borrow=0.
    for i,(day,px) in enumerate(test.iterrows()):
        prev_equity=equity
        px=px.to_numpy(float)
        days=max(1,(day-prev[0]).days)
        ratio=px/prev[1]
        equity+=float(exposure@(ratio-1))
        borrow_cost=float(np.abs(exposure[exposure<0]).sum())*BORROW*days/365
        equity-=borrow_cost;borrow+=borrow_cost
        exposure*=ratio
        if eligible and pending is not None and i<len(test)-1:
            target_dir,target_weights=pending
            if equity>0:
                target=target_dir*target_weights*equity
                fee=float(np.abs(target-exposure).sum())*FEE
                equity-=fee;fees+=fee;exposure=target
                if direction==0 and target_dir!=0:entries+=1
                direction=target_dir
        z=None;aux={}
        if eligible:
            z,w,entry_ok,_,aux=m.step(np.log(px))
            if direction:
                exit_now=(direction>0 and (z>=-.5 or z<=-4)) or (direction<0 and (z<=.5 or z>=4)) or (m.kalman is not None and w[1]>=0)
                pending=(0 if exit_now else direction,w)
            else:
                next_dir=1 if z<=-2 and z>-4 else -1 if z>=2 and z<4 else 0
                pending=(next_dir if entry_ok else 0,w)
        if i==len(test)-1 or equity<=0:
            fee=float(np.abs(exposure).sum())*FEE
            equity-=fee;fees+=fee;exposure*=0;direction=0
        output.append({"date":str(day.date()),"return":equity/prev_equity-1 if prev_equity>0 else 0.,"z":z,"direction":direction,**aux})
        prev=(day,px)
        if equity<=0:break
    return output,entries,fees,borrow

def write(path,obj):
    path.write_text(json.dumps(sanitize(obj),default=json_default,indent=2,allow_nan=False),encoding="utf-8")

def run(a):
    stocks=[yahoo_ticker(x) for x in a.symbols]
    if not 2<=len(stocks)<=5 or len(stocks)!=len(set(stocks)):raise ValueError("Provide 2–5 distinct symbols")
    requested=list(MODELS) if a.model=="all" else [a.model]
    currencies={t:quote_currency(t) for t in stocks}
    if None in currencies.values() or len(set(currencies.values()))!=1:raise ValueError("All securities must have a confirmed common quote currency")
    cur=next(iter(currencies.values()))
    factor=yahoo_ticker(a.factor) if a.factor else {"GBP":"ISF.L","USD":"SPY"}.get(cur)
    factor_error=None
    if "factor_neutral" in requested:
        if not factor or factor in stocks or quote_currency(factor)!=cur:
            factor_error="Specify a distinct factor ETF with same confirmed quote currency"
    else:factor=None
    symbols=stocks+([factor] if factor and not factor_error else [])
    asof=date.today().isoformat()
    data,errors=cached_prices(symbols,a.period,asof)
    missing=[t for t in stocks if t not in data]
    if missing:raise ValueError("Missing stock histories: "+str(missing))
    if factor and factor not in data:factor_error="Factor history unavailable"
    common=stocks+([factor] if factor and not factor_error else [])
    px=pd.concat([data[t].rename(t) for t in common],axis=1,join="inner").dropna().sort_index()
    px=px[(px>0).all(axis=1)]
    if len(px)<TRAIN+VALID+TEST:raise ValueError("Insufficient matched history for a complete fold")
    folder=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True,exist_ok=True)
    summaries=[];allfolds=[];allreturns=[]
    for name in requested:
        if name=="factor_neutral" and factor_error:
            summaries.append({"model":name,"error":factor_error});continue
        cols=stocks if name in ("johansen","vecm") else stocks[:2]+([factor] if name=="factor_neutral" else [])
        p=px[cols];folds=[];daily=[];entries=0;fee=0.;borrow=0.
        for stop in range(TRAIN+VALID,len(p)-TEST+1,TEST):
            train=p.iloc[stop-VALID-TRAIN:stop-VALID]
            val=p.iloc[stop-VALID:stop]
            test=p.iloc[stop:stop+TEST]
            fold={"model":name,"train_end":str(train.index[-1].date()),"validation_end":str(val.index[-1].date()),"test_start":str(test.index[0].date()),"test_end":str(test.index[-1].date()),"eligible":False}
            try:
                m=Model(name,np.log(train.to_numpy(float)))
                fold["fit"]=m.extra
                v=validate_model(m,np.log(train.to_numpy(float)),np.log(val.to_numpy(float)))
                fold["validation"]=v;fold["eligible"]=v["eligible"]
                rows,e,f,b=simulate(m,test,(val.index[-1],val.iloc[-1].to_numpy(float)),v["eligible"])
            except Exception as ex:
                fold["error"]=str(ex);fold["eligible"]=False
                rows=[{"date":str(d.date()),"return":0.,"z":None,"direction":0} for d in test.index]
                e=f=b=0
            for r in rows:r["model"]=name
            fold["entries"]=e;fold["performance"]=metrics([r["return"] for r in rows])
            folds.append(fold);daily.extend(rows);entries+=e;fee+=f;borrow+=b
            if any(r["return"]<=-1 for r in rows):break
        summary={"model":name,"instruments":cols,"complete_folds":len(folds),"eligible_folds":sum(f["eligible"] for f in folds),"failed_or_unavailable_folds":sum("error" in f for f in folds),"entries":entries,
                 "metrics":metrics([r["return"] for r in daily]),
                 "fold_normalized_fee_sum":fee,"fold_normalized_borrow_sum":borrow,
                 "last_fold":folds[-1] if folds else None,
                 "status":"ALL_FOLDS_REJECTED_OR_UNAVAILABLE" if all("error" in f for f in folds) else "RESEARCH_ONLY" if entries else "NO_SIMULATED_ENTRIES"}
        summaries.append(summary);allfolds.extend(folds);allreturns.extend(daily)
    details={"models":summaries,"folds":allfolds,"source":"Yahoo adjusted daily closes","instruments":stocks,"factor":factor,
             "matched_observations":len(px),"first_session":str(px.index[0].date()),"last_session":str(px.index[-1].date()),
             "download_errors":errors,"folds_csv":str(folder/"folds.csv"),"daily_csv":str(folder/"daily_returns.csv"),"report_file":str(folder/"report.json"),
             "method":"Train 504 / validate 315 / test 63 consecutive matched days, nonoverlapping complete test folds only; equal date windows and fee assumptions; each fold starts flat, rebalances gross weights to current equity at next close, and closes at boundary. Costs 10 bps turnover, 3% annual borrow on short exposure. No financing/slippage/tax or idle cash interest. Partial final folds excluded. Compared models have different training gates and number of legs; fixed comparator uses common diagnostics and daily rebalancing, not exact old Quant Lab backtest. No live or paper orders; selected pair and model comparison is exploratory, model selection bias remains."}
    pd.DataFrame(allfolds).to_csv(folder/"folds.csv",index=False);pd.DataFrame(allreturns).to_csv(folder/"daily_returns.csv",index=False)
    write(folder/"report.json",details)
    # Model-level summary returned to agent; full diagnostic records remain local.
    details.pop("folds")
    return details

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols",nargs="+",required=True)
    p.add_argument("--model",choices=["all",*MODELS],default="all")
    p.add_argument("--period",choices=["5y","10y"],default="10y")
    p.add_argument("--factor")
    a=p.parse_args()
    # Use distinct research lock and avoid concurrent cached-price writes from Quant Lab.
    import os
    lock=ROOT/"quant_lab"/"research.lock";lock.parent.mkdir(parents=True,exist_ok=True)
    acquired=False
    try:
        fd=os.open(lock,os.O_WRONLY|os.O_CREAT|os.O_EXCL);acquired=True;os.write(fd,str(os.getpid()).encode());os.close(fd)
        result=run(a)
        print(json.dumps(sanitize(result),default=json_default,indent=2,allow_nan=False));return 0
    except FileExistsError:
        print(json.dumps({"error":"Quant Lab research lock is active; wait until the other job finishes."}));return 1
    except Exception as e:
        print(json.dumps({"error":str(e)}));return 1
    finally:
        if acquired:lock.unlink(missing_ok=True)
if __name__=="__main__":raise SystemExit(main())
