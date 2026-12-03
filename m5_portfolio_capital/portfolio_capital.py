"""Module 5: Portfolio loss distribution, capital, stress tests and risk-based pricing.

Business question: "Even if every loan is priced fairly on average, how bad can a bad year be, how much capital covers it, and are we paid for the risk?"
Key idea: defaults are not independent. In a bad economy many borrowers struggle at once. A single hidden "economy" factor (Vasicek / Gaussian copula) captures this.
Data: Lending Club 36-month loans. Calibrate on 2012-2013 originations; test on the 2014 originations (162k loans, about $2.0B).
Steps: (1) estimate default probability and correlation from the earlier vintages, (2) simulate 100,000 possible years for the 2014 book,
       (3) see where the realized 2014 loss falls, (4) stress test, (5) check whether pricing covers expected loss, funding, costs and capital.
"""
import duckdb, numpy as np, pandas as pd
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
FUND=0.04; OPEX=0.02; COE=0.12; AVG_BAL=0.5   # assumptions: funding cost per year, opex as % of originated balance, cost of equity, avg outstanding balance as share of original
df=duckdb.connect().execute("""select *, (loan_status!='Fully Paid')::int bad, coalesce(date_diff('month',issue_dt,last_pymnt_dt),0) m_last
  from read_parquet('data/lc.parquet') where trim(term)='36 months' and issue_dt between date '2012-01-01' and date '2014-12-01'
  and (loan_status='Fully Paid' or loan_status like '%Charged Off' or loan_status='Default') and application_type='Individual'""").df()
df['issue_dt']=pd.to_datetime(df.issue_dt); df['q']=df.issue_dt.dt.to_period('Q').astype(str)
cal=df[df.issue_dt<'2014-01-01']; tst=df[df.issue_dt>='2014-01-01'].copy()
LGD=1-(cal[cal.bad==1].recoveries.sum()-cal[cal.bad==1].collection_recovery_fee.fillna(0).sum())/(cal[cal.bad==1].loan_amnt-cal[cal.bad==1].total_rec_prncp).clip(lower=1).sum()
print('loans',len(df),'| calibration',len(cal),'| 2014 test',len(tst),'| LGD',round(LGD,3))
# (1) PD by grade from 2012-2013; asset correlation from the spread of default rates across vintage quarters
pdg=cal.groupby('grade').bad.mean(); tbl=cal.groupby(['grade','q']).bad.agg(['mean','size']).reset_index()
def vas_var(p,rho): 
    a=norm.ppf(p); return multivariate_normal.cdf([a,a],mean=[0,0],cov=[[1,rho],[rho,1]])-p*p
rho_g={}; wts={}
for g,t in tbl.groupby('grade'):
    t=t[t['size']>=800]
    if len(t)<4: continue
    p=pdg[g]; obs=np.average((t['mean']-np.average(t['mean'],weights=t['size']))**2,weights=t['size'])-np.average(p*(1-p)/t['size'],weights=t['size'])
    obs=max(obs,1e-7)
    try: rho_g[g]=brentq(lambda r: vas_var(p,r)-obs,1e-4,0.6)
    except Exception: rho_g[g]=np.nan
    wts[g]=t['size'].sum()
rho_df=pd.DataFrame({'PD_2012_13':pdg,'asset_correlation':pd.Series(rho_g)}); rho_df.round(4).to_csv('m5_portfolio_capital/outputs/pd_and_correlation_by_grade.csv'); print(rho_df.round(4))
rho=float(np.nanmedian(list(rho_g.values()))); print('pooled asset correlation used:',round(rho,4))
# (2) the 2014 book by grade
b=tst.groupby('grade').agg(n=('bad','size'),exposure=('loan_amnt','sum'),avg_ead=('loan_amnt','mean'),actual_dr=('bad','mean')).join(pdg.rename('pd')).reset_index()
realized=float(np.where(tst.bad==1,(tst.loan_amnt-tst.total_rec_prncp-tst.recoveries).clip(lower=0),0).sum())
bal=tst.loan_amnt.sum(); print('2014 book exposure $M',round(bal/1e6,1),'| realized loss $M',round(realized/1e6,2))
rng=np.random.default_rng(7); N=100000
def simulate(rho_,pd_mult=1.0,lgd=LGD,seed=7):
    r=np.random.default_rng(seed); Z=r.standard_normal(N); loss=np.zeros(N)
    for row in b.itertuples():
        p=min(row.pd*pd_mult,0.95); cp=norm.cdf((norm.ppf(p)-np.sqrt(rho_)*Z)/np.sqrt(1-rho_)) if rho_>0 else np.full(N,p)
        defaults=r.binomial(row.n,cp); loss+=defaults*row.avg_ead*lgd*0.80   # 0.80: share of original balance outstanding at default on average (36m amortizing)
    return loss
# exposure-at-default factor check against realized: calibrate on 2012-13 realized loss / (defaults x loan_amnt)
ead_f=((cal.bad==1)*(cal.loan_amnt-cal.total_rec_prncp).clip(lower=0)).sum()/((cal.bad==1)*cal.loan_amnt).sum()
print('realized balance-at-default as share of loan amount (2012-13):',round(ead_f,3))
def simulate(rho_,pd_mult=1.0,lgd=LGD,seed=7):
    r=np.random.default_rng(seed); Z=r.standard_normal(N); loss=np.zeros(N)
    for row in b.itertuples():
        p=min(row.pd*pd_mult,0.95); cp=norm.cdf((norm.ppf(p)-np.sqrt(rho_)*Z)/np.sqrt(1-rho_)) if rho_>0 else np.full(N,p)
        loss+=r.binomial(row.n,cp)*row.avg_ead*ead_f*lgd
    return loss
L=simulate(rho); L0=simulate(0.0)
def stats(x): return {'expected_loss':x.mean(),'VaR_99':np.quantile(x,.99),'VaR_99_9':np.quantile(x,.999),'unexpected_loss_99_9':np.quantile(x,.999)-x.mean(),'capital_pct_of_balance_99_9':(np.quantile(x,.999)-x.mean())/bal*100}
dist=pd.DataFrame({'with_correlation (realistic)':stats(L),'independent_defaults (naive)':stats(L0)}).T; dist.round(2).to_csv('m5_portfolio_capital/outputs/loss_distribution_summary.csv'); print(dist.round(2).to_string())
sens=[]
for r_,lab in [(rho,'estimated from 2012-13 vintages'),(0.01,'0.01'),(0.03,'0.03 (typical retail regulatory range, low end)'),(0.08,'0.08 (mid retail regulatory range)')]:
    x=simulate(r_); sens.append({'asset_correlation':round(r_,4),'label':lab,'expected_loss_$M':x.mean()/1e6,'loss_99_9_$M':np.quantile(x,.999)/1e6,'capital_pct_of_balance_99_9':(np.quantile(x,.999)-x.mean())/bal*100})
pd.DataFrame(sens).round(3).to_csv('m5_portfolio_capital/outputs/correlation_sensitivity.csv',index=False); print(pd.DataFrame(sens).round(2).to_string(index=False))
pct=(L<=realized).mean()*100
print('realized 2014 loss percentile in simulated distribution:',round(pct,1))
pd.Series({'realized_loss_2014':realized,'model_expected_loss':L.mean(),'realized_vs_expected':realized/L.mean(),'realized_percentile_in_simulation':pct,'realized_percentile_independent_model':(L0<=realized).mean()*100}).round(3).to_csv('m5_portfolio_capital/outputs/backtest_vs_realized.csv',header=['value'])
# (4) stress scenarios on the expected loss and tail
sc=[('Base (calibrated on 2012-13)',1.0,LGD),('Mild recession: defaults x1.25',1.25,LGD),('Severe recession: defaults x1.6 and worst-vintage LGD (0.92)',1.6,0.919),('2014 reality check: defaults x1.15',1.15,LGD)]
rows=[]
for nm,m_,l_ in sc:
    x=simulate(rho,m_,l_); rows.append({'scenario':nm,'expected_loss_$M':x.mean()/1e6,'loss_99_9_$M':np.quantile(x,.999)/1e6,'expected_loss_pct_balance':x.mean()/bal*100,'loss_99_9_pct_balance':np.quantile(x,.999)/bal*100})
st=pd.DataFrame(rows); st.round(3).to_csv('m5_portfolio_capital/outputs/stress_scenarios.csv',index=False); print(st.round(2).to_string(index=False))
# (5) pricing: do the interest rates cover expected loss, funding, opex and capital by grade?
g=tst.copy(); g['loss']=np.where(g.bad==1,(g.loan_amnt-g.total_rec_prncp-g.recoveries).clip(lower=0),0.0)
gg=g.groupby('grade').agg(loans=('bad','size'),orig=('loan_amnt','sum'),avg_rate=('int_rate','mean'),interest_and_fees=('total_rec_int','sum'),late=('total_rec_late_fee','sum'),loss=('loss','sum')).reset_index()
cap_by_grade=[]
for row in b.itertuples():
    # grade-level 99.9% capital need as % of balance from a standalone simulation of that grade
    r=np.random.default_rng(11); Z=r.standard_normal(N); cp=norm.cdf((norm.ppf(row.pd)-np.sqrt(rho)*Z)/np.sqrt(1-rho)); x=r.binomial(row.n,cp)*row.avg_ead*ead_f*LGD
    cap_by_grade.append((row.grade,(np.quantile(x,.999)-x.mean())/(row.n*row.avg_ead)))
gg=gg.merge(pd.DataFrame(cap_by_grade,columns=['grade','capital_pct']),on='grade')
gg['revenue_pct']=(gg.interest_and_fees+gg.late)/gg.orig*100; gg['loss_pct']=gg.loss/gg.orig*100
gg['funding_pct']=FUND*3*AVG_BAL*100; gg['opex_pct']=OPEX*100; gg['capital_charge_pct']=gg.capital_pct*COE*3*100*0.5   # capital held on avg half the balance for 3 years
gg['profit_pct_of_orig']=gg.revenue_pct-gg.loss_pct-gg.funding_pct-gg.opex_pct-gg.capital_charge_pct
gg['profit_$M']=gg.profit_pct_of_orig/100*gg.orig/1e6
gg.round(3).to_csv('m5_portfolio_capital/outputs/risk_based_pricing_check_2014.csv',index=False); print(gg[['grade','avg_rate','revenue_pct','loss_pct','funding_pct','opex_pct','capital_charge_pct','profit_pct_of_orig','profit_$M']].round(2).to_string(index=False))
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].hist(L/1e6,bins=120,alpha=.6,label='with correlation',density=True); ax[0].hist(L0/1e6,bins=120,alpha=.6,label='independent (naive)',density=True); ax[0].axvline(realized/1e6,c='k',ls='--',label='realized 2014'); ax[0].set_xlabel('portfolio loss $M'); ax[0].set_title('Simulated one-year loss distribution'); ax[0].legend(fontsize=8)
ax[1].bar(gg.grade,gg['profit_pct_of_orig']); ax[1].axhline(0,c='k',lw=.8); ax[1].set_title('Profit after loss, funding, opex, capital (% of originated, 2014)')
plt.tight_layout(); plt.savefig('m5_portfolio_capital/outputs/portfolio_capital.png',dpi=140)
