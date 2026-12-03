"""Module 2: Lifetime default and expected credit loss (CECL / IFRS 9 style) with competing risks.

Business question: "How much should we reserve today for the losses that are already baked into the book?"
Method: a monthly multi-state hazard model. Each month of a loan's life, a loan can (0) keep paying, (1) default, or (2) pay off early.
        Prepayment matters: loans that leave early never default, so ignoring it overstates losses.
        One gradient-boosted model predicts all three monthly probabilities from loan features + loan age. Chain 36 months together
        to get the lifetime default probability, the expected balance at default, and the expected loss.
Data: Lending Club 36-month loans issued 2012-2014 (all fully seasoned). Train: 2012-2013 originations. Test: 2014 originations.
Timing of default is approximated as the month after the last payment (the data has no monthly delinquency history).
"""
import duckdb, numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
df=duckdb.connect().execute("""select *, coalesce(date_diff('month',issue_dt,last_pymnt_dt),0) m_last
  from read_parquet('data/lc.parquet') where trim(term)='36 months' and issue_dt between date '2012-01-01' and date '2014-12-01'
  and (loan_status='Fully Paid' or loan_status like '%Charged Off' or loan_status='Default') and application_type='Individual'""").df()
df['issue_dt']=pd.to_datetime(df.issue_dt); df['bad']=(df.loan_status!='Fully Paid').astype(int)
df['fico']=(df.fico_range_low+df.fico_range_high)/2; df['emp_length']=df.emp_length.astype(str).str.extract(r'(\d+)').astype(float).fillna(-1)
df['loan_to_income']=df.loan_amnt/df.annual_inc; df['grade_n']=df.grade.map({g:i for i,g in enumerate('ABCDEFG')})
cats=['home_ownership','verification_status','purpose']
num=['loan_amnt','emp_length','annual_inc','dti','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','fico','credit_hist_months','loan_to_income','grade_n','int_rate']
X=pd.concat([df[num],pd.get_dummies(df[cats],dtype=float)],axis=1).reset_index(drop=True); df=df.reset_index(drop=True)
# event timing
T=np.where(df.bad==1, np.minimum(df.m_last+1,36), np.where(df.m_last>=35,36,np.maximum(df.m_last,1))).astype(int)
ev=np.where(df.bad==1,1,np.where(df.m_last>=35,0,2))        # 0 matured/continue, 1 default, 2 prepay
tr=(df.issue_dt<'2014-01-01').values; te=~tr
print('loans:',len(df),'train',tr.sum(),'test',te.sum(),'| default rate train/test',df.bad[tr].mean().round(4),df.bad[te].mean().round(4),'| prepay share',(ev==2).mean().round(3))
# realized LGD on train charge-offs (recoveries as share of exposure at charge-off)
co=df[(df.bad==1)&tr]; ead_co=(co.loan_amnt-co.total_rec_prncp).clip(lower=1)
LGD=1-co.recoveries.sum()/ead_co.sum(); print('realized LGD (train):',round(LGD,3))
# person-period training table (subsample loans for speed)
rng=np.random.default_rng(7); tri=np.where(tr)[0]; tri=rng.choice(tri,size=min(110000,len(tri)),replace=False)
rep=T[tri]; idx=np.repeat(tri,rep); age=np.concatenate([np.arange(1,t+1) for t in rep])
yl=np.zeros(len(idx),dtype=int); last=np.cumsum(rep)-1; yl[last]=ev[tri]
Xt=X.iloc[idx].copy(); Xt['age']=age
print('person-month rows for training:',len(Xt))
m=xgb.XGBClassifier(objective='multi:softprob',num_class=3,n_estimators=300,max_depth=5,learning_rate=.08,subsample=.8,colsample_bytree=.8,min_child_weight=50,reg_lambda=5,
    tree_method='hist',n_jobs=2,random_state=7,eval_metric='mlogloss')
m.fit(Xt,yl,verbose=False)
# predict hazards for every test loan and every month, chain into survival curves
tei=np.where(te)[0]; H=np.zeros((len(tei),36,3),dtype=np.float32)
for a in range(1,37):
    Xa=X.iloc[tei].copy(); Xa['age']=a; H[:,a-1,:]=m.predict_proba(Xa)
S=np.ones(len(tei)); Dm=np.zeros((len(tei),36)); Pm=np.zeros((len(tei),36)); Sm=np.zeros((len(tei),36))
for a in range(36):
    hd,hp=H[:,a,1],H[:,a,2]; Dm[:,a]=S*hd; Pm[:,a]=S*hp; S=S*(1-hd-hp); Sm[:,a]=S
life_pd=Dm.sum(1); pd12=Dm[:,:12].sum(1)
d=df.iloc[tei].copy(); d['life_pd']=life_pd; d['pd12']=pd12
print('test lifetime default: predicted',life_pd.mean().round(4),'actual',d.bad.mean().round(4),'| AUC',round(roc_auc_score(d.bad,life_pd),4))
# amortizing exposure and expected loss
r=d.int_rate.values/1200; P=d.loan_amnt.values; n=36; k=np.arange(0,36)[None,:]
bal=P[:,None]*((1+r[:,None])**n-(1+r[:,None])**k)/((1+r[:,None])**n-1)     # balance before the payment in month k+1
ecl_life=(Dm*bal).sum(1)*LGD; ecl_12=(Dm[:,:12]*bal[:,:12]).sum(1)*LGD
d['ecl_life']=ecl_life; d['ecl_12m']=ecl_12
# realized loss: principal not repaid and not recovered on charged-off loans
d['real_loss']=np.where(d.bad==1,(d.loan_amnt-d.total_rec_prncp-d.recoveries).clip(lower=0),0.0)
byg=d.groupby('grade').agg(loans=('bad','size'),orig_balance=('loan_amnt','sum'),pred_lifetime_PD=('life_pd','mean'),actual_default_rate=('bad','mean'),
    pred_ecl_lifetime=('ecl_life','sum'),realized_loss=('real_loss','sum'),ecl_12m=('ecl_12m','sum')).reset_index()
byg['ecl_pct_of_orig']=byg.pred_ecl_lifetime/byg.orig_balance*100; byg['realized_pct_of_orig']=byg.realized_loss/byg.orig_balance*100
byg['reserve_vs_realized']=byg.pred_ecl_lifetime/byg.realized_loss; byg['ecl_12m_share_of_lifetime']=byg.ecl_12m/byg.pred_ecl_lifetime
byg.round(4).to_csv('m2_lifetime_ecl/outputs/ecl_by_grade_2014_vintage.csv',index=False); print(byg.round(3).to_string(index=False))
tot=dict(predicted_lifetime_ecl=d.ecl_life.sum(),realized_loss=d.real_loss.sum(),ratio=d.ecl_life.sum()/d.real_loss.sum(),twelve_month_ecl=d.ecl_12m.sum(),twelve_month_share_of_lifetime=d.ecl_12m.sum()/d.ecl_life.sum())
pd.Series(tot).round(4).to_csv('m2_lifetime_ecl/outputs/ecl_total_2014.csv',header=['value']); print(tot)
# cumulative default curve: predicted vs actual by month of default
cum_pred=np.cumsum(Dm.mean(0)); act=np.zeros(36)
for t_ in range(1,37): act[t_-1]=((d.bad.values==1)&(T[tei]<=t_)).mean()
pd.DataFrame({'month':np.arange(1,37),'predicted_cum_default':cum_pred,'actual_cum_default':act}).round(4).to_csv('m2_lifetime_ecl/outputs/cumulative_default_curve.csv',index=False)
# stage view (IFRS 9 illustration): split by lifetime-PD tercile
d['stage']=pd.qcut(d.life_pd,[0,.6,.9,1.0],labels=['Stage 1 (low risk: reserve 12m)','Stage 2 (elevated: reserve lifetime)','Stage 2+ (highest 10%: reserve lifetime)'])
stg=d.groupby('stage',observed=True).agg(loans=('bad','size'),avg_lifetime_PD=('life_pd','mean'),actual_default=('bad','mean'),ecl_12m=('ecl_12m','sum'),ecl_life=('ecl_life','sum')).reset_index()
stg.round(4).to_csv('m2_lifetime_ecl/outputs/stage_illustration.csv',index=False)
# what ignoring prepayment would do: lifetime PD if prepay hazard were set to 0
S2=np.ones(len(tei)); D2=0
for a in range(36):
    hd=H[:,a,1]/np.clip(1-H[:,a,2],1e-6,None); D2=D2+S2*hd; S2=S2*(1-hd)
pd.Series({'lifetime_PD_with_prepay_competing_risk':life_pd.mean(),'lifetime_PD_ignoring_prepayment':D2.mean(),'actual':d.bad.mean()}).round(4).to_csv('m2_lifetime_ecl/outputs/prepayment_effect.csv',header=['value'])
print('ignoring prepayment would give',round(float(D2.mean()),4))
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].plot(np.arange(1,37),cum_pred*100,label='predicted'); ax[0].plot(np.arange(1,37),act*100,'--',label='actual'); ax[0].set_title('Cumulative default by loan age, 2014 vintage (%)'); ax[0].set_xlabel('months since origination'); ax[0].legend()
x=np.arange(len(byg)); ax[1].bar(x-.2,byg.ecl_pct_of_orig,.4,label='predicted lifetime ECL'); ax[1].bar(x+.2,byg.realized_pct_of_orig,.4,label='realized loss'); ax[1].set_xticks(x); ax[1].set_xticklabels(byg.grade); ax[1].set_title('Loss as % of original balance, by grade'); ax[1].legend()
plt.tight_layout(); plt.savefig('m2_lifetime_ecl/outputs/lifetime_ecl.png',dpi=140)
