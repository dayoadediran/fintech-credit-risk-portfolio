"""Module 1: Probability of default (PD) for a consumer lending book.

Question the business asks: "Who will fail to repay within 3 years, and can we explain every decision?"
Data: Lending Club, loans issued 2012-01 to 2015-09 (all seasoned >= 36 months). Target = charged off with last payment within 36 months of issue.
Important design choices:
  * The lender's own price (interest rate, grade, installment) is NOT a feature. Pricing is an output of risk, using it would be circular.
  * Time-based split by origination date: train 2012-01..2014-06, validate 2014-07..2014-12, test 2015-01..2015-09.
Models: A) logistic regression (simple benchmark), B) XGBoost, C) XGBoost with monotonic constraints (business-sensible direction enforced),
        then isotonic calibration, SHAP reason codes, stability (PSI/CSI), and a swap-set comparison vs the lender's own grade.
"""
import duckdb, numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
df=duckdb.connect().execute("""select *, (loan_status like '%Charged Off' or loan_status='Default')
   and coalesce(date_diff('month',issue_dt,last_pymnt_dt),0)<=36 as bad36
   from read_parquet('data/lc.parquet') where issue_dt between date '2012-01-01' and date '2015-09-01' and application_type='Individual'""").df()
df['bad']=df.bad36.astype(int); df['issue_dt']=pd.to_datetime(df.issue_dt)
df['term']=df.term.astype(str).str.extract(r'(\d+)').astype(float)
df['emp_length']=df.emp_length.astype(str).str.extract(r'(\d+)').astype(float).fillna(-1)
df['fico']=(df.fico_range_low+df.fico_range_high)/2
df['loan_to_income']=df.loan_amnt/df.annual_inc
df['grade_n']=df.grade.map({g:i for i,g in enumerate('ABCDEFG')})
cats=['home_ownership','verification_status','purpose','initial_list_status']
num=['loan_amnt','term','emp_length','annual_inc','dti','delinq_2yrs','inq_last_6mths','open_acc','pub_rec','revol_bal','revol_util','total_acc','fico',
     'credit_hist_months','loan_to_income','mort_acc','pub_rec_bankruptcies','bc_util','mths_since_last_delinq']
X=pd.concat([df[num],pd.get_dummies(df[cats],dtype=float)],axis=1)
y=df.bad.values; yr=df.issue_dt
tr=(yr<'2014-07-01').values; va=((yr>='2014-07-01')&(yr<'2015-01-01')).values; te=(yr>='2015-01-01').values
print('population',len(df),'| train/val/test',tr.sum(),va.sum(),te.sum(),'| bad rate',y[tr].mean().round(4),y[va].mean().round(4),y[te].mean().round(4))
# monotonic directions: +1 higher value => higher PD, -1 => lower PD, 0 free
mono={'loan_amnt':1,'term':1,'annual_inc':-1,'dti':1,'delinq_2yrs':1,'inq_last_6mths':1,'pub_rec':1,'revol_util':1,'fico':-1,'loan_to_income':1,'pub_rec_bankruptcies':1,'bc_util':1,'credit_hist_months':-1}
mc=tuple(mono.get(c,0) for c in X.columns)
spw=1.0  # keep probabilities honest; calibrate afterwards instead of reweighting
def fit(mono_on):
    m=xgb.XGBClassifier(n_estimators=900,max_depth=5,learning_rate=.04,subsample=.8,colsample_bytree=.8,min_child_weight=100,reg_lambda=10,
        tree_method='hist',monotone_constraints=mc if mono_on else None,eval_metric='auc',early_stopping_rounds=50,n_jobs=2,random_state=7)
    m.fit(X[tr],y[tr],eval_set=[(X[va],y[va])],verbose=False); return m
mb=fit(False); mc_=fit(True)
# D) overlay: same monotonic model, plus the lender's own price signal (grade, rate) to test whether our features ADD information on top of the incumbent
X2=X.copy(); X2['grade_n']=df.grade_n.values; X2['int_rate']=df.int_rate.values
mc2=tuple(list(mc)+[1,1])
md=xgb.XGBClassifier(n_estimators=900,max_depth=5,learning_rate=.04,subsample=.8,colsample_bytree=.8,min_child_weight=100,reg_lambda=10,tree_method='hist',monotone_constraints=mc2,eval_metric='auc',early_stopping_rounds=50,n_jobs=2,random_state=7)
md.fit(X2[tr],y[tr],eval_set=[(X2[va],y[va])],verbose=False)
sc=StandardScaler().fit(X[tr].fillna(X[tr].median())); Xl=sc.transform(X.fillna(X[tr].median()))
lr=LogisticRegression(C=0.3,max_iter=400).fit(Xl[tr],y[tr])
raw={'A Logistic regression':lr.predict_proba(Xl)[:,1],'B XGBoost (free)':mb.predict_proba(X)[:,1],'C XGBoost (monotonic)':mc_.predict_proba(X)[:,1],'D Overlay: monotonic XGBoost + lender price':md.predict_proba(X2)[:,1]}
# isotonic calibration fitted on validation only
cal={}; 
for k,p in raw.items():
    iso=IsotonicRegression(out_of_bounds='clip').fit(p[va],y[va]); cal[k]=iso.predict(p)
bench=df.grade_n.values+df.int_rate.values/100.0   # lender's incumbent ordering (grade then rate)
def ks(yv,p): f,t,_=roc_curve(yv,p); return (t-f).max()
def ece(yv,p,n=10):
    q=pd.qcut(p,n,duplicates='drop',labels=False); g=pd.DataFrame({'q':q,'p':p,'y':yv}).groupby('q').agg(p=('p','mean'),y=('y','mean'),n=('y','size'))
    return float((g.n*(g.p-g.y).abs()).sum()/g.n.sum())
rows=[]
for k in raw:
    rows.append({'model':k,'AUC_test':roc_auc_score(y[te],raw[k][te]),'Gini_test':2*roc_auc_score(y[te],raw[k][te])-1,'KS_test':ks(y[te],raw[k][te]),
        'AUC_train':roc_auc_score(y[tr],raw[k][tr]),'Brier_calibrated':brier_score_loss(y[te],cal[k][te]),'calibration_error_ECE':ece(y[te],cal[k][te]),
        'pred_vs_actual_bad_rate':cal[k][te].mean()/y[te].mean()})
rows.append({'model':"Lender's own grade+rate (incumbent, uses price)",'AUC_test':roc_auc_score(y[te],bench[te]),'Gini_test':2*roc_auc_score(y[te],bench[te])-1,'KS_test':ks(y[te],bench[te])})
res=pd.DataFrame(rows); res.round(4).to_csv('m1_pd_model/outputs/model_comparison.csv',index=False); print(res.round(4).to_string(index=False))
pc=cal['C XGBoost (monotonic)']
# ---- calibration table (champion) ----
q=pd.qcut(pc[te],10,duplicates='drop',labels=False)
ct=pd.DataFrame({'decile':q,'predicted':pc[te],'actual':y[te]}).groupby('decile').agg(loans=('actual','size'),predicted=('predicted','mean'),actual=('actual','mean')).reset_index()
ct.round(4).to_csv('m1_pd_model/outputs/calibration_by_decile.csv',index=False); print(ct.round(4).to_string(index=False))
# ---- monotonic sanity table: average predicted PD by FICO band and DTI band ----
chk=pd.DataFrame({'fico':pd.cut(df.fico[te],[0,660,690,720,750,900]),'dti':pd.cut(df.dti[te],[-1,10,20,30,1000]),'pd':pc[te]})
chk.groupby('fico',observed=True).pd.mean().round(4).to_csv('m1_pd_model/outputs/pd_by_fico_band.csv'); chk.groupby('dti',observed=True).pd.mean().round(4).to_csv('m1_pd_model/outputs/pd_by_dti_band.csv')
# ---- SHAP (native) : global importance + reason codes ----
Xs=X[te].sample(60000,random_state=7)
contrib=mc_.get_booster().predict(xgb.DMatrix(Xs),pred_contribs=True)[:,:-1]
imp=pd.Series(np.abs(contrib).mean(0),index=X.columns).sort_values(ascending=False); imp.round(4).head(15).to_csv('m1_pd_model/outputs/shap_importance_top15.csv',header=['mean_abs_shap'])
readable={'fico':'Credit score','dti':'Debt-to-income','revol_util':'Revolving utilization','annual_inc':'Annual income','loan_amnt':'Loan amount','term':'Loan term','inq_last_6mths':'Recent credit inquiries','loan_to_income':'Loan size vs income','emp_length':'Employment length','credit_hist_months':'Length of credit history','revol_bal':'Revolving balance','open_acc':'Number of open accounts','total_acc':'Total accounts','mort_acc':'Mortgage accounts','bc_util':'Card utilization','delinq_2yrs':'Recent delinquencies','pub_rec':'Public records'}
pr=cal['C XGBoost (monotonic)'][te]; idx=np.argsort(-pr)[[100,5000,30000]]
Xte=X[te]; ctr=mc_.get_booster().predict(xgb.DMatrix(Xte.iloc[idx]),pred_contribs=True)[:,:-1]
rc=[]
for i,row in enumerate(ctr):
    top=pd.Series(row,index=X.columns).sort_values(ascending=False).head(3)
    rc.append({'predicted_PD':round(float(pr[idx[i]]),3),'top_reasons_raising_risk':'; '.join(readable.get(k,k) for k in top.index)})
pd.DataFrame(rc).to_csv('m1_pd_model/outputs/reason_code_examples.csv',index=False)
# ---- stability: AUC by quarter, PSI of score by year ----
d=pd.DataFrame({'q':yr.dt.to_period('Q').astype(str),'p':pc,'y':y}); d=d[tr|va|te]
stab=d.groupby('q').apply(lambda g: pd.Series({'loans':len(g),'bad_rate':g.y.mean(),'AUC':roc_auc_score(g.y,g.p) if g.y.nunique()>1 else np.nan}))
stab.round(4).to_csv('m1_pd_model/outputs/auc_by_quarter.csv')
def psi(a,b,n=10):
    qq=np.quantile(a,np.linspace(0,1,n+1)); qq[0],qq[-1]=-np.inf,np.inf; pa=np.clip(np.histogram(a,qq)[0]/len(a),1e-4,None); pb=np.clip(np.histogram(b,qq)[0]/len(b),1e-4,None); return float(((pb-pa)*np.log(pb/pa)).sum())
csi={'score (PD)':psi(raw['C XGBoost (monotonic)'][tr],raw['C XGBoost (monotonic)'][te])}
for f in ['fico','dti','annual_inc','revol_util','loan_amnt','loan_to_income']: csi[f]=psi(X.loc[tr,f].dropna().values,X.loc[te,f].dropna().values)
pd.Series(csi).round(4).to_csv('m1_pd_model/outputs/psi_train_vs_test.csv',header=['PSI']); print('PSI',pd.Series(csi).round(3).to_dict())
# ---- swap-set vs incumbent at equal approval rate (70%) ----
pd_overlay=cal['D Overlay: monotonic XGBoost + lender price']; rate=0.70; ov_ok=pd_overlay[te]<=np.quantile(pd_overlay[te],rate); new_ok=pc[te]<=np.quantile(pc[te],rate); old_ok=bench[te]<=np.quantile(bench[te],rate); yt=y[te]
sw=pd.DataFrame([{'group':'Approved by both','loans':int((new_ok&old_ok).sum()),'bad_rate':yt[new_ok&old_ok].mean()},
  {'group':'Swap-in: new model approves, incumbent declines','loans':int((new_ok&~old_ok).sum()),'bad_rate':yt[new_ok&~old_ok].mean()},
  {'group':'Swap-out: incumbent approves, new model declines','loans':int((~new_ok&old_ok).sum()),'bad_rate':yt[~new_ok&old_ok].mean()},
  {'group':'Declined by both','loans':int((~new_ok&~old_ok).sum()),'bad_rate':yt[~new_ok&~old_ok].mean()},
  {'group':'Overlay model D: all approved (same 70% approval)','loans':int(ov_ok.sum()),'bad_rate':yt[ov_ok].mean()},
  {'group':'ALL approved - new model','loans':int(new_ok.sum()),'bad_rate':yt[new_ok].mean()},{'group':'ALL approved - incumbent','loans':int(old_ok.sum()),'bad_rate':yt[old_ok].mean()}])
sw.round(4).to_csv('m1_pd_model/outputs/swap_set_70pct_approval.csv',index=False); print(sw.round(4).to_string(index=False))
# ---- segment parity screen (no protected attributes exist in this data; screen on available segments) ----
seg=pd.DataFrame({'income_band':pd.qcut(df.annual_inc[te],4,labels=['Q1 lowest','Q2','Q3','Q4 highest']),'new_ok':new_ok,'old_ok':old_ok,'bad':yt})
pt=seg.groupby('income_band',observed=True).agg(applicants=('bad','size'),approval_rate_new=('new_ok','mean'),approval_rate_incumbent=('old_ok','mean'),bad_rate=('bad','mean')); pt.round(4).to_csv('m1_pd_model/outputs/segment_screen_income.csv'); print(pt.round(3))
# ---- chart ----
fig,ax=plt.subplots(1,3,figsize=(15,4))
ax[0].plot([0,25],[0,25],'k--',lw=.8); ax[0].plot(ct.predicted*100,ct.actual*100,'o-'); ax[0].set_title('Calibration (test): predicted vs actual bad %'); ax[0].set_xlabel('predicted'); ax[0].set_ylabel('actual')
imp.head(10)[::-1].plot.barh(ax=ax[1]); ax[1].set_title('What drives the score (mean |SHAP|)')
ax[2].bar(sw.group[:4].str.replace(': ',':\n'),sw.bad_rate[:4]*100); ax[2].tick_params(axis='x',labelsize=6); ax[2].set_title('Bad rate in each swap-set group (%)')
plt.tight_layout(); plt.savefig('m1_pd_model/outputs/pd_model.png',dpi=140)
