"""Module 3: Loss given default (LGD) with a two-stage (hurdle) model.

Business question: "When a loan defaults, how much do we actually lose after collections?"
Why it is hard: recovery can be lumpy (some defaults recover nothing, some a lot), so a two-stage model asks first "will we recover anything?" then "how much?".
What the data showed: on unsecured consumer loans recovery is almost flat (about 11% of the balance, 18% recover nothing), so simple beats complex.
Data: Lending Club charged-off loans issued 2012-2014 (old enough that most recoveries have come in). Train: 2012-2013. Test: 2014.
Timing facts available at charge-off are allowed as features (balance at default, months on book). Nothing from after charge-off is used.
Recovery rate = (recoveries - collection fees) / balance at charge-off, capped to 0..1. LGD = 1 - recovery rate.
"""
import duckdb, numpy as np, pandas as pd, xgboost as xgb
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score, mean_squared_error, r2_score
from scipy.stats import spearmanr
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
df=duckdb.connect().execute("""select *, coalesce(date_diff('month',issue_dt,last_pymnt_dt),0) mob_at_default
  from read_parquet('data/lc.parquet') where (loan_status like '%Charged Off' or loan_status='Default') and issue_dt between date '2012-01-01' and date '2014-12-01'
  and application_type='Individual'""").df()
df['issue_dt']=pd.to_datetime(df.issue_dt)
df['ead']=(df.loan_amnt-df.total_rec_prncp).clip(lower=1)
df=df[df.ead>=100].copy()
df['net_rec']=(df.recoveries-df.collection_recovery_fee.fillna(0)).clip(lower=0)
df['rr']=(df.net_rec/df.ead).clip(0,1); df['lgd']=1-df.rr; df['any_rec']=(df.rr>0).astype(int)
df['fico']=(df.fico_range_low+df.fico_range_high)/2; df['emp_length']=df.emp_length.astype(str).str.extract(r'(\d+)').astype(float).fillna(-1)
df['term']=df.term.astype(str).str.extract(r'(\d+)').astype(float); df['ead_ratio']=df.ead/df.loan_amnt; df['loan_to_income']=df.loan_amnt/df.annual_inc
df['grade_n']=df.grade.map({g:i for i,g in enumerate('ABCDEFG')})
num=['loan_amnt','term','int_rate','emp_length','annual_inc','dti','fico','revol_util','revol_bal','credit_hist_months','loan_to_income','grade_n','mob_at_default','ead','ead_ratio','inq_last_6mths','open_acc','total_acc','mort_acc']
X=pd.concat([df[num],pd.get_dummies(df[['home_ownership','verification_status','purpose']],dtype=float)],axis=1)
tr=(df.issue_dt<'2014-01-01').values; te=~tr; y=df.rr.values; yb=df.any_rec.values
print('charged-off loans',len(df),'train/test',tr.sum(),te.sum(),'| share with zero recovery',round(1-yb.mean(),3),'| mean LGD',round(df.lgd.mean(),3),'| EAD-weighted LGD',round(1-(df.net_rec.sum()/df.ead.sum()),3))
pd.Series(df.rr).describe(percentiles=[.25,.5,.75,.9]).round(3).to_csv('m3_lgd/outputs/recovery_rate_distribution.csv',header=['recovery_rate'])
def gb(**k): return xgb.XGBRegressor(n_estimators=400,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=30,reg_lambda=5,tree_method='hist',n_jobs=2,random_state=7,**k)
# A) naive benchmark: average recovery rate by grade
bench=df[tr].groupby('grade').rr.mean(); pA=df.grade.map(bench).fillna(df[tr].rr.mean()).values
# B) linear regression
Xf=X.fillna(X[tr].median()); lin=LinearRegression().fit(Xf[tr],y[tr]); pB=np.clip(lin.predict(Xf),0,1)
# C) single GBM on recovery rate
mC=gb(objective='reg:squarederror').fit(X[tr],y[tr]); pC=np.clip(mC.predict(X),0,1)
# D) two-stage hurdle: P(any recovery) x E[rate | recovery>0]
clf=xgb.XGBClassifier(n_estimators=400,max_depth=4,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=30,reg_lambda=5,tree_method='hist',n_jobs=2,random_state=7).fit(X[tr],yb[tr])
pos=tr&(yb==1); reg=gb(objective='reg:squarederror').fit(X[pos],y[pos])
p_any=clf.predict_proba(X)[:,1]; pD=np.clip(p_any*np.clip(reg.predict(X),0,1),0,1)
w=df.ead.values
def row(name,p): return {'model':name,'RMSE':np.sqrt(mean_squared_error(y[te],p[te])),'R2':r2_score(y[te],p[te]),'rank_corr':spearmanr(y[te],p[te])[0],
   'avg_pred_LGD':1-np.average(p[te],weights=w[te]),'actual_LGD_EAD_weighted':1-np.average(y[te],weights=w[te])}
res=pd.DataFrame([row('A Grade average',pA),row('B Linear regression',pB),row('C Single gradient boosting',pC),row('D Two-stage (hurdle)',pD)])
res.round(4).to_csv('m3_lgd/outputs/model_comparison.csv',index=False); print(res.round(4).to_string(index=False))
print('stage-1 AUC (any recovery):',round(roc_auc_score(yb[te],p_any[te]),4))
# calibration by predicted-LGD decile for the champion
q=pd.qcut(pD[te],10,duplicates='drop',labels=False)
cal=pd.DataFrame({'d':q,'pred_lgd':1-pD[te],'act_lgd':1-y[te],'ead':w[te]}).groupby('d').apply(lambda g: pd.Series({'loans':len(g),'predicted_LGD':1-np.average(1-g.pred_lgd,weights=g.ead),'actual_LGD':1-np.average(1-g.act_lgd,weights=g.ead)})).reset_index()
cal.round(4).to_csv('m3_lgd/outputs/calibration_by_decile.csv',index=False); print(cal.round(3).to_string(index=False))
# segment LGD table for business audience (all charged-off, EAD weighted)
seg=[]
for col in ['grade','purpose','verification_status']:
    g=df.groupby(col).apply(lambda t: pd.Series({'defaults':len(t),'avg_LGD':1-t.net_rec.sum()/t.ead.sum(),'share_zero_recovery':1-t.any_rec.mean()})).reset_index().rename(columns={col:'segment'}); g.insert(0,'dimension',col); seg.append(g[g.defaults>=500])
pd.concat(seg).round(3).to_csv('m3_lgd/outputs/lgd_by_segment.csv',index=False)
# downturn / stressed LGD: LGD by origination quarter. The worst quarter is a transparent, explainable downturn add-on.
vq=df.assign(q=df.issue_dt.dt.to_period('Q').astype(str)).groupby('q').apply(lambda t: pd.Series({'defaults':len(t),'LGD':1-t.net_rec.sum()/t.ead.sum()})).reset_index()
vq.round(4).to_csv('m3_lgd/outputs/lgd_by_vintage_quarter.csv',index=False)
down=pd.DataFrame([{'view':'Average LGD, all vintages (EAD-weighted)','LGD':1-df.net_rec.sum()/df.ead.sum()},
   {'view':'Best vintage quarter','LGD':vq.LGD.min()},{'view':'Worst vintage quarter (downturn add-on)','LGD':vq.LGD.max()}])
down.round(4).to_csv('m3_lgd/outputs/downturn_lgd.csv',index=False); print(down.round(3).to_string(index=False)); print(vq.round(3).to_string(index=False))
# $ impact of better LGD on the test book
imp=pd.DataFrame([{'method':'Flat portfolio average','loss_abs_error_$M':np.abs((1-np.average(y[tr],weights=w[tr]))*w[te]-(1-y[te])*w[te]).sum()/1e6},
   {'method':'Grade average','loss_abs_error_$M':np.abs((1-pA[te])*w[te]-(1-y[te])*w[te]).sum()/1e6},{'method':'Two-stage model','loss_abs_error_$M':np.abs((1-pD[te])*w[te]-(1-y[te])*w[te]).sum()/1e6}])
imp.round(2).to_csv('m3_lgd/outputs/loan_level_loss_error.csv',index=False); print(imp.round(2).to_string(index=False))
pd.Series(clf.get_booster().get_score(importance_type='gain')).sort_values(ascending=False).head(10).round(1).to_csv('m3_lgd/outputs/stage1_top_drivers.csv',header=['gain'])
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].hist(df.rr,bins=40); ax[0].set_title('Recovery rate on defaulted loans: clustered near 11%, 18% recover nothing'); ax[0].set_xlabel('recovery rate')
ax[1].plot([0,1],[0,1],'k--',lw=.8); ax[1].plot(cal.predicted_LGD,cal.actual_LGD,'o-'); ax[1].set_title('LGD calibration by decile (test)'); ax[1].set_xlabel('predicted LGD'); ax[1].set_ylabel('actual LGD')
plt.tight_layout(); plt.savefig('m3_lgd/outputs/lgd.png',dpi=140)
