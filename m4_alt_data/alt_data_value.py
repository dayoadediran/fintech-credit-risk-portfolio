"""Module 4: What is each data source worth? Bureau, repayment behavior, and prior-loan history.

Business question: "Which data should we pay for or build, and for which applicants does it matter most?"
Data (Home Credit, real): 307k applications, plus 1.7M bureau records, 13.6M installment payments, 1.67M previous applications (about 17M rows joined).
Method: build the same XGBoost model four times, adding one data layer at a time, on the same time-based split, then price the lift.
  S0 application form only (no external scores)  ->  S1 + external credit scores  ->  S2 + bureau tradelines  ->  S3 + our own repayment history and prior-loan decisions
Splits: train/validation = first two application years, test = last year (note: dates in this copy look assigned, so treat the time split as a convenient holdout).
Dollar view uses clearly stated assumptions (below). Amounts are local currency units.
"""
import duckdb, numpy as np, pandas as pd, xgboost as xgb
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
LOSS_RATE=0.60; MARGIN=0.12                     # loss on exposure if bad; lifetime margin on exposure if good
COST={'S1 + external scores':1.0,'S2 + bureau tradelines':2.0,'S3 + own repayment & prior-loan history':0.3}   # assumed cost per applicant of each added layer
c=duckdb.connect()
c.execute("create view app as select * from read_parquet('data/app.parquet')")
c.execute("create view bur as select * from read_parquet('data/bureau.parquet')")
c.execute("create view inst as select * from read_parquet(['data/inst0.parquet','data/inst1.parquet'])")
c.execute("create view prev as select * from read_parquet(['data/prev0.parquet','data/prev1.parquet'])")
bur=c.execute("""select SK_ID_CURR, count(*) b_n, sum((CREDIT_ACTIVE='Active')::int) b_active, sum((CREDIT_ACTIVE='Closed')::int) b_closed,
  sum(coalesce(AMT_CREDIT_SUM_DEBT,0)) b_debt, sum(coalesce(AMT_CREDIT_SUM,0)) b_credit, sum(coalesce(AMT_CREDIT_SUM_OVERDUE,0)) b_overdue,
  max(coalesce(CREDIT_DAY_OVERDUE,0)) b_max_dpd, max(coalesce(AMT_CREDIT_MAX_OVERDUE,0)) b_max_overdue_amt, sum(coalesce(CNT_CREDIT_PROLONG,0)) b_prolong,
  min(DAYS_CREDIT) b_oldest_days, max(DAYS_CREDIT) b_newest_days, sum((DAYS_CREDIT>-365)::int) b_new_12m,
  sum(coalesce(AMT_CREDIT_SUM_DEBT,0))/nullif(sum(coalesce(AMT_CREDIT_SUM,0)),0) b_debt_ratio from bur group by 1""").df()
ins=c.execute("""select SK_ID_CURR, count(*) i_n, count(distinct SK_ID_PREV) i_loans,
  avg((DAYS_ENTRY_PAYMENT-DAYS_INSTALMENT>0)::int) i_late_rate, avg(greatest(DAYS_ENTRY_PAYMENT-DAYS_INSTALMENT,0)) i_avg_days_late,
  max(DAYS_ENTRY_PAYMENT-DAYS_INSTALMENT) i_max_days_late, avg((AMT_PAYMENT<AMT_INSTALMENT*0.99)::int) i_underpay_rate,
  sum(AMT_PAYMENT)/nullif(sum(AMT_INSTALMENT),0) i_paid_ratio,
  avg(case when DAYS_INSTALMENT>-365 then (DAYS_ENTRY_PAYMENT-DAYS_INSTALMENT>0)::int end) i_late_rate_12m from inst group by 1""").df()
prv=c.execute("""select SK_ID_CURR, count(*) p_n, avg((NAME_CONTRACT_STATUS='Approved')::int) p_approved_rate, avg((NAME_CONTRACT_STATUS='Refused')::int) p_refused_rate,
  sum((NAME_CONTRACT_STATUS='Refused')::int) p_refused_n, max(DAYS_DECISION) p_last_decision_days, avg(AMT_CREDIT) p_avg_credit,
  avg(AMT_CREDIT/nullif(AMT_APPLICATION,0)) p_credit_to_applied, avg(CNT_PAYMENT) p_avg_term, avg((NAME_CLIENT_TYPE='Repeater')::int) p_repeater_rate,
  avg((CODE_REJECT_REASON in ('HC','LIMIT','SCOFR'))::int) p_policy_reject from prev group by 1""").df()
print('rows joined: bureau',c.execute("select count(*) from bur").fetchone()[0],'| installments',c.execute("select count(*) from inst").fetchone()[0],'| prior apps',c.execute("select count(*) from prev").fetchone()[0])
app=c.execute("select * from app").df()
app['yr']=pd.to_datetime(app.application_date).dt.year
app['age']=-app.DAYS_BIRTH/365.25; app['emp_yrs']=np.where(app.DAYS_EMPLOYED>0,np.nan,-app.DAYS_EMPLOYED/365.25)
app['credit_to_income']=app.AMT_CREDIT/app.AMT_INCOME_TOTAL; app['annuity_to_income']=app.AMT_ANNUITY/app.AMT_INCOME_TOTAL; app['credit_to_goods']=app.AMT_CREDIT/app.AMT_GOODS_PRICE
app['term_months']=app.AMT_CREDIT/app.AMT_ANNUITY; app['id_pub_yrs']=-app.DAYS_ID_PUBLISH/365.25; app['phone_chg_yrs']=-app.DAYS_LAST_PHONE_CHANGE/365.25
d=app.merge(bur,on='SK_ID_CURR',how='left').merge(ins,on='SK_ID_CURR',how='left').merge(prv,on='SK_ID_CURR',how='left')
d['has_bureau']=d.b_n.notna().astype(int); d['has_prior']=d.p_n.notna().astype(int)
base=['age','emp_yrs','credit_to_income','annuity_to_income','credit_to_goods','term_months','AMT_INCOME_TOTAL','AMT_CREDIT','id_pub_yrs','phone_chg_yrs','CNT_CHILDREN','REGION_POPULATION_RELATIVE','OWN_CAR_AGE','AMT_REQ_CREDIT_BUREAU_YEAR']
catc=['NAME_CONTRACT_TYPE','NAME_INCOME_TYPE','NAME_EDUCATION_TYPE','NAME_FAMILY_STATUS','NAME_HOUSING_TYPE','OCCUPATION_TYPE','ORGANIZATION_TYPE','REGION_RATING_CLIENT_W_CITY']
for cc in catc: d[cc]=d[cc].astype('category')
ext=['EXT_SOURCE_1','EXT_SOURCE_2','EXT_SOURCE_3']; bcols=[c_ for c_ in bur.columns if c_!='SK_ID_CURR']+['has_bureau']
own=[c_ for c_ in list(ins.columns)+list(prv.columns) if c_!='SK_ID_CURR']+['has_prior']
sets={'S0 application form only':base+catc,'S1 + external scores':base+catc+ext,'S2 + bureau tradelines':base+catc+ext+bcols,'S3 + own repayment & prior-loan history':base+catc+ext+bcols+own}
y=d.TARGET.values; trn=(d.yr<=2018).values; val=(d.yr==2019).values; te=(d.yr==2020).values
def ks(yv,p): f,t,_=roc_curve(yv,p); return (t-f).max()
res=[]; scores={}
for nm,cols in sets.items():
    m=xgb.XGBClassifier(n_estimators=700,max_depth=4,learning_rate=.04,subsample=.8,colsample_bytree=.7,min_child_weight=30,reg_lambda=5,tree_method='hist',enable_categorical=True,eval_metric='auc',early_stopping_rounds=40,n_jobs=2,random_state=7)
    m.fit(d.loc[trn,cols],y[trn],eval_set=[(d.loc[val,cols],y[val])],verbose=False); p=m.predict_proba(d[cols])[:,1]; scores[nm]=p
    res.append({'feature_set':nm,'n_features':len(cols),'AUC_test':roc_auc_score(y[te],p[te]),'Gini_test':2*roc_auc_score(y[te],p[te])-1,'KS_test':ks(y[te],p[te])})
    if nm.startswith('S3'): imp=pd.Series(m.get_booster().get_score(importance_type='gain')).sort_values(ascending=False)
r=pd.DataFrame(res); r['Gini_gain_vs_previous']=r.Gini_test.diff(); r.round(4).to_csv('m4_alt_data/outputs/incremental_value.csv',index=False); print(r.round(4).to_string(index=False))
imp.head(12).round(1).to_csv('m4_alt_data/outputs/s3_top_features_gain.csv',header=['gain']); print(imp.head(8).round(1).to_dict())
# coverage and thin-file view
cov=pd.DataFrame({'segment':['Has bureau history','No bureau history','Has prior loans with us','No prior loans with us'],
  'applicants':[d.has_bureau.sum(),(1-d.has_bureau).sum(),d.has_prior.sum(),(1-d.has_prior).sum()],
  'bad_rate':[d.TARGET[d.has_bureau==1].mean(),d.TARGET[d.has_bureau==0].mean(),d.TARGET[d.has_prior==1].mean(),d.TARGET[d.has_prior==0].mean()]})
cov.round(4).to_csv('m4_alt_data/outputs/coverage.csv',index=False); print(cov.round(4).to_string(index=False))
# AUC by segment: does the extra data help the thin-file group more?
rows=[]
for sname,mask in [('Has own repayment history',(d.has_prior==1).values),('No prior history with us (new to us)',(d.has_prior==0).values),('No bureau history',(d.has_bureau==0).values),('Has bureau history',(d.has_bureau==1).values)]:
    mm=te&mask
    rows.append({'segment':sname,'test_applicants':int(mm.sum()),'AUC_S1':roc_auc_score(y[mm],scores['S1 + external scores'][mm]),'AUC_S3':roc_auc_score(y[mm],scores['S3 + own repayment & prior-loan history'][mm])})
sg=pd.DataFrame(rows); sg['AUC_gain']=sg.AUC_S3-sg.AUC_S1; sg.round(4).to_csv('m4_alt_data/outputs/lift_by_segment.csv',index=False); print(sg.round(4).to_string(index=False))
# profit view: approve best 80% by each score; profit per applicant after data cost
expo=d.AMT_CREDIT.values; prof=np.where(y==0,MARGIN*expo,-LOSS_RATE*expo); out=[]
for nm,p in scores.items():
    cut=np.quantile(p[te],0.8); ap=te&(p<=cut)
    gross=prof[ap].sum()/te.sum(); cost=0.0
    for k,v in COST.items():
        if list(sets).index(nm)>=list(COST).index(k)+1: cost+=v
    out.append({'feature_set':nm,'approved_bad_rate':y[ap].mean(),'gross_profit_per_applicant':gross,'assumed_data_cost_per_applicant':cost,'net_profit_per_applicant':gross-cost})
o=pd.DataFrame(out); o['net_gain_vs_previous']=o.net_profit_per_applicant.diff(); o.round(3).to_csv('m4_alt_data/outputs/profit_after_data_cost.csv',index=False); print(o.round(3).to_string(index=False))
fig,ax=plt.subplots(1,2,figsize=(11,4))
ax[0].bar([s.split(' ')[0]+' '+' '.join(s.split(' ')[1:3]) for s in r.feature_set],r.Gini_test); ax[0].set_ylabel('Gini (test)'); ax[0].set_title('Each data layer adds ranking power'); ax[0].tick_params(axis='x',labelsize=7)
ax[1].barh(sg.segment,sg.AUC_gain); ax[1].set_title('AUC gain from own repayment history, by segment'); ax[1].tick_params(axis='y',labelsize=7)
plt.tight_layout(); plt.savefig('m4_alt_data/outputs/alt_data.png',dpi=140)
