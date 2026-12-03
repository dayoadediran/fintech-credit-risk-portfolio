# Fintech Credit Risk Portfolio

_Python | SQL | XGBoost | Survival and hazard models | Monte Carlo | MIT license_

Five projects covering the main questions a consumer-lending fintech asks about credit risk: who to approve, how much to reserve, how much we lose when borrowers default, which data is worth paying for, and how much capital protects us in a bad year. Each project uses real public data in the millions of rows and an advanced method, and each is explained at three levels so you can read as deep as you need.

**How to read this:** every project has a *30-second version* (anyone), a *what it means for the business* section (product, finance, risk leaders), and a *how it works* section (analysts and modelers). Code, tables and charts are in each folder.

**Honesty note:** this is a personal portfolio on public data. Costs, margins and funding rates are my own labeled assumptions, so trust the comparisons and tradeoffs more than absolute dollar figures. Two of the five projects ended with "the simple approach wins", and I kept those results in because that is a real finding.

| # | Project | Question | Method | Data (real) |
|---|---|---|---|---|
| 1 | `m1_pd_model` | Who will not repay? | Monotonic gradient boosting, isotonic calibration (mapping raw scores to real default rates), SHAP reason codes, swap-set analysis | Lending Club, 714k loans (from a 2.26M-loan book) |
| 2 | `m2_lifetime_ecl` | How much to reserve today? | Multi-state monthly hazard model with competing risks (default vs early payoff), CECL and IFRS 9 views | 306k loans, 2.8M loan-months to train |
| 3 | `m3_lgd` | How much do we lose when a loan defaults? | Two-stage hurdle model (predicting whether any recovery happens, then how much) vs simple benchmarks, vintage downturn LGD | 71k charged-off loans |
| 4 | `m4_alt_data` | Which data is worth paying for? | Incremental model value by data layer, thin-file analysis, profit after data cost | Home Credit: 307k applications plus 17M rows of bureau, repayment and prior-loan data |
| 5 | `m5_portfolio_capital` | How bad can a bad year get, and are we paid for the risk? | Single-factor Vasicek Monte Carlo (one shared economy shock shifting all defaults together), stress tests, risk-based pricing check | 162k-loan, $2.0B book |

## Headline charts

<p align="center"><img src="m1_pd_model/outputs/pd_model.png" alt="Probability of default: calibration, drivers, swap-set" width="760"></p>
<p align="center"><img src="m2_lifetime_ecl/outputs/lifetime_ecl.png" alt="Lifetime default and expected credit loss" width="760"></p>
<p align="center"><img src="m3_lgd/outputs/lgd.png" alt="Loss given default" width="760"></p>
<p align="center"><img src="m4_alt_data/outputs/alt_data.png" alt="Value of each data layer" width="760"></p>
<p align="center"><img src="m5_portfolio_capital/outputs/portfolio_capital.png" alt="Portfolio loss distribution and pricing" width="760"></p>


---
## 1. Probability of default (who will not repay)
**30-second version.** I built a score that predicts which borrowers will default within 3 years, using only what an applicant tells us, with every rule pointing the way a risk manager expects (higher debt, higher risk). On its own it did not beat the lender's existing grade. Added on top of that grade, it did.

**What it means for the business.**
- Application data alone ranks risk reasonably (Gini 0.35). The lender's own grade and rate score slightly higher (0.37), which makes sense because the grade used richer information, including credit bureau data that is not in the public file.
- Combined with the grade, the model reaches Gini **0.39**. At the same 70% approval rate, the combined model approves a book with a **12.1%** bad rate versus **12.7%** for the existing grade. Small, but real, and it comes from loans the old grade misjudged.
- The swap-set tells the story in one table: loans the new model would approve and the old grade would decline had a 23.5% bad rate; loans it would decline and the old grade would approve had 21.8%. On application data alone, the two swap groups are about equal, so no free lunch there.
- Fairness screen: the application-only model approves 55% of the lowest-income quartile versus 66% under the existing grade, and 89% of the highest quartile versus 78%. That is a disparity to review before launch. The data has no protected attributes, so this is a screen, not a fair-lending test.
- Scores drift: accuracy slipped from AUC 0.70 (early 2012 loans) to about 0.67 (2015 loans) as default rates rose from 15% to 17.5%. Predicted rates ran about 6% below actual on the test set, so the model needs periodic recalibration.

**How it works.** Target: charged off within 36 months of issue, on loans issued 2012-01 to 2015-09 (all seasoned). Time-based split (train 2012 to mid-2014, validate late 2014, test 2015). The lender's price (grade, rate, installment) is excluded as a feature because pricing is an output of risk. Four models: logistic regression, free XGBoost, XGBoost with monotonic constraints (a rule forcing higher debt to mean higher risk, losing only about 0.005 Gini versus unconstrained), and an overlay model that adds the lender's price. **Isotonic calibration** (a step-function adjustment that maps raw scores onto actual default percentages) is fitted on validation data. SHAP contributions give per-applicant reason codes. PSI (Population Stability Index, drift under 0.10 = stable) is 0.01 for the score and under 0.06 for the main inputs.

---
## 2. Lifetime default and expected credit loss (how much to reserve)
**30-second version.** Accounting rules (CECL in the US, IFRS 9 elsewhere) ask lenders to book today the losses expected over a loan's whole life. I built a model that predicts, month by month, whether a loan keeps paying, defaults, or pays off early, and chains those months together.

**What it means for the business.**
- Early payoff matters a lot: 53% of these loans were repaid early. A model that ignores it would put lifetime default at 17.6% versus the 13.7% that actually occurred. Accounting for payoff brought the estimate to 12.3%.
- The model ranked risk well (AUC 0.68) but **under-reserved**: predicted lifetime loss was $116.9M versus $133.4M realized (88%), and the shortfall showed up in every grade (83% to 97%). The cause is the same drift as project 1: 2014 loans defaulted more than the 2012-2013 loans the model learned from. The practical rule is to refresh the model on the latest vintage and add a management buffer.
- A 12-month reserve (IFRS 9 stage 1) covers only about 46% of the lifetime reserve ($53.3M of $116.9M), which shows why moving a loan between stages can double its reserve.

**How it works.** For each loan-month a single multi-class gradient-boosted model outputs the probabilities of continue, default and prepay, using origination features plus loan age. I train on a 110k-loan sample (2.8M loan-months) from 2012-2013 originations and test on all 162,570 loans from 2014. Survival chaining gives lifetime PD by loan; balance comes from the amortization schedule; LGD is the realized 2012-2013 average (0.88). Default timing is approximated as the month after the last payment because the file has no monthly delinquency history.

---
## 3. Loss given default (how much we lose when a loan defaults)
**30-second version.** When a loan defaults, lenders recover only some of the money. I tested whether a more sophisticated model could predict recoveries better than a simple average. It could not, and that is useful to know.

**What it means for the business.**
- Recoveries on these unsecured loans average only **11%** of the balance; 18% of defaults recover nothing. Loss given default is about **89%**.
- Four approaches (grade average, linear regression, gradient boosting, two-stage hurdle) all scored an R-squared of about zero on the test set. Loan-level dollar error was $30.3M for a flat average and $31.7M for the two-stage model. Complexity did not pay.
- Recommendation: use one portfolio LGD with a downturn add-on, and spend effort on the collections process, not on a more complicated LGD model. The worst origination quarter had LGD of **91.9%** versus the 88.9% average, which is a transparent downturn assumption.

**How it works.** Recovery rate = (recoveries minus collection fees) divided by balance at charge-off. Features are limited to what is known at charge-off. Models: grade average, linear regression, single XGBoost, and a hurdle model (probability of any recovery, then the size of the recovery given some). Stage-1 AUC for "any recovery" was only 0.58. Train 2012-2013 originations, test 2014. Note that recoveries keep arriving for years, so I used older vintages only.

---
## 4. What is each data source worth?
**30-second version.** Data costs money. I added one layer at a time to the same model and measured how much better it got: application form, then external credit scores, then bureau tradelines, then the lender's own repayment history on earlier loans.

**What it means for the business.**
- Ranking power (Gini) rose from 0.40 to 0.52 with external scores (the biggest jump), to 0.53 with bureau tradelines (small), and to **0.55** with the lender's own repayment and prior-loan history.
- Own history is worth about **twice** the bureau tradelines (+0.019 vs +0.010 Gini) and costs less to use, because the lender already owns it.
- It helps most where other data is thin: applicants with no bureau history gained +0.023 AUC from own history, versus +0.013 for applicants who have bureau files. 14% of applicants had no bureau history, and they default more often (10.1% vs 7.7%).
- Under my assumed data costs, each layer paid for itself; the bureau layer barely did.

**How it works.** About 17M rows joined to 307k applications: 1.7M bureau records, 13.6M installment payments, 1.67M previous applications. Features include share of late payments, average days late, underpayment rate, number of refusals, bureau debt ratio and overdue amounts. Same XGBoost settings for every layer, trained on the first two years and tested on the last. The dates in this copy of the data appear to be assigned, so I treat the split as a convenient holdout, not proof of stability.

---
## 5. Portfolio loss, capital and pricing (how bad can a bad year get)
**30-second version.** I simulated 100,000 possible years for a $2.0B loan book. The key idea is that borrowers tend to struggle together in a bad economy, so losses cluster. Ignoring that makes the risk look 17 times smaller than it is.

**What it means for the business.**
- Expected loss is **$131.8M (6.4%)**, and the realized 2014 loss was $133.4M, right in the middle (56th percentile) of the simulated range.
- The capital needed to cover a 1-in-1,000 year is **2.3%** of the book with correlation, versus **0.13%** if borrowers are assumed independent. The correlation I estimated from the vintages is tiny (0.004) and still matters that much. Regulatory-style correlations of 0.03 and 0.08 push the capital need to 6.9% and 12.9%, which is why this assumption deserves a debate and not a default.
- Stress tests: a mild recession (defaults 25% higher) moves expected loss to $164.8M (8.1% of balance); a severe one (defaults 60% higher and worst-vintage LGD) moves it to **$217.1M (10.6%)**, with a 1-in-1,000 loss of $279M (13.6%).
- Pricing check, after assumed funding, operating and capital costs: the book earned about **$11.9M (0.6% of originations)**, with grades B and C carrying the profit. Grade A and grade E were slightly negative under these assumptions, so those are the first rates to review. Grades F and G are too small (2,000 and 180 loans) to read much into.

**How it works.** Default probability by grade comes from 2012-2013 originations. Asset correlation is backed out from how much default rates vary across vintage quarters (method of moments, solved against the **Vasicek** single-factor variance formula), after removing sampling noise. Losses are simulated with a **one-factor Gaussian copula** (a shared-shock model where each simulated year draws one common "economy" factor that pushes every loan grade's default probability up or down together). Exposure at default (58% of the loan amount) and LGD (0.89) come from the 2012-2013 charge-offs. Pricing uses collected interest and fees, realized losses, an assumed 4% funding cost, 2% operating cost, a 12% cost of equity on simulated capital.

---
## What ties these together
1. **Drift is the default.** Every model trained on older loans under-predicted newer ones. Plan for recalibration and keep a buffer.
2. **Simple can win.** The LGD model and the application-only PD model show that extra complexity needs to prove itself in dollars.
3. **Own data first.** The lender's own repayment history beat paid bureau tradelines.
4. **Correlation is the hidden risk.** Capital needs depend more on how borrowers move together than on the average default rate.
5. **Explain it.** Monotonic constraints, reason codes, swap-set tables and a fairness screen make a model something a business and a regulator can accept.

## Glossary (plain English)
- **PD**: probability of default. **LGD**: share of the balance lost if a borrower defaults. **EAD**: balance owed at default. **Expected loss = PD x LGD x EAD.**
- **Gini / AUC**: how well a score puts risky borrowers above safe ones (0.5 AUC / 0 Gini is chance).
- **Calibration**: whether predicted rates match actual rates.
- **PSI**: how much a score or input has shifted since training (under 0.10 is stable).
- **CECL / IFRS 9**: accounting rules for booking expected credit losses.
- **Monotonic constraint**: a rule that forces the model to treat, for example, higher debt as higher risk, never lower.
- **Swap-set**: the borrowers a new model would approve or decline differently from the current one.
- **Vintage**: loans issued in the same period.

## Reproduce
```bash
pip install duckdb pandas numpy scikit-learn xgboost scipy matplotlib pyarrow
# Lending Club (modules 1, 2, 3, 5): https://huggingface.co/datasets/codesignal/lending-club-loan-accepted  (accepted_2007_to_2018Q4.csv)
python m1_pd_model/build_lc_table.py accepted_2007_to_2018Q4.csv data/lc.parquet
# Home Credit (module 4): https://huggingface.co/datasets/mohameddhameem/home-credit-default-risk
#   application_train_dated -> data/app.parquet ; bureau -> data/bureau.parquet ;
#   installments_payments -> data/inst0.parquet, data/inst1.parquet ; previous_application -> data/prev0.parquet, data/prev1.parquet
python m1_pd_model/pd_model.py
python m2_lifetime_ecl/lifetime_ecl.py
python m3_lgd/lgd_model.py
python m4_alt_data/alt_data_value.py
python m5_portfolio_capital/portfolio_capital.py
```
Raw data is not committed. Home Credit amounts are in local currency units.

## License
MIT. See the LICENSE file. Data sources keep their own licenses.
