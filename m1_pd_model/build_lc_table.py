"""Build the shared Lending Club loan-level table (2.26M loans) used by modules 1, 2, 3 and 5."""
import sys, duckdb
raw, out = sys.argv[1], sys.argv[2]
c = duckdb.connect()
c.execute(f"""create view a as select * from read_csv_auto('{raw}', sample_size=300000, ignore_errors=true, types={{'zip_code':'VARCHAR'}})""")
c.execute(f"""copy (select id, strptime(issue_d,'%b-%Y')::date issue_dt, try_strptime(last_pymnt_d,'%b-%Y')::date last_pymnt_dt,
  loan_status, loan_amnt, funded_amnt, term, int_rate, installment, grade, sub_grade, emp_length, home_ownership, annual_inc, verification_status,
  purpose, addr_state, dti, delinq_2yrs, inq_last_6mths, mths_since_last_delinq, open_acc, pub_rec, revol_bal, revol_util, total_acc, fico_range_low, fico_range_high,
  application_type, initial_list_status, mort_acc, pub_rec_bankruptcies, tot_cur_bal, avg_cur_bal, bc_util, num_actv_bc_tl, 
  date_diff('month', strptime(earliest_cr_line,'%b-%Y')::date, strptime(issue_d,'%b-%Y')::date) credit_hist_months,
  total_pymnt, total_rec_prncp, total_rec_int, total_rec_late_fee, recoveries, collection_recovery_fee, out_prncp
  from a where loan_status is not null and annual_inc>0) to '{out}' (format parquet)""")
print(c.execute(f"select count(*) from read_parquet('{out}')").fetchall())
