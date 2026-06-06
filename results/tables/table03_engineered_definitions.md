# table03_engineered_definitions

| engineered_feature     | formula                 | source_group     | intuition                               |
|:-----------------------|:------------------------|:-----------------|:----------------------------------------|
| eng_pay_max            | max(PAY_0..PAY_6)       | repayment status | worst recent delay severity             |
| eng_pay_mean           | mean(PAY_0..PAY_6)      | repayment status | overall delinquency level               |
| eng_n_delayed          | count(PAY_* > 0)        | repayment status | how many months were delayed            |
| eng_pay_recent         | PAY_0                   | repayment status | most recent repayment status            |
| eng_pay_trend          | PAY_0 - PAY_6           | repayment status | delinquency worsening (>0) vs improving |
| eng_bill_mean          | mean(BILL_AMT1..6)      | bill amount      | typical outstanding balance             |
| eng_bill_max           | max(BILL_AMT1..6)       | bill amount      | peak exposure                           |
| eng_bill_recent        | BILL_AMT1               | bill amount      | latest balance                          |
| eng_bill_trend         | BILL_AMT1 - BILL_AMT6   | bill amount      | balance growth over 6 months            |
| eng_payamt_mean        | mean(PAY_AMT1..6)       | payment amount   | typical repayment size                  |
| eng_payamt_max         | max(PAY_AMT1..6)        | payment amount   | largest repayment                       |
| eng_payamt_recent      | PAY_AMT1                | payment amount   | latest repayment size                   |
| eng_payamt_trend       | PAY_AMT1 - PAY_AMT6     | payment amount   | repayment growth over 6 months          |
| eng_util_mean          | mean bill / LIMIT_BAL   | bill+limit       | average credit utilisation              |
| eng_util_recent        | BILL_AMT1 / LIMIT_BAL   | bill+limit       | latest credit utilisation               |
| eng_pay_to_bill_recent | PAY_AMT1 / BILL_AMT2    | pay+bill         | recent repayment coverage of prior bill |
| eng_pay_to_bill_mean   | mean pay / mean bill    | pay+bill         | average repayment coverage              |
| eng_any_delay          | 1 if any PAY_* > 0      | repayment status | any delinquency present                 |
| eng_repeated_delay     | 1 if >=2 months delayed | repayment status | persistent delinquency                  |
| eng_high_util          | 1 if recent util > 0.8  | bill+limit       | near credit-limit exposure              |
| eng_low_recent_payment | 1 if PAY_AMT1 <= 0      | payment amount   | no recent repayment                     |
| eng_low_repayment_flag | 1 if pay/bill < 0.05    | pay+bill         | very low repayment vs bill              |
