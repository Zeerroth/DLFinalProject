# table02_feature_groups

| feature_group    | example_variables                  |   n_variables | expected_relevance                      |
|:-----------------|:-----------------------------------|--------------:|:----------------------------------------|
| Credit limit     | LIMIT_BAL                          |             1 | Higher limit usually signals lower risk |
| Demographic      | SEX, EDUCATION, MARRIAGE...        |             4 | Weak/secondary signal expected          |
| Repayment status | PAY_0, PAY_2, PAY_3...             |             6 | Expected strongest default signal       |
| Bill amount      | BILL_AMT1, BILL_AMT2, BILL_AMT3... |             6 | Exposure / utilisation context          |
| Payment amount   | PAY_AMT1, PAY_AMT2, PAY_AMT3...    |             6 | Repayment capacity / behaviour          |
