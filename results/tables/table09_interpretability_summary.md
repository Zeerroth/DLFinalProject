# table09_interpretability_summary

| model               | top_feature   | top_group        | interpretation      | consistent_with_eda                     |
|:--------------------|:--------------|:-----------------|:--------------------|:----------------------------------------|
| Logistic Regression | PAY_0         | Repayment status | linear weight       | yes - recent repayment status dominates |
| Random Forest       | PAY_0         | Repayment status | impurity importance | yes - PAY_0 / repayment first           |
| Gradient Boosting   | PAY_0         | Repayment status | impurity importance | yes - PAY_0 / repayment first           |
