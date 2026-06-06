# table_rank_pr_vs_cost

| model                   |   test_pr_auc |   test_roc_auc |   test_cost@opt(5:1) |   rank_pr_auc |   rank_cost |
|:------------------------|--------------:|---------------:|---------------------:|--------------:|------------:|
| Logistic Regression     |        0.5027 |         0.7179 |               0.6427 |             5 |           5 |
| Random Forest           |        0.5487 |         0.7722 |               0.5737 |             3 |           3 |
| Gradient Boosting       |        0.5503 |         0.7713 |               0.5685 |             2 |           1 |
| MLP                     |        0.5325 |         0.7655 |               0.5790 |             4 |           4 |
| Gradient Boosting (eng) |        0.5597 |         0.7770 |               0.5717 |             1 |           2 |
