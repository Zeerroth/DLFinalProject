# table04_base_vs_engineered

| model               | feature_set     |   accuracy |   precision |   recall |     f1 |   roc_auc |   pr_auc |   brier |
|:--------------------|:----------------|-----------:|------------:|---------:|-------:|----------:|---------:|--------:|
| Logistic Regression | Base            |     0.6883 |      0.3769 |   0.6259 | 0.4705 |    0.7179 |   0.5027 |  0.2055 |
| Logistic Regression | Base+Engineered |     0.7490 |      0.4499 |   0.6033 | 0.5155 |    0.7554 |   0.5128 |  0.1916 |
| Random Forest       | Base            |     0.7888 |      0.5222 |   0.5332 | 0.5276 |    0.7722 |   0.5487 |  0.1630 |
| Random Forest       | Base+Engineered |     0.7944 |      0.5358 |   0.5302 | 0.5330 |    0.7742 |   0.5518 |  0.1575 |
| Gradient Boosting   | Base            |     0.7540 |      0.4586 |   0.6176 | 0.5263 |    0.7713 |   0.5503 |  0.1792 |
| Gradient Boosting   | Base+Engineered |     0.7500 |      0.4538 |   0.6373 | 0.5301 |    0.7770 |   0.5597 |  0.1778 |
| MLP                 | Base            |     0.8133 |      0.6279 |   0.3831 | 0.4759 |    0.7655 |   0.5325 |  0.1389 |
| MLP                 | Base+Engineered |     0.8129 |      0.6426 |   0.3484 | 0.4518 |    0.7661 |   0.5298 |  0.1394 |
