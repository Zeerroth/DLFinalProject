# table07_cost_sensitivity

| model                   |   cost_ratio |   selected_threshold |   test_fp |   test_fn |   test_recall |   expected_cost |
|:------------------------|-------------:|---------------------:|----------:|----------:|--------------:|----------------:|
| Logistic Regression     |            2 |               0.6100 |       422 |       758 |        0.4284 |          0.3234 |
| Logistic Regression     |            5 |               0.5000 |      1372 |       496 |        0.6259 |          0.6427 |
| Logistic Regression     |           10 |               0.0300 |      4646 |         2 |        0.9985 |          0.7786 |
| Random Forest           |            2 |               0.5200 |       584 |       642 |        0.5158 |          0.3117 |
| Random Forest           |            5 |               0.3300 |      1843 |       319 |        0.7594 |          0.5737 |
| Random Forest           |           10 |               0.2200 |      3401 |        91 |        0.9314 |          0.7193 |
| Gradient Boosting       |            2 |               0.5800 |       655 |       612 |        0.5385 |          0.3135 |
| Gradient Boosting       |            5 |               0.3700 |      1847 |       312 |        0.7647 |          0.5685 |
| Gradient Boosting       |           10 |               0.2300 |      3396 |        89 |        0.9329 |          0.7152 |
| MLP                     |            2 |               0.3500 |       504 |       690 |        0.4796 |          0.3144 |
| MLP                     |            5 |               0.1600 |      1640 |       366 |        0.7240 |          0.5790 |
| MLP                     |           10 |               0.0800 |      3241 |       111 |        0.9163 |          0.7260 |
| Gradient Boosting (eng) |            2 |               0.6300 |       550 |       663 |        0.5000 |          0.3130 |
| Gradient Boosting (eng) |            5 |               0.3800 |      1746 |       336 |        0.7466 |          0.5717 |
| Gradient Boosting (eng) |           10 |               0.2500 |      2960 |       122 |        0.9080 |          0.6975 |
