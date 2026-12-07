# Model comparison report

- Dataset: `census_adult` version `sha256:7f758a82ba61` (Delta version 2)
- Git commit: `5a1bceab67f99cafad83680f983fb6686907979e`
- Seed: 42 | train rows: 24111 | test rows: 6028
- Selection metric: 5-fold cross-validated F1 on the training set (positive label `>50k`)

## Cross-validation (training set only)

| model               |   accuracy |   precision |   recall |     f1 |    TN |   FP |   FN |   TP |
|:--------------------|-----------:|------------:|---------:|-------:|------:|-----:|-----:|-----:|
| random_forest       |     0.8594 |      0.7698 |   0.6213 | 0.6876 | 16990 | 1116 | 2274 | 3731 |
| logistic_regression |     0.8484 |      0.7362 |   0.6098 | 0.6671 | 16794 | 1312 | 2343 | 3662 |

## Winner: `random_forest` - single confirmation on the test set

| model         |   accuracy |   precision |   recall |     f1 |   TN |   FP |   FN |   TP |
|:--------------|-----------:|------------:|---------:|-------:|-----:|-----:|-----:|-----:|
| random_forest |     0.8636 |      0.7758 |   0.6362 | 0.6991 | 4251 |  276 |  546 |  955 |

Confusion matrix order: rows = true label, columns = predicted label, [<=50k, >50k]. FP = predicted >50k but true <=50k; FN = predicted <=50k but true >50k.

## Limitations

Trained on the 1994 US Census (Adult) extract: income levels, occupations and inflation have changed, so predictions are not valid for today's salaries. Rows with unknown values ('?') were dropped, so people with missing workclass/occupation/country are under-represented. Classes are imbalanced (~25% '>50k'). Sensitive attributes (sex, race, native_country) are used as features and can carry historical bias: check fairness metrics before any real use.

## Registry

`salary_prediction_classifier` version 1, alias `@staging` (not promoted to production before staging tests pass).
MLflow winner run: `b8f2318afa8e4c2984a9023dd416dbd6`
