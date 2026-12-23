# Regression and validation

Run these commands from the `reproduction/` directory. The analyses use base R (tested with 4.3.1 and 4.5.1), Python 3.12 and NumPy 2.3.5. The Python verification script uses the standard library.

```sh
Rscript regression/reproduce.R
python regression/absolute_intervals.py
python regression/verify.py
```

Each command accepts an optional output directory. Give all three the same directory to override the default `regression/generated/`. Inputs are located relative to the scripts, so keep `regression/` alongside the shared `data/` directory. The inputs include previously measured CNN test accuracies, graph features and zero-cost proxy (ZCP) scores.

To reproduce the holdout fits for Tables 2 and 3 alone, run `Rscript regression/reproduce.R generated/regression --holdout-only`. This writes only `holdout_runs.csv`, `holdout_summary.csv` and `predictions_162_54.csv`. The full verification command above requires all analyses.

## Topological model terms

The name `topology_three` refers to three graph metrics. For each fit we take the base-10 logarithm of average degree and subtract its mean on the training architectures to obtain `x`. We use this same mean when evaluating new architectures. We then square the centered value.

The standalone regression has an intercept and four terms, `x`, `x²`, normalized degree entropy (`Hnorm`) and degree assortativity (`r`). Each of the five augmented models adds all four terms to its baseline and refits all coefficients jointly. This specification also applies to training subsamples, cross-validation and the regressions in the four-group and ranking experiments.

Table S4 starts with `x`, then adds `x²`, `Hnorm` and `r` in sequence. Each row gives mean RMSE and its sample standard deviation over 20 repetitions of five-fold cross-validation, followed by RMSE on the 54 held-out architectures. Table S5 uses nested cross-validation to select the architectural baseline among seven candidates. The topology-only specification is fixed throughout.

The original study had already evaluated the 54 held-out architectures when we extended the topology-only specification to the combined regressions. Comparisons of these revised regressions on the same 54 architectures are exploratory.

## Accuracy and ties

The regression fits, error measures and predictive R² use the recorded five-run mean percentages. For Spearman correlations, the scripts recover the number of correct classifications in each run by multiplying `test_acc` in `data/cnn_test_accuracy_by_seed.csv` by 10,000 and rounding to the nearest integer. They check the five training seeds (11, 22, 33, 44, 55), the distance to the nearest integer and agreement with the recorded mean. Each architecture has 50,000 test predictions across the five runs. Equal hit totals receive average ranks even when floating-point accuracies differ slightly. For example, CIFAR-100 architectures A141 and A170 both have 22,964 hits. Predicted values retain their original precision. Each bootstrap sample uses ranks recomputed with the sampled multiplicities.

## Generated files

| Generated file | Reported analysis |
|---|---|
| `holdout_summary.csv`, `holdout_runs.csv` | Tables 2 and 3. Eleven model specifications fitted by ordinary least squares. Training on 162 development architectures or on 100 matched samples of size 30, 50 or 80. Evaluation on 54 held-out architectures. |
| `predictions_162_54.csv` | Per-architecture predictions underlying Table 2 and Table S15. |
| `coefficients_162.csv` | Table S3. Coefficients, classical standard errors and 95% t intervals. The Holm family contains 72 tests across three datasets, with four topological terms in each of six models per dataset. Intercepts are excluded. |
| `ablation.csv`, `influence.csv`, `frozen_cifar100_transfer.csv` | Current-model ablation, Cook's distance check and fixed-coefficient transfer for ranking in Tables S4 and S6 and Section S3.4. |
| `nested_cv_current.csv`, `nested_cv_repetitions.csv`, `nested_cv_selections.csv` | Table S5. Seven architecture-only candidates compared using archived inner folds, followed by evaluation of the selected candidate and its topology addition, plus the fixed topology-only model, on outer development folds. |
| `paired_intervals_rmse.csv` | Table S7. Paired RMSE improvements and percentile intervals. Prediction pairs and training-subset draws are matched. Separate Bonferroni corrections use 48 architectural comparisons and 12 ZCP comparisons. |
| `holdout_absolute_162_54.csv` | Table S15. Individual 95% percentile intervals for RMSE, MAE, predictive R² and Spearman correlation. The bootstrap resamples 54 holdout architectures 100,000 times with fixed fitted predictions and NumPy PCG64 seed 20261216. |
| `repeated_cv_current.csv`, `repeated_cv_repetitions.csv` | Table S17. Twenty repetitions of five-fold CV. Scores are calculated on pooled out-of-fold predictions in each repetition and then summarized across repetitions. |

## Regression inputs and checks

`regression/data/architecture_inputs.csv` provides one row per architecture and dataset. `split` marks the original 162/54 assignment. `accuracy_pct` is the five-run mean test accuracy on a percentage scale. `params` counts total CNN parameters, and `macs_backbone` counts analytical convolutional multiply–accumulate operations. `avg_degree`, `normalized_degree_entropy` and `assortativity_coefficient` are computed from the neuron-level graph of the untrained configuration. `kernel1`–`kernel3` and `groups1`–`groups3` describe the variable convolutional layers. The final four columns are the signed mean ZCP values over three initializations. The mean test accuracy on a 0–1 scale is also present as `mean_test_acc`.

The files `training_selections.csv`, `cv_folds.csv` and `inner_folds.csv` in `regression/data/` record the exact subsamples and fold memberships. Centering, scaling and the GraSP scale are computed on the current training subset. The choice of the ZCP transformation family was fixed using the development pool before the reported fixed-model comparisons. A rank-deficient fit is recorded with missing performance values. Interval calculations use common valid pairs. The holdout intervals condition on the experimental family, the selected development pool and fitted models.

`regression/data/reference_values.csv` contains the archived numerical results with Spearman statistics computed using exact hit totals. `verify.py` checks 3,990 numerical values against their specified absolute tolerances, 300 architectural model selections and the 72 adjusted tests of topological coefficients.
