# Ranking from 30 measured CNN architectures

This module reproduces the ranking estimates in manuscript Table 5 and Supplementary Tables S11, S12, and S16. Run the commands below from the `reproduction/` directory with R and Node.js 18 or newer. No R packages or npm dependencies need to be installed.

```sh
Rscript ranking/fit_rankings.R
node ranking/evaluate_rankings.cjs
```

After completing the optional GRAF ranking refit, the R script also accepts the path to the complete refitted predictions as its single optional argument.

```sh
Rscript ranking/fit_rankings.R generated/graf/refitted_ranking.csv.gz
node ranking/evaluate_rankings.cjs
```

`fit_rankings.R` refits the three OLS models from the supplied measurements. Each of the 100 recorded development subsets contains 30 architectures. The model is fitted separately to the accuracies observed with each of five CNN training seeds, for a total of 500 fits per learned ranker and dataset. The inputs are `data/architecture_features.csv`, `data/cnn_test_accuracy_by_seed.csv` and `ranking/data/training_subsets_30.csv` with the ordered sampled identifiers.

The internal name `topology_three` refers to three measured graph metrics. Both the topology-only regression and the kernels and groups regression with topology use four topological terms. These are the centered base-10 logarithm of average degree, its square, normalized degree entropy, and degree assortativity. Each fit computes the mean log degree on its 30 training architectures and subtracts that mean from the log degrees of both the training and the 54 held-out architectures before squaring. The kernels and groups baseline uses only the nine architectural indicators and an intercept.

The direct ranking methods use the recorded NASWOT, SNIP, GraSP, SynFlow and NASGraph scores in `data/architecture_features.csv`. The GRAF ranker uses the recorded out-of-sample predictions in `ranking/data/graf_holdout_predictions.csv.gz`. Its forest settings are in `ranking/data/graf_run_settings.json`. A CNN is never trained by these two commands. The forest predictions and the direct scores serve as fixed inputs to the ranking evaluation.

The shared function in `observed_hits.R` checks the five measured accuracies for each architecture against the archived mean. It recovers the integer number of correct predictions in each run by rounding the accuracy times 10,000 and verifies that the difference is consistent with single-precision storage. The five counts sum to `observed_hits`. Every architecture has the same denominator of 50,000, so these totals preserve exact ties in mean accuracy. On the 54-architecture CIFAR-100 holdout, A141 and A170 both have 22,964 correct predictions (45.928%). Model fitting uses the original development measurements.

`evaluate_rankings.cjs` uses `observed_hits` for all reference rankings. Spearman's rho uses average ranks for ties, including repeated observations in bootstrap samples. Kendall's tau-b accounts for ties in either variable. For top-five selection, tied scores are ordered by increasing architecture identifier. Best-of-five regret uses the recorded mean percentages in `observed` and is expressed in percentage points. The evaluator averages the four metrics over the 500 fits of each learned ranker and evaluates each direct method once per dataset.

For Table S12, we subtract each standalone ZCP's Spearman coefficient from the mean coefficient of the topology-only model. We preserve the original scoring direction of each ZCP, including the sign of GraSP. The same sample of 54 holdout IDs, drawn with replacement, is used on both sides of each comparison. Prediction models are held fixed across the 100,000 resamples. Percentile intervals are given before and after Bonferroni adjustment over the 12 dataset/proxy contrasts. R generates the archived resampling scheme using seed `20261205`.

The evaluator verifies the numeric results against `ranking/reference/published_metrics.json` and writes these files under `ranking/generated/`.

| Output | Article table |
| --- | --- |
| `table5_s11_rank_metrics.csv` | Table 5 and Supplementary Table S11 |
| `s12_spearman_intervals.csv` | Supplementary Table S12 |
| `s16_top_five.csv` | Supplementary Table S16 |
