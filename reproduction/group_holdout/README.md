# Holding out the four-group setting

This module reproduces the group-count-4 exclusion experiments for CIFAR-10, CIFAR-100, and SVHN. It takes recorded CNN test accuracies and graph metrics as inputs. The response is the mean test accuracy over five already completed CNN training runs, expressed in percentage points.

## Run

From the root of the reproducibility package, run:

```sh
Rscript group_holdout/reproduce.R
```

The script uses base R and was tested with R 4.5.1. It constructs the splits from architecture configurations, fits OLS models with the current three topology metrics, recomputes the paired intervals, and compares each table with its archived reference. The default output is `group_holdout/results/`. An optional first argument specifies a different output directory.

The standalone model (`topology_three`) and every regression with topology use the same four terms from three metrics. We subtract the training mean of log10 average degree to obtain x, then include x, x², normalized degree entropy, and degree assortativity. Each combined model is refitted jointly with these terms. The matched random forest in Table S13 uses log10 average degree, normalized degree entropy, and degree assortativity without a separate squared term.

The default R run uses the recorded random-forest predictions. To refit both the adapted GRAF forests and the matched forests with topology features, use Python 3.12:

```sh
python -m pip install -r group_holdout/requirements.txt
python group_holdout/refit_forests.py
Rscript group_holdout/reproduce.R group_holdout/results group_holdout/results/refitted_forests.csv
```

The Python script recreates the operation-count, path-length, and degree features of the GRAF adaptation on the four-edge convolutional chain. It checks every refitted point prediction against the recorded predictions. The adaptation uses a 100-tree random forest, seed 20261209, and a maximum of 128 candidate features per split. It filters out constant features using the training partition. The three-feature forest uses the same settings. [GRAF reference](https://proceedings.mlr.press/v235/kadlecova24a.html)

## Inputs

| File | Contents |
|---|---|
| `inputs/model_inputs.csv` | One row per dataset and architecture with the measured five-run mean, model size, MAC count, graph metrics, and convolutional layer settings. |
| `inputs/recorded_forests.csv` | Aligned forest predictions by dataset, split, and architecture. `graf_rf` is the adapted GRAF regression forest. `topology_rf` is the matched forest with three topology features and is present for the per-layer splits. |
| `expected/*.csv` | Archived reference values used in verification. |

Centering parameters and OLS coefficients are estimated separately from the training partition of each dataset and split. Each split with 144 training and 72 test architectures excludes all architectures with four groups in one designated layer. The 64/152 split excludes every architecture with four groups in any of Conv1–Conv3. The aggregate count model is evaluated for the three per-layer splits.

## Outputs

| Generated CSV | Article or supplement |
|---|---|
| `table4_layer_rmse.csv` | Per-layer predictions summarized as RMSE (with MAE, predictive R², and Spearman's ρ also available). |
| `S8_intervals.csv` | Paired RMSE reduction after adding topology, one family of 27 comparisons, seed 20261128. |
| `S9_graf_intervals.csv` | Paired RMSE differences between adapted GRAF and the topology-only regression on all four splits, one family of 12 comparisons, seed 20261214. |
| `S13_matched_forests.csv` | Point RMSE comparison between the two forests on the three per-layer splits. |
| `S14_all_layers_regression.csv` | Point metrics for the parameter-count and MAC regressions with and without topology on the 64/152 split. |

The paired bootstrap uses 100,000 architecture resamples for each split. Predictions are fixed while the same test architectures are resampled for both models. The adjusted percentile intervals use Bonferroni tail probabilities within the specified family. In Table S8, we subtract the RMSE with topology from the baseline RMSE before rounding. All 27 differences are positive. The adjusted intervals exclude zero in 20 comparisons, including six on CIFAR-10, nine on CIFAR-100, and five on SVHN. For the aggregated model on SVHN with Conv3 held out, the reduction is only 0.00048 percentage points.
