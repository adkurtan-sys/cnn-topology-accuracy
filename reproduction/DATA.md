# Data inventory

The keys `architecture_id`, `dataset` and, where applicable, `seed` identify the observations. The development and holdout labels refer to the common split of architectures. The train, validation and test image partitions remain conceptually separate.

| File | Rows | Contents |
| --- | ---: | --- |
| `data/architecture_features.csv` | 648 | All 216 architectures on each of three datasets. Architecture parameters, backbone MACs, graph size, the three graph metrics, mean test accuracy over five CNN runs, mean score for each of the four ZCP indicators, mean NASGraph degree and mean training time. |
| `data/cnn_test_accuracy_by_seed.csv` | 3,240 | Recorded CNN test accuracy for every dataset, architecture and training seed. |
| `data/zcp_scores_by_initialization.csv` | 1,944 | Recorded raw NASWOT, SNIP, GraSP and SynFlow scores for three initializations per architecture and dataset. |
| `data/nasgraph_scores_mean3.csv` | 216 | Graph-based scores averaged across three initializations. `average_degree` is the adapted NASGraph ranking score. |
| `data/architecture_training_time.csv` | 648 | Recorded mean per-run training time in seconds and five-run mean accuracy for each architecture and dataset. |
| `data/figure_2_topology_predictions.csv` | 162 | Observed and predicted test accuracy for the current topology-only model on the 54 holdout architectures per dataset. |

`test_acc` and `mean_test_acc` are proportions in [0, 1]. `accuracy_pct`, the observed and predicted values suffixed `_pct`, and the regression targets use the 0–100 scale. RMSE, MAE and differences in accuracy on that scale are in percentage points. The `kernel0`–`kernel3`, `groups0`–`groups3`, `filters0`–`filters3` and `stride0`–`stride3` columns give layer settings. `params` includes the dataset-specific classifier. `macs_backbone` counts multiply–accumulate operations in Conv0–Conv3. The three graph metrics refer to the backbone and are the same for a given architecture across datasets.

The data come from the recorded CNN runs and initializations. The five-seed accuracy means, three-initialization ZCP score means, common holdout IDs and timing keys were checked against the statistical analysis inputs. Module-specific input files preserve the exact archived folds, training subsets, prediction rows or numeric references used by each analysis.

The files in `reference/` contain the English display tables and titles used for verification. Their numbers use decimal points. Use the data CSVs and regenerated numerical outputs for analysis.

`data/graf_learning_curve_predictions.csv.gz` contains 48,762 aligned holdout records from Table S10. It pairs the saved adapted GRAF random-forest prediction with the current topological regression prediction for the same dataset, training size, repetition and architecture. The S10 script recomputes the per-fit RMSE before averaging across fits.
