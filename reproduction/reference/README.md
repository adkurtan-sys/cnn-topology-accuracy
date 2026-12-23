# Table index

Open a CSV to view the reported values on GitHub. To regenerate them, follow the
[RStudio instructions](../README.md). The [caption file](captions.csv) lists the R
object names and English titles. Multi-level column headings are combined in the
CSV files. RMSE and MAE are expressed in percentage points.

## Main manuscript

| Table | Title |
| --- | --- |
| [Table 1](Table_1.csv) | Number of classes and image splits for CNN training, validation, and testing. |
| [Table 2](Table_2.csv) | RMSE and R² of predictive models on the CIFAR-10, CIFAR-100, and SVHN datasets. |
| [Table 3](Table_3.csv) | Mean RMSE for different training sample sizes on the CIFAR-10, CIFAR-100, and SVHN datasets. |
| [Table 4](Table_4.csv) | RMSE when holding out architectures with four groups in Conv1, Conv2, or Conv3 for CIFAR-10, CIFAR-100, and SVHN. |
| [Table 5](Table_5.csv) | Spearman’s rank correlations for predictive models and direct ranking indicators on 54 held-out architectures. |

## Supplementary Materials

| Table | Title |
| --- | --- |
| [Table S1](Table_S1.csv) | Distribution of kernel sizes and group counts across the 54 held-out architectures. |
| [Table S2](Table_S2.csv) | Inputs used to compute ZCP scores. |
| [Table S3](Table_S3.csv) · [continued](Table_S3_continued.csv) | Topological coefficients in the standalone and combined models. |
| [Table S4](Table_S4.csv) | RMSE for alternative specifications of the topology-only model. |
| [Table S5](Table_S5.csv) | Outer-loop RMSE over 20 repetitions of nested cross-validation. |
| [Table S6](Table_S6.csv) | Spearman’s ρ after transferring the model coefficients from CIFAR-100. |
| [Table S7](Table_S7.csv) · [continued](Table_S7_continued.csv) | RMSE differences across training sample sizes. |
| [Table S8](Table_S8.csv) | RMSE differences for layer-specific holdout splits. |
| [Table S9](Table_S9.csv) | Paired RMSE differences between GRAF and the topology-only model. |
| [Table S10](Table_S10.csv) | RMSE comparison across training sample sizes. |
| [Table S11](Table_S11.csv) | Spearman’s ρ and Kendall’s τb for the rankings of the 54 held-out architectures. |
| [Table S12](Table_S12.csv) | Differences in Spearman’s ρ between the topology-only model and individual ZCPs. |
| [Table S13](Table_S13.csv) | RMSE of the two random forests on the layer-specific holdout splits. |
| [Table S14](Table_S14.csv) | RMSE of the regression models on the 64/152 split. |
| [Table S15](Table_S15.csv) | Point estimates and individual 95% confidence intervals. |
| [Table S16](Table_S16.csv) | Top-five overlap and accuracy gap for the best selected candidate. |
| [Table S17](Table_S17.csv) | RMSE in repeated cross-validation and on the held-out set. |
| [Table S18](Table_S18.csv) | Descriptive statistics of test accuracy for the 216 architectures. |

In Table S11 each pair gives Spearman’s ρ followed by Kendall’s τb. In Table S12 the
first line gives the difference in ρ between the topology-only model and the proxy.
The next two lines give the individual and Bonferroni-adjusted intervals.
