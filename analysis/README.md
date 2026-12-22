# Historical Excel-based analysis

**For the revised manuscript, use the [English RStudio project](../reproduction/README.md)
and [current tables](../reproduction/reference/README.md).**

This folder preserves the earlier regression specification and its separate
20 × 5-fold cross-validation check. Its results and table numbers apply to the
earlier manuscript. The six workbooks remain here because the training
aggregation script reads their architecture assignments and topological features.
The current R scripts use the inputs in `reproduction/`.

## Run the earlier analysis

Keep `analiza.R` and all six Excel files together in `analysis/`.
Install the packages for the original analysis in R.

```r
install.packages(c("readxl", "lmtest", "sandwich"))
```

Run the following command from the repository root.

```sh
Rscript analysis/analiza.R
```

Or open `analysis/analiza.R` in RStudio and use Source. Each run creates a new
`analysis/rezultati/analiza_.../` directory and leaves the inputs intact.
Outputs include coefficients with HC3 uncertainty, holdout predictions and
metrics, diagnostics, serialized regressions, CV results and `sessionInfo.txt`.
CSV exports use semicolon delimiters and decimal commas (`read.csv2` in R).
The table numbering here refers to the earlier manuscript. Accuracy is on
the 0–1 scale. Percentage-point errors multiply differences by 100.

Expected rounded holdout results for the historical model

| Dataset | Predictive R2 | Spearman rho | RMSE (percentage points) |
| --- | ---: | ---: | ---: |
| CIFAR-100 | 0.839 | 0.903 | 0.606 |
| CIFAR-10 | 0.877 | 0.928 | 0.726 |
| SVHN | 0.854 | 0.910 | 0.853 |

Coefficients are fitted separately per dataset. The same 54 architecture IDs
are held out throughout. Keep them out of model tuning.
