# Reproduce the manuscript tables

**Predicting the Accuracy of Convolutional Neural Networks Using Topological Metrics of Neuron-Level Graphs**

The two R scripts reproduce the English tables for 216 CNN architectures on CIFAR-10, CIFAR-100 and SVHN. Keep this folder together. Both scripts work offline with the supplied [data](DATA.md) once the software is installed.

[Browse all 23 tables](reference/README.md) directly on GitHub, including both parts of Tables S3 and S7.

## Run in RStudio

1. Open [CNN_Tables.Rproj](CNN_Tables.Rproj). If using the ZIP file, extract it first.
2. Open [Main_Tables.R](Main_Tables.R) and click **Source**. This step uses base R only.
3. For the supplement, complete the setup below. Open [Supplementary_Tables.R](Supplementary_Tables.R) and click **Source**. You can run this script independently.

After verification, the main script opens Table 2 (RMSE and predictive R² on the 162/54 split). The supplementary script opens Table S1. Select another table in the Environment pane or use the console.

```r
View(main_captions)
View(Table_1)
View(Table_2)
View(Table_3)
View(Table_4)
View(Table_5)

View(supplementary_captions)
View(Table_S3)
View(Table_S3_continued)
View(Table_S7_continued)
View(Table_S11)
View(Table_S18)
```

The objects are named `Table_1` through `Table_5` and `Table_S1` through `Table_S18`. Tables S3 and S7 have a second part in the document, so each has an additional `_continued` object. The lists `main_tables` and `supplementary_tables` contain all parts in document order.

## Supplementary analysis setup

Use R with Python 3.12, NumPy 2.3.5 and Node.js 18 or later. The tested Windows environment includes R 4.3.1, R 4.5.1 and Node.js 24.19.0. No additional R packages or npm modules are required. Python runs the statistical workflow and calculates the intervals in Table S15. Node.js handles the ranking statistics and paired bootstrap analysis.

If NumPy is missing, run these commands in a terminal from this folder with Python 3.12. Use the pair for your operating system.

**Windows**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r regression/requirements.txt
```

**macOS or Linux**

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r regression/requirements.txt
```

The script looks for Python in `.venv` before searching the system path. It looks for Node.js on the system path. To select specific executables, set `CNN_PYTHON` and `CNN_NODE` in the R session or put the paths in an untracked file called `local-runtime.dcf` in this directory. The environment variables take precedence.

```r
Sys.setenv(CNN_PYTHON = "C:/path/to/python.exe", CNN_NODE = "C:/path/to/node.exe")
```

For a command-line run from this folder, execute either or both commands.

```sh
Rscript --vanilla Main_Tables.R
Rscript --vanilla Supplementary_Tables.R
```

The supplementary script reruns the full analysis by default. To reopen the last verified tables in RStudio without repeating cross-validation and bootstrap sampling, run the following after a successful full run. Recompute whenever the inputs or analysis code change.

```r
options(cnn.recompute = FALSE)
source("Supplementary_Tables.R")
options(cnn.recompute = TRUE)
```

## Model specification

Each regression with topology uses the centered base-10 logarithm of average degree, its square, normalized degree entropy and degree assortativity. Centering uses the training sample of each fit. [Table S4](reference/Table_S4.csv) shows how RMSE changes as terms are added. [Table S3](reference/Table_S3.csv) and [its continuation](reference/Table_S3_continued.csv) report the coefficients, including Holm adjustments for 72 tests across datasets and models.

The original study had already evaluated the 54 held-out architectures before the regression specification was extended to the combined models. Comparisons of the revised regressions on those same 54 architectures are exploratory.

## Figures and ablation

After opening the project, run either script below from the RStudio console.
These scripts use base R and a Cairo-enabled PNG device.

```r
source("Figure_2_and_ablation.R")
source("Figure_S1.R")
```

The first script creates the predicted-versus-measured plots and a four-stage
ablation for training sizes 30, 50, 80 and 162 in `generated/figure2/`. The ablation file is `ablation_by_training_size.csv`.
The second creates `generated/figureS1/Figure_S1.png` with the residual
diagnostics and partial effects for the three datasets.

## Results and verification

Each run checks all displayed column names, row labels and values against the matching English tables in `reference/`. The script stops at the first discrepancy and identifies the table and cell. The English titles are in `reference/captions.csv`. Multi-level column headings are combined into a single line in R. Intervals appear on separate lines in their cells.

| Directory | Contents |
| --- | --- |
| `generated/tables/main/` | Formatted Tables 1–5 and their titles |
| `generated/tables/supplementary/` | Formatted Tables S1–S18, both continued parts and titles |
| `generated/main_regression/` and `generated/regression/` | Numerical regression results from the main and supplementary scripts |
| `generated/group_holdout/` | Four-group holdout predictions summarized by model and split |
| `generated/descriptives/` and `generated/S10_graf_comparison.csv` | Descriptive statistics and learning-curve comparison |
| `ranking/generated/` | Ranking inputs and, after a full supplementary run, numerical estimates and intervals |

The display tables preserve decimal places and mathematical symbols. Use the numerical CSVs for additional calculations. RMSE, MAE and differences in accuracy are in percentage points.

## What the scripts compute

- Table 1 describes the fixed image splits. Table S2 describes the ZCP protocol, checked against the batch indices and implementation.
- The [regression analysis](regression/README.md) refits the models using the supplied architecture features, training subsets and measured accuracies. The full run includes repeated and nested cross-validation, coefficient estimates and bootstrap intervals.
- The [four-group analysis](group_holdout/README.md) builds the layer-specific 144/72 splits and the 64/152 split from the convolution settings.
- The [ranking analysis](ranking/README.md) uses 100 training subsets and five CNN seeds. For each fitted method, it averages 500 correlations. It ranks observed accuracies by the total number of correct classifications across five runs on 10,000 test images each. This preserves exact ties, including A141 and A170 on CIFAR-100. Regression fitting and error calculations retain the original measured accuracies.
- The scripts use recorded CNN measurements, topological features, ZCP and NASGraph scores, and random-forest predictions. They do not train CNNs or require the image datasets. [GRAF refitting](graf/README.md) is optional. Standalone scripts for recalculating NASGraph and ZCP scores are in `upstream/` with separate requirements. ZCP recalculation additionally requires the training images in the Parquet format specified in `upstream/zcp/compute_zcp.py`.
