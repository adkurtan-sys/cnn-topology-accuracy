# CNN topology and test accuracy

Data and code for **Predicting the Accuracy of Convolutional Neural Networks
Using Topological Metrics of Neuron-Level Graphs** by Admir Kurtanović and
Markus Schatten.

## Revised manuscript

**[Browse all 23 tables](reproduction/reference/README.md)** ·
[Download the repository as a ZIP](https://github.com/adkurtan-sys/cnn-topology-accuracy/archive/refs/heads/main.zip) ·
[Read the reproduction guide](reproduction/README.md)

| Results | View the tables | Recompute in RStudio | Software |
| --- | --- | --- | --- |
| Main manuscript | [Tables 1–5](reproduction/reference/README.md#main-manuscript) | [Main_Tables.R](reproduction/Main_Tables.R) | Base R |
| Supplementary Materials | [Tables S1–S18](reproduction/reference/README.md#supplementary-materials) | [Supplementary_Tables.R](reproduction/Supplementary_Tables.R) | R, Python with NumPy, Node.js |

1. Extract the ZIP or clone the repository. Open [CNN_Tables.Rproj](reproduction/CNN_Tables.Rproj) in RStudio.
2. Open either script above and click **Source**. For the supplementary analysis, first follow the [software setup](reproduction/README.md#supplementary-analysis-setup).
3. The main script opens [Table 2](reproduction/reference/Table_2.csv) automatically. Use `View(Table_2)` to reopen it or select any of the five tables in the Environment pane. The supplementary script opens Table S1.

Each script checks the displayed values and labels against the English reference
tables before writing its CSV files. For an example, compare the Spearman
correlations in [Table 5](reproduction/reference/Table_5.csv) with the first
number in each metric pair in [Table S11](reproduction/reference/Table_S11.csv).

## Data and analysis

The study compares 216 related CNN architectures on CIFAR-10, CIFAR-100 and
SVHN. The convolutional layers have 16, 32, 64 and 128 filters and strides of
1, 1, 2 and 1. Conv0 uses a 3 × 3 kernel. Each of Conv1–Conv3 independently
uses a 3 × 3 or 5 × 5 kernel and one, two or four groups.

Python maps each architecture from the input through Conv3 to a neuron-level
graph and computes average degree, normalized degree entropy and degree
assortativity. The R analyses read these [features](reproduction/data/architecture_features.csv)
and the [3,240 recorded test accuracies](reproduction/data/cnn_test_accuracy_by_seed.csv).
In every regression with topology, the three graph metrics enter as four
terms. The model includes the centered base-10 logarithm of average degree,
its square, normalized degree entropy and degree assortativity. See the
[regression guide](reproduction/regression/README.md#topological-model-terms)
for centering, cross-validation and the exploratory status of the revised
regressions on the original holdout set.

The table scripts also use stored proxy scores and random-forest predictions.
They run without image downloads, GPU access or CNN retraining.

| Research task | Code and documentation |
| --- | --- |
| Identify variables, units and training seeds | [Data inventory](reproduction/DATA.md) |
| Fit regression models and estimate uncertainty | [Regression and validation](reproduction/regression/README.md) |
| Evaluate the four-group holdouts | [Layer-specific and combined splits](reproduction/group_holdout/README.md) |
| Rank architectures and handle ties | [Ranking analysis](reproduction/ranking/README.md) |
| Refit random forests | [GRAF instructions](reproduction/graf/README.md) |
| Recalculate initialization scores | [ZCP](reproduction/upstream/zcp/compute_zcp.py) and [NASGraph](reproduction/upstream/nasgraph/compute_nasgraph.py) |

## Optional experiments

**Map the 216 CNNs and compute their metrics.** Run the following command from
the repository root with TensorFlow, NumPy and NetworKit. The script fetches
the [pinned mapper](https://github.com/adkurtan-sys/keras-cnn-to-graph/tree/f1cfec7348f46b202543db2c8030af155cfc1d2a)
on its first run. It checks node and edge counts and times mapping and metric
computation separately. See the [benchmark guide](benchmark/README_benchmark_216.md)
for prerequisites, output files and the single-model test.

```sh
python benchmark/benchmark_216_topology.py --output benchmark/new_run1
```

**Train the CNNs.** The [training guide](training/README.md) explains how to
obtain the image datasets, prepare assignments, run the ten workers and merge
the results. The repository includes architecture-level measurements. Original
image files, trained weights, complete worker logs and the historical GPU
environment are excluded. New training and timing results depend on the
hardware and software.

## Verification and earlier materials

Run the offline checks from the repository root with NumPy, pandas and openpyxl
installed. The [validation record](VALIDATION.md) distinguishes these checks
from the full statistical runs.

```sh
python -m unittest discover -s tests -v
```

The [historical Excel analysis](analysis/README.md) uses an earlier model
specification. Its workbooks also supply split assignments to the training
merge utility. The [original notebook](notebooks/README.md) and
[original file manifest](source_manifest.csv) document the earlier workflow.
Use [reproduction/](reproduction/README.md) for all results in the revised paper.

No code or data reuse license has been assigned to this release. Third-party
datasets and the external graph mapper retain their respective terms.
