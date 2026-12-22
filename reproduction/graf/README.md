# Optional refitting of the adapted GRAF forests

The experiment adapts GRAF (Kadlecová et al., ICML 2024) to the four convolutional layers. The architecture is represented as a directed chain of five nodes and four edges; each edge is labelled with kernel size, group count and stride. The feature encoder produces operation counts, path and degree statistics on operation subsets. The 24,582 raw feature columns are encoded as float32, and constant columns are removed separately using each training partition.

The final forests use scikit-learn 1.7.2 with 100 trees, `random_state=20261209`, `max_features=128`, `n_jobs=1`, bootstrap sampling and squared-error splitting. The optional refit scripts use the same encoder as `group_holdout/refit_forests.py`. The recorded GRAF predictions provide numeric verification targets.

## Run from the package root

Install the optional forest dependencies:

```sh
python -m pip install -r group_holdout/requirements.txt
```

First test the scripts on one archived training selection per size or dataset:

```sh
python graf/refit_standard.py --smoke
python graf/refit_ranking.py --smoke
```

The complete refits are optional and take longer than evaluating stored predictions:

```sh
python graf/refit_standard.py --jobs 4
python graf/refit_ranking.py --jobs 4
python group_holdout/refit_forests.py
Rscript group_holdout/reproduce.R group_holdout/results group_holdout/results/refitted_forests.csv
```

- Standard learning-curve comparison (Table S10): 903 forests for 30, 50, 80 and 162 training architectures across the three datasets, fitted to five-run mean test accuracy.
- One-training ranking (Table 5): 1,500 forests fitted to one recorded test accuracy per training architecture for the 100 subsets, five CNN seeds and three datasets.
- Four-group exclusion (Table S9) and matched forests (Table S13): refits from the explicit group-count holdout partitions and their recorded responses.

The scripts compare refitted holdout predictions to the archived values. The standard and ranking refits write separate CSV.GZ output files in `generated/graf/`, with distinct smoke outputs. The group-exclusion refit writes `group_holdout/results/refitted_forests.csv`. The default complete statistical analysis uses the archived predictions, so the refits can be run independently to verify how those predictions were generated.

Original method: [Surprisingly Strong Performance Prediction with Neural Graph Features](https://proceedings.mlr.press/v235/kadlecova24a.html).
