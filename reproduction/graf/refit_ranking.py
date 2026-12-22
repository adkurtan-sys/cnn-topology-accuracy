"""Refit and verify the adapted GRAF forests for 30-architecture, single-seed ranking."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from group_holdout.refit_forests import DATASETS, chain_features, group_by_dataset

SEEDS = (11, 22, 33, 44, 55)
RANKING_INPUTS = ROOT / "ranking" / "data"
PREDICTION_COLUMNS = ("dataset", "model", "repetition", "cnn_seed", "architecture_id",
                      "observed_pct", "predicted_pct")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Refit subset 1 for each dataset and all five CNN seeds.")
    parser.add_argument("--jobs", type=int, default=1, help="Number of independent fits to run concurrently.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        name = "refitted_ranking_smoke.csv.gz" if args.smoke else "refitted_ranking.csv.gz"
        args.output = ROOT / "generated" / "graf" / name
    if args.jobs < 1:
        parser.error("--jobs must be at least 1")
    archived_predictions = RANKING_INPUTS / "graf_holdout_predictions.csv.gz"
    if args.output.resolve() == archived_predictions.resolve():
        parser.error("--output must not overwrite the archived ranking predictions")
    if sklearn.__version__ != "1.7.2":
        raise SystemExit("Use scikit-learn 1.7.2 to replay the archived GRAF ranker.")

    settings = json.loads((RANKING_INPUTS / "graf_run_settings.json").read_text(encoding="utf-8"))["forest_params"]
    by_dataset = group_by_dataset(pd.read_csv(ROOT / "data" / "architecture_features.csv").to_dict("records"))
    reference = pd.DataFrame(by_dataset[DATASETS[0]]).set_index("architecture_id")
    features = chain_features(by_dataset[DATASETS[0]])
    development = reference.index[reference.split == "development"]
    holdout = reference.index[reference.split == "holdout"]
    holdout_index = reference.index.get_indexer(holdout)
    assert len(development) == 162 and len(holdout) == 54

    subsets = pd.read_csv(RANKING_INPUTS / "training_subsets_30.csv")
    assert len(subsets) == 3000 and set(subsets.repetition) == set(range(1, 101))
    selections = {}
    for repetition, group in subsets.groupby("repetition", sort=True):
        group = group.sort_values("position")
        identifiers = group.architecture_id
        assert identifiers.is_unique and len(group) == 30 and identifiers.isin(development).all()
        np.testing.assert_array_equal(group.position, np.arange(1, 31))
        selections[int(repetition)] = reference.index.get_indexer(identifiers)

    raw = pd.read_csv(ROOT / "data" / "cnn_test_accuracy_by_seed.csv")
    accuracy = {}
    observed = {}
    for dataset in DATASETS:
        frame = pd.DataFrame(by_dataset[dataset]).set_index("architecture_id")
        assert frame.index.equals(reference.index) and frame.split.equals(reference.split)
        single = raw[(raw.dataset == dataset) & (raw.split == "development")]
        labels = single.pivot(index="architecture_id", columns="seed", values="test_acc")
        assert set(labels.index) == set(development) and set(labels.columns) == set(SEEDS)
        assert np.isfinite(labels.to_numpy()).all()
        np.testing.assert_allclose(labels.loc[development].mean(axis=1) * 100,
                                   frame.loc[development, "accuracy_pct"], rtol=0, atol=1e-10)
        accuracy[dataset] = labels.reindex(reference.index) * 100
        observed[dataset] = frame.loc[holdout, "accuracy_pct"].to_numpy()

    archive = pd.read_csv(archived_predictions)
    keys = ["dataset", "repetition", "cnn_seed"]
    assert len(archive) == 81000 and set(archive.model) == {"graf"}
    assert not archive.duplicated(keys + ["architecture_id"]).any()
    archive = {key: group.set_index("architecture_id").loc[holdout] for key, group in archive.groupby(keys)}

    def fit(repetition, dataset):
        training = selections[repetition]
        training_features = features[training]
        active = np.ptp(training_features, axis=0) > 0
        training_features = training_features[:, active]
        test_features = features[holdout_index][:, active]
        results = []
        for seed in SEEDS:
            model = RandomForestRegressor(**settings)
            model.fit(training_features, accuracy[dataset][seed].to_numpy()[training])
            predicted = model.predict(test_features)
            recorded = archive[(dataset, repetition, seed)]
            np.testing.assert_allclose(observed[dataset], recorded.observed_pct, rtol=0, atol=1e-10)
            np.testing.assert_allclose(predicted, recorded.predicted_pct, rtol=0, atol=1e-9)
            results.append(pd.DataFrame(dict(
                dataset=dataset, model="graf", repetition=repetition, cnn_seed=seed,
                architecture_id=holdout, observed_pct=observed[dataset], predicted_pct=predicted)))
        return results

    repetitions = range(1, 2 if args.smoke else 101)
    with Parallel(n_jobs=args.jobs, prefer="threads") as parallel:
        results = parallel(delayed(fit)(repetition, dataset)
                           for repetition in repetitions for dataset in DATASETS)
    output = pd.concat([row for sample in results for row in sample], ignore_index=True)
    assert len(output) == len(repetitions) * len(DATASETS) * len(SEEDS) * len(holdout)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix == ".gz":
        with gzip.open(args.output, mode="wt", encoding="utf-8", newline="") as stream:
            output.to_csv(stream, columns=PREDICTION_COLUMNS, index=False, lineterminator="\n")
    else:
        output.to_csv(args.output, columns=PREDICTION_COLUMNS, index=False, lineterminator="\n")
    print(f"Verified {len(output) // len(holdout)} refitted GRAF forests ({len(output)} predictions): {args.output}")


if __name__ == "__main__":
    main()
