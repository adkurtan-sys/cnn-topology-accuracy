"""Reconstruct GRAF features and refit the standard-split forests for Table S10."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from group_holdout.refit_forests import DATASETS, chain_features, group_by_dataset


SIZES = (30, 50, 80, 162)


def read_training_subsets(architectures):
    selections = pd.read_csv(ROOT / "regression" / "data" / "training_selections.csv")
    assert not selections.duplicated(["n_train", "repetition", "position"]).any()
    ids = pd.Index([row["architecture_id"] for row in architectures])
    development = np.array([row["split"] == "development" for row in architectures])
    holdout = np.array([row["split"] == "holdout" for row in architectures])
    assert int(development.sum()) == 162 and int(holdout.sum()) == 54
    assert np.logical_xor(development, holdout).all()

    samples = {}
    for (size, repetition), group in selections.groupby(["n_train", "repetition"]):
        ordered = group.sort_values("position")
        indices = ids.get_indexer(ordered["architecture_id"])
        assert len(indices) == len(set(indices)) == size
        assert (indices >= 0).all() and development[indices].all()
        np.testing.assert_array_equal(ordered["position"], np.arange(1, size + 1))
        samples[(size, repetition)] = indices

    assert set(samples) == {(n, rep) for n in SIZES
                            for rep in range(1, 2 if n == 162 else 101)}
    for rep in range(1, 101):
        assert set(samples[30, rep]) < set(samples[50, rep]) < set(samples[80, rep])
    return samples, holdout


def fit_sample(features, train, holdout, response):
    # Retain the archived training order and determine active features on training rows alone.
    train_features = features[train]
    active = np.ptp(train_features, axis=0) > 0
    forest = RandomForestRegressor(n_estimators=100, max_features=128,
                                   random_state=20261209, n_jobs=1)
    forest.fit(train_features[:, active], response[train])
    return forest.predict(features[holdout][:, active])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Refit repetition 1 for each size and dataset (12 forests).")
    parser.add_argument("--jobs", type=int, default=1, help="Number of concurrent independent fits.")
    parser.add_argument("--output", type=Path, help="Destination CSV or CSV.GZ outside the recorded input directory.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if sklearn.__version__ != "1.7.2":
        raise SystemExit("Use scikit-learn 1.7.2 from group_holdout/requirements.txt.")

    source = ROOT / "data" / "graf_learning_curve_predictions.csv.gz"
    name = "refitted_standard_smoke.csv.gz" if args.smoke else "refitted_standard.csv.gz"
    output = args.output or ROOT / "generated" / "graf" / name
    if output.resolve() == source.resolve():
        parser.error("Choose a separate output file to preserve the recorded predictions")

    # Pandas' default CSV parsing matches the archived fitting code.
    by_dataset = group_by_dataset(pd.read_csv(ROOT / "data" / "architecture_features.csv").to_dict("records"))
    architectures = by_dataset[DATASETS[0]]
    samples, holdout = read_training_subsets(architectures)
    holdout_ids = np.array([row["architecture_id"] for row in architectures])[holdout]
    targets = {ds: np.array([row["accuracy_pct"] for row in rows]) for ds, rows in by_dataset.items()}
    features = chain_features(architectures)

    references = pd.read_csv(source)
    ref_groups = {}
    for (ds, size, rep), rows in references.groupby(["dataset", "n_train", "repetition"]):
        ids = rows.set_index("architecture_id")
        assert ids.index.is_unique and set(ids.index) == set(holdout_ids)
        ref_groups[(ds, size, rep)] = ids.loc[holdout_ids].reset_index()
    tasks = [(ds, size, rep) for size in SIZES
             for rep in range(1, 2 if args.smoke or size == 162 else 101) for ds in DATASETS]

    def refit(task):
        ds, size, rep = task
        reference = ref_groups[task]
        response = targets[ds]
        predicted = fit_sample(features, samples[size, rep], holdout, response)
        np.testing.assert_allclose(response[holdout], reference["observed_pct"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(predicted, reference["predicted_graf_pct"], rtol=0, atol=1e-9,
                                   err_msg=f"GRAF prediction mismatch for {task}")
        result = reference.copy()
        result["predicted_graf_pct"] = predicted
        return result

    results = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for index, result in enumerate(pool.map(refit, tasks), start=1):
            results.append(result)
            if index % 30 == 0 or index == len(tasks):
                print(f"Verified {index}/{len(tasks)} GRAF fits", flush=True)

    predicted = pd.concat(results, ignore_index=True)[list(references.columns)]
    assert len(predicted) == 54 * len(tasks)
    output.parent.mkdir(parents=True, exist_ok=True)
    predicted.to_csv(output, index=False)
    # Preserve the separately recorded OLS comparator in the aligned output for convenience.
    squared = predicted.assign(
        se_graf=(predicted["predicted_graf_pct"] - predicted["observed_pct"]) ** 2,
        se_topology=(predicted["predicted_topology_pct"] - predicted["observed_pct"]) ** 2)
    per_fit = np.sqrt(squared.groupby(["dataset", "n_train", "repetition"])[["se_graf", "se_topology"]].mean())
    print(per_fit.groupby(["dataset", "n_train"]).mean().rename(
        columns={"se_graf": "GRAF RMSE (pp)", "se_topology": "Recorded OLS RMSE (pp)"}).round(6))
    print(f"Wrote {len(predicted)} verified holdout rows to {output}")


if __name__ == "__main__":
    main()
