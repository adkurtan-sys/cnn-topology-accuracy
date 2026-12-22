"""Refit the adapted GRAF and matched topology forests for the group-count-4 splits."""

import argparse
import csv
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor


HERE = Path(__file__).resolve().parent
DATASETS = ("cifar10", "cifar100", "svhn")
LAYERS = ("Conv1", "Conv2", "Conv3")
TOPOLOGY = ("avg_degree", "normalized_degree_entropy", "assortativity_coefficient")
OPERATIONS = ("kernel", "groups", "stride")
OUTPUT_COLUMNS = ("dataset", "layer", "architecture_id", "observed_pct", "graf_rf", "topology_rf")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def group_by_dataset(rows):
    grouped = {dataset: sorted((row for row in rows if row["dataset"] == dataset),
                               key=lambda row: row["architecture_id"]) for dataset in DATASETS}
    ids = [row["architecture_id"] for row in grouped[DATASETS[0]]]
    assert len(set(ids)) == len(ids) == 216
    for other in DATASETS[1:]:
        for first, second in zip(grouped[DATASETS[0]], grouped[other], strict=True):
            shared = ("architecture_id", *TOPOLOGY,
                      *(f"{field}{layer}" for layer in range(4) for field in OPERATIONS))
            assert all(first[field] == second[field] for field in shared)
    return grouped


def chain_features(architectures):
    """Apply the study's GRAF adaptation to a four-edge chain."""
    vocabulary = list(product((3, 5), (1, 2, 4), (1, 2)))
    label_to_id = {operation: index for index, operation in enumerate(vocabulary)}
    labels = np.array([[label_to_id[tuple(int(row[f"{field}{layer}"]) for field in OPERATIONS)]
                        for layer in range(4)] for row in architectures])
    active_subsets = [subset for size in range(1, len(vocabulary) + 1)
                      for subset in combinations(range(len(vocabulary)), size)]
    membership = np.zeros((len(active_subsets), len(vocabulary)), dtype=bool)
    for i, subset in enumerate(active_subsets):
        membership[i, list(subset)] = True
    allowed = membership[:, labels]
    path_exists = allowed.all(axis=-1)
    avg_degree = allowed.sum(axis=-1) / 5
    operation_counts = (labels[:, :, None] == np.arange(len(vocabulary))).sum(axis=1)
    subset_features = np.stack([
        np.where(path_exists, 4, 6), np.where(path_exists, 4, -1),
        allowed[:, :, 0], allowed[:, :, -1], avg_degree, avg_degree,
    ], axis=-1).transpose(1, 0, 2).reshape(len(labels), -1)
    return np.column_stack([operation_counts, subset_features]).astype(np.float32)


def fit_forest(features, test, response):
    active = np.ptp(features[~test], axis=0) > 0
    forest = RandomForestRegressor(n_estimators=100, max_features=128, random_state=20261209, n_jobs=1)
    forest.fit(np.ascontiguousarray(features[~test][:, active]), response[~test])
    return forest.predict(np.ascontiguousarray(features[test][:, active]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=HERE / "results" / "refitted_forests.csv")
    output = parser.parse_args().output
    if sklearn.__version__ != "1.7.2":
        raise SystemExit("Use scikit-learn 1.7.2 to replay the archived forests.")

    by_dataset = group_by_dataset(pd.read_csv(HERE / "inputs" / "model_inputs.csv").to_dict("records"))
    architectures = by_dataset[DATASETS[0]]
    ids = np.array([row["architecture_id"] for row in architectures])
    groups = np.array([[int(row[f"groups{i}"]) for i in range(1, 4)] for row in architectures])
    test_masks = {name: groups[:, i] == 4 for i, name in enumerate(LAYERS)}
    test_masks["Conv1-3"] = np.any(groups == 4, axis=1)
    assert [int(mask.sum()) for mask in test_masks.values()] == [72, 72, 72, 152]

    graf = chain_features(architectures)
    topology = np.array([[float(row[key]) for key in TOPOLOGY] for row in architectures])
    topology[:, 0] = np.log10(topology[:, 0])
    topology = topology.astype(np.float32)
    archive = {(row["dataset"], row["layer"], row["architecture_id"]): row
               for row in read_csv(HERE / "inputs" / "recorded_forests.csv")}
    rows = []
    for dataset in DATASETS:
        y = np.array([float(row["accuracy_pct"]) for row in by_dataset[dataset]])
        for layer, test in test_masks.items():
            graf_values = fit_forest(graf, test, y)
            topology_values = fit_forest(topology, test, y) if layer in LAYERS else [""] * int(test.sum())
            for arch, measured, graf_pred, topology_pred in zip(ids[test], y[test], graf_values, topology_values, strict=True):
                row = dict(dataset=dataset, layer=layer, architecture_id=arch, observed_pct=measured,
                           graf_rf=graf_pred, topology_rf=topology_pred)
                reference = archive[(dataset, layer, arch)]
                columns = ("observed_pct", "graf_rf", "topology_rf") if layer in LAYERS else ("observed_pct", "graf_rf")
                np.testing.assert_allclose([row[col] for col in columns], [float(reference[col]) for col in columns],
                                           rtol=0, atol=1e-9)
                rows.append(row)
    assert len(rows) == len(archive)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(destination, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Verified refitted predictions for {len(rows)} architecture/split/dataset rows: {output}")


if __name__ == "__main__":
    main()
