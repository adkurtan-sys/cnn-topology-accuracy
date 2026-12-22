"""Reproduce holdout balance, accuracy summaries and cumulative training time."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from csv import DictReader, DictWriter
from math import sqrt
from pathlib import Path
from statistics import mean, stdev, variance

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("cifar10", "cifar100", "svhn")


def read_csv(name):
    with (ROOT / "data" / name).open(encoding="utf-8-sig", newline="") as stream:
        return list(DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        table = DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "generated" / "descriptives")
    args = parser.parse_args()
    runs = read_csv("cnn_test_accuracy_by_seed.csv")
    data = read_csv("architecture_features.csv")
    by_run = defaultdict(dict)
    for row in runs:
        key = (row["dataset"], row["architecture_id"], row["split"])
        if row["seed"] in by_run[key]:
            raise ValueError(f"Duplicate seed for {key}")
        by_run[key][row["seed"]] = 100 * float(row["test_acc"])

    architectures = defaultdict(list)
    training_seconds = defaultdict(list)
    for row in data:
        key = (row["dataset"], row["architecture_id"], row["split"])
        metrics = by_run.pop(key)
        if set(metrics) != {"11", "22", "33", "44", "55"}:
            raise ValueError(f"Unexpected training seeds for {key}")
        acc = list(metrics.values())
        if abs(mean(acc) - float(row["accuracy_pct"])) > 1e-10:
            raise ValueError(f"Recorded mean accuracy mismatch for {key}")
        architectures[row["dataset"]].append(acc)
        training_seconds[row["dataset"]].append(float(row["mean_training_time_s"]))
    if by_run or any(len(architectures[ds]) != 216 for ds in DATASETS):
        raise ValueError("Expected 216 architectures and five runs per dataset")
    ids = {ds: {r["architecture_id"] for r in data if r["dataset"] == ds and r["split"] == "holdout"} for ds in DATASETS}
    if len(ids[DATASETS[0]]) != 54 or any(ids[ds] != ids[DATASETS[0]] for ds in DATASETS[1:]):
        raise ValueError("The datasets must share the same 54 holdout architectures")

    balance = []
    held = [r for r in data if r["dataset"] == DATASETS[0] and r["split"] == "holdout"]
    for layer in (1, 2, 3):
        kernels = Counter(r[f"kernel{layer}"] for r in held)
        groups = Counter(r[f"groups{layer}"] for r in held)
        balance.append(dict(layer=f"Conv{layer}", kernel3=kernels["3"], kernel5=kernels["5"],
                            group1=groups["1"], group2=groups["2"], group4=groups["4"]))

    accuracy, timing = [], []
    for ds in DATASETS:
        samples = architectures[ds]
        means = [mean(r) for r in samples]
        accuracy.append(dict(dataset=ds, n_architectures=len(samples),
                             mean_accuracy_pct=mean(means), min_mean_accuracy_pct=min(means),
                             max_mean_accuracy_pct=max(means), sd_architecture_means_pp=stdev(means),
                             mean_within_architecture_sd_pp=mean(stdev(r) for r in samples),
                             rms_estimated_se_five_run_mean_pp=sqrt(mean(variance(r)/len(r) for r in samples))))
        timing.append(dict(dataset=ds, runs=5*len(samples), mean_run_seconds=mean(training_seconds[ds]),
                           cumulative_training_hours=5*sum(training_seconds[ds])/3600))

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "S01_holdout_balance.csv", balance)
    write_csv(args.output / "S18_test_accuracy_variability.csv", accuracy)
    write_csv(args.output / "training_cost.csv", timing)
    print(f"Validated {len(runs)} CNN runs and {len(data)} architecture-dataset records")
    print(f"Cumulative training hours: {sum(r['cumulative_training_hours'] for r in timing):.3f}")


if __name__ == "__main__":
    main()
