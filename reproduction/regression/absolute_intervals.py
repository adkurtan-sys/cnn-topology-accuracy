"""Reproduce the percentile bootstrap intervals in Supplementary Table S15."""

from argparse import ArgumentParser
from csv import DictReader, DictWriter
from math import isfinite
from pathlib import Path

import numpy as np


DATASETS = ('cifar10', 'cifar100', 'svhn')
RUNS = Path(__file__).resolve().parents[1] / 'data' / 'cnn_test_accuracy_by_seed.csv'
TRAINING_SEEDS = {11, 22, 33, 44, 55}
METRICS = ('rmse', 'mae', 'predictive_r2', 'spearman')
SEED = 20261216
REPETITIONS = 100_000


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(DictReader(file))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def holdout_targets():
    """Return the recorded percentage and exact rank target for each holdout row."""
    runs = {}
    for row in read_csv(RUNS):
        if row['split'] != 'holdout':
            continue
        key = row['dataset'], row['architecture_id']
        seed = int(row['seed'])
        accuracy = float(row['test_acc'])
        if not isfinite(accuracy) or not 0 <= accuracy <= 1:
            raise ValueError(f'Invalid accuracy for {key} at seed {seed}')
        hits = round(10_000 * accuracy)
        if abs(10_000 * accuracy - hits) >= .0005:
            raise ValueError(f'Accuracy inconsistent with 10,000 images for {key} at seed {seed}')
        by_seed = runs.setdefault(key, {})
        if seed in by_seed:
            raise ValueError(f'Duplicate seed {seed} for {key}')
        by_seed[seed] = (accuracy, hits)
    targets = {}
    for key, by_seed in runs.items():
        if by_seed.keys() != TRAINING_SEEDS:
            raise ValueError(f'Unexpected training seeds for {key}')
        accuracies, hits = zip(*by_seed.values())
        targets[key] = (100 * sum(accuracies) / len(accuracies), sum(hits))
    return targets


def rank_groups(vector):
    order = np.argsort(vector, kind='stable')
    first = np.r_[0, 1 + np.flatnonzero(np.diff(vector[order]))]
    return order, first, np.diff(np.r_[first, len(vector)])


def weighted_rank(weights, groups):
    order, first, sizes = groups
    counts = np.add.reduceat(weights[:, order], first, axis=1)
    ranks = counts.cumsum(axis=1) - .5 * counts
    result = np.empty(weights.shape)
    result[:, order] = ranks.repeat(sizes, axis=1)
    return result


def compute_weighted_metrics(measured, predicted, weights, hits):
    n = len(measured)
    assert np.all(weights.sum(axis=1) == n)
    error = predicted - measured
    sse = weights @ (error**2)
    null_sse = weights @ (measured**2) - (weights @ measured)**2 / n
    correlation_a = weighted_rank(weights, rank_groups(hits)) - n/2
    correlation_b = weighted_rank(weights, rank_groups(predicted)) - n/2
    rank_cross = (weights * correlation_a * correlation_b).sum(axis=1)
    rank_sse_a = (weights * correlation_a**2).sum(axis=1)
    rank_sse_b = (weights * correlation_b**2).sum(axis=1)
    spearman = rank_cross / np.sqrt(rank_sse_a * rank_sse_b)
    return np.column_stack((np.sqrt(sse/n), weights @ abs(error)/n, 1 - sse/null_sse, spearman))


def bootstrap(source):
    # The standalone fit has three metrics, with a fourth term for squared centered log degree.
    rows = [row for row in read_csv(source) if row['model'] == 'topology_three']
    assert len(rows) == 3*54
    targets = holdout_targets()
    if set(targets) != {(r['dataset'], r['architecture_id']) for r in rows}:
        raise ValueError('Holdout IDs do not match the CNN runs')
    rng = np.random.default_rng(SEED)
    result = []
    expected = {'cifar10': (0.726, 0.877), 'cifar100': (0.606, 0.839), 'svhn': (0.853, 0.854)}
    for dataset in DATASETS:
        subset = sorted((r for r in rows if r['dataset'] == dataset), key=lambda r: r['architecture_id'])
        assert len(subset) == 54
        assert len(set(r['architecture_id'] for r in subset)) == 54
        measured = np.asarray([float(r['observed_pct']) for r in subset])
        predicted = np.asarray([float(r['predicted_pct']) for r in subset])
        recorded, hits = zip(*(targets[dataset, r['architecture_id']] for r in subset))
        if not np.allclose(measured, recorded, rtol=0, atol=1e-10):
            raise ValueError(f'Observed percentages do not match the CNN runs for {dataset}')
        hits = np.asarray(hits)
        n = len(measured)
        ones = np.ones((1, n), dtype=int)
        point = compute_weighted_metrics(measured, predicted, ones, hits)[0]
        expected_rmse, expected_r2 = expected[dataset]
        assert round(point[0], 3) == expected_rmse and round(point[2], 3) == expected_r2
        empirical = []
        for batch in range(REPETITIONS // 2_000):
            weights = rng.multinomial(n, np.full(n, 1/n), size=2_000)
            result_batch = compute_weighted_metrics(measured, predicted, weights, hits)
            if batch == 0:
                for counts, values in zip(weights[:10], result_batch[:10]):
                    actual_rows = np.repeat(np.arange(n), counts)
                    reference = compute_weighted_metrics(
                        measured[actual_rows], predicted[actual_rows], ones, hits[actual_rows]
                    )[0]
                    assert np.allclose(values, reference, rtol=0, atol=1e-11)
            empirical.append(result_batch)
        draws = np.concatenate(empirical, axis=0)
        assert draws.shape == (REPETITIONS, 4) and np.all(np.isfinite(draws))
        lower, upper = np.quantile(draws, (.025, .975), axis=0, method='linear')
        result.append({'dataset': dataset, 'n_train': 162, 'n_holdout': n, **{
            key: {'value': float(value), 'lower': float(lo), 'upper': float(hi)}
            for key, value, lo, hi in zip(METRICS, point, lower, upper)
        }})
    return result


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output_directory', nargs='?', type=Path, default=Path(__file__).resolve().parent / 'generated',
                        help='directory containing predictions_162_54.csv made by reproduce.R')
    args = parser.parse_args()
    folder = args.output_directory
    results = bootstrap(folder / 'predictions_162_54.csv')
    rows = [{'dataset': row['dataset'], 'n_train': row['n_train'], 'n_holdout': row['n_holdout'],
             **{f'{metric}_{measure}': row[metric][measure] for metric in METRICS
                for measure in ('value', 'lower', 'upper')}} for row in results]
    output = folder / 'holdout_absolute_162_54.csv'
    write_csv(output, rows)
    print(output)
