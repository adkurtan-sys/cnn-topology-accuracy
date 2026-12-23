"""Reproduce Table S10 from matched holdout predictions.

The standalone OLS predictions include the square of log10 average degree
centered on the training sample. Each fit uses three graph metrics. The
adapted GRAF forest predictions use the original operation-level features.
"""
from argparse import ArgumentParser
from collections import defaultdict
from csv import DictReader, DictWriter
import gzip
from math import sqrt
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ('cifar10', 'cifar100', 'svhn')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'generated' / 'S10_graf_comparison.csv')
    args = parser.parse_args()
    fits = defaultdict(dict)
    with gzip.open(ROOT / 'data' / 'graf_learning_curve_predictions.csv.gz', mode='rt', encoding='utf-8', newline='') as stream:
        for row in DictReader(stream):
            key = (int(row['n_train']), row['dataset'], int(row['repetition']))
            arch = row['architecture_id']
            if arch in fits[key]:
                raise ValueError(f'Duplicate holdout ID {arch} for {key}')
            observed = float(row['observed_pct'])
            fits[key][arch] = tuple((float(row[f'predicted_{model}_pct']) - observed)**2 for model in ('topology','graf'))
    results = []
    for size in (30, 50, 80, 162):
        reps = 1 if size == 162 else 100
        for dataset in DATASETS:
            scores = []
            for rep in range(1, reps+1):
                squared = list(fits.pop((size,dataset,rep)).values())
                if len(squared) != 54:
                    raise ValueError(f'Expected 54 aligned predictions for {dataset} {size} {rep}')
                scores.append(tuple(sqrt(mean(col)) for col in zip(*squared)))
            topology, graf = (mean(values) for values in zip(*scores))
            results.append(dict(dataset=dataset, n_train=size, n_repetitions=reps,
                                topology_ols_rmse_pp=topology, graf_rf_rmse_pp=graf))
    if fits:
        raise ValueError('Unexpected additional fits')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w',encoding='utf-8',newline='') as stream:
        table = DictWriter(stream, fieldnames=list(results[0]), lineterminator='\n')
        table.writeheader()
        table.writerows(results)
    print(f'Reproduced {len(results)} rows for Table S10')


if __name__ == '__main__':
    main()
