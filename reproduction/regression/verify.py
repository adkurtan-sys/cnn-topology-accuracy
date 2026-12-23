"""Compare the regenerated results with archived values used in the supplement."""

from argparse import ArgumentParser
from csv import DictReader
from pathlib import Path


HERE = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(DictReader(stream))


def verify(folder):
    reference = read(HERE / 'data' / 'reference_values.csv')
    tables = {}
    for check in reference:
        key = check['file'], check['key_columns']
        if key not in tables:
            rows = read(folder / key[0])
            keys = key[1].split('|')
            lookup = {'|'.join(row[name] for name in keys): row for row in rows}
            if len(lookup) != len(rows):
                raise ValueError(f'Nonunique keys in {key[0]}')
            tables[key] = lookup
        actual = float(tables[key][check['key']][check['column']])
        expected = float(check['value'])
        tolerance = float(check['absolute_tolerance'])
        if not abs(actual - expected) <= tolerance:
            raise ValueError(f"{check['file']} | {check['key']} | {check['column']}: {actual} != {expected}")
    selections = read(folder / 'nested_cv_selections.csv')
    if len(selections) != 300 or {row['selected_model'] for row in selections} != {'broad_architecture'}:
        raise ValueError('Unexpected architecture selections in nested CV')
    keys = {(ds, rep, fold) for ds in ('cifar10', 'cifar100', 'svhn')
            for rep in range(1, 21) for fold in range(1, 6)}
    observed = {(r['dataset'], int(r['outer_repetition']), int(r['outer_fold'])) for r in selections}
    if observed != keys:
        raise ValueError('Unexpected outer cross-validation folds')
    coefficients = read(folder / 'coefficients_162.csv')
    terms = {'log_degree', 'log_degree_squared', 'entropy', 'assortativity'}
    family = [r for r in coefficients if r['term'] in terms]
    if len(family) != 72 or any(not r['p_holm_topology_family'] for r in family):
        raise ValueError('Expected 72 Holm-adjusted tests of topological terms')
    print(f'Verified {len(reference)} numerical values, 300 nested architectural selections '
          'and 72 topological coefficients.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('output_directory', nargs='?', type=Path, default=HERE / 'generated')
    verify(parser.parse_args().output_directory)
