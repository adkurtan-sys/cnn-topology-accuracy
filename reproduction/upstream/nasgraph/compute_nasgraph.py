"""Apply the NASGraph forward-response rule to the grouped CNN backbones."""

from functools import lru_cache
from pathlib import Path
from time import perf_counter
import argparse
import json

import networkx as nx
import numpy as np
import pandas as pd
import torch
from scipy.stats import kendalltau, rankdata, spearmanr
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent
INPUTS = HERE.parents[1] / 'data/architecture_features.csv'
DATASETS = ('cifar10', 'cifar100', 'svhn')
SEEDS = (11, 22, 33)
METRICS = ('average_degree', 'density', 'resilience', 'wedge_count')


@lru_cache(maxsize=None)
def spatial_windows(size, width, stride):
    """Group output positions with the same in-bounds kernel elements (SAME)."""
    out_size = (size + stride - 1) // stride
    total_pad = max(0, (out_size - 1) * stride + width - size)
    lo, hi = total_pad // 2, total_pad - total_pad // 2
    starts = np.arange(out_size) * stride - lo
    positions = starts[:, None] + np.arange(width)
    valid = (positions >= 0) & (positions < size)
    mask = (valid[:, None, :, None] & valid[None, :, None, :]).reshape(-1, width * width)
    patterns, counts = np.unique(mask, axis=0, return_counts=True)
    return out_size, (lo, hi, lo, hi), patterns.astype(float), counts


def layer_response(weights, size, stride, groups):
    """Summed ReLU output for each one-channel all-ones input, for each output channel."""
    out_channels, in_per_group, width, _ = weights.shape
    out_size, _, masks, counts = spatial_windows(size, width, stride)
    preactivation = weights.reshape(-1, width * width) @ masks.T
    local = (np.maximum(preactivation, 0) @ counts).reshape(out_channels, in_per_group)
    response = np.zeros((in_per_group * groups, out_channels))
    out_per_group = out_channels // groups
    for group in range(groups):
        src = slice(group * in_per_group, (group + 1) * in_per_group)
        dst = slice(group * out_per_group, (group + 1) * out_per_group)
        response[src, dst] = local[dst].T
    return response, out_size


def verify_convolution(weights, size, stride, groups, computed):
    in_channels = weights.shape[1] * groups
    width = weights.shape[-1]
    out_size, padding, _, _ = spatial_windows(size, width, stride)
    probes = torch.eye(in_channels, dtype=torch.float64)[:, :, None, None].expand(-1, -1, size, size)
    with torch.inference_mode():
        convolved = F.conv2d(F.pad(probes, padding), torch.from_numpy(weights), stride=stride, groups=groups)
        assert convolved.shape[-2:] == (out_size, out_size)
        direct = convolved.relu().sum(dim=(2, 3)).numpy()
    np.testing.assert_allclose(direct, computed, rtol=1e-11, atol=1e-9)
    np.testing.assert_array_equal(direct > 0, computed > 0)


def graph_metrics(adjacencies):
    channels = [adjacencies[0].shape[0], *(a.shape[1] for a in adjacencies)]
    indegree = np.concatenate([np.zeros(channels[0], dtype=int), *(a.sum(0) for a in adjacencies)])
    outdegree = np.concatenate([*(a.sum(1) for a in adjacencies), np.zeros(channels[-1], dtype=int)])
    n = sum(channels)
    m = int(indegree.sum())
    k = indegree + outdegree
    assert m == outdegree.sum() and m > 0
    return dict(n_nodes=n, n_edges=m, average_degree=2 * m / n, density=m / (n * (n - 1)),
                resilience=float(indegree @ outdegree / m), wedge_count=int((k * (k - 1) // 2).sum()))


def verify_graph(adjacencies, metrics):
    widths = [adjacencies[0].shape[0], *(a.shape[1] for a in adjacencies)]
    graph = nx.DiGraph()
    graph.add_nodes_from((layer, j) for layer, width in enumerate(widths) for j in range(width))
    for layer, adjacency in enumerate(adjacencies):
        graph.add_edges_from(((layer, int(i)), (layer + 1, int(j))) for i, j in zip(*np.where(adjacency)))
    assert graph.number_of_nodes() == metrics['n_nodes'] and graph.number_of_edges() == metrics['n_edges']
    assert nx.is_directed_acyclic_graph(graph)
    np.testing.assert_allclose(nx.density(graph), metrics['density'])
    np.testing.assert_allclose(np.mean([degree for _, degree in graph.degree()]), metrics['average_degree'])
    resilience = sum(graph.in_degree(v) * graph.out_degree(v) for v in graph) / graph.number_of_edges()
    np.testing.assert_allclose(resilience, metrics['resilience'])
    assert sum(k * (k - 1) // 2 for _, k in graph.degree()) == metrics['wedge_count']


def compute_scores(architectures):
    scores = []
    checked = set()
    for architecture_id, row in architectures.iterrows():
        architecture_number = int(architecture_id.removeprefix('A'))
        for seed in SEEDS:
            adjacencies = []
            size, in_channels = 32, 3
            for layer in range(4):
                width, groups, stride, out_channels = (
                    int(row[f'{field}{layer}']) for field in ('kernel', 'groups', 'stride', 'filters'))
                assert in_channels % groups == 0 and out_channels % groups == 0
                rng = np.random.default_rng([seed, architecture_number, layer])
                weights = rng.standard_normal((out_channels, in_channels // groups, width, width))
                response, out_size = layer_response(weights, size, stride, groups)
                key = (layer, width, groups, stride)
                if key not in checked:
                    verify_convolution(weights, size, stride, groups, response)
                    checked.add(key)
                adjacencies.append(response > 0)
                size, in_channels = out_size, out_channels
            metrics = graph_metrics(adjacencies)
            if architecture_number in (1, 216) and seed == SEEDS[0]:
                verify_graph(adjacencies, metrics)
            scores.append(dict(architecture_id=architecture_id, split=row.split, initialization_seed=seed,
                               **metrics, **{f'conv{i}_edges': int(a.sum()) for i, a in enumerate(adjacencies)}))
    print(f'Verified the response calculation against PyTorch for {len(checked)} layer configurations.')
    return pd.DataFrame(scores)


def main():
    torch.set_num_threads(4)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, default=INPUTS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(args.inputs)
    fields = ['split', *(f'{field}{i}' for field in ('kernel', 'groups', 'stride', 'filters') for i in range(4))]
    tables = {ds: source[source.dataset == ds].set_index('architecture_id').sort_index() for ds in DATASETS}
    architectures = tables[DATASETS[0]][fields]
    assert architectures.index.is_unique and len(architectures) == 216
    assert architectures.split.value_counts().to_dict() == {'development': 162, 'holdout': 54}
    for table in tables.values():
        pd.testing.assert_frame_equal(table[fields], architectures)
        np.testing.assert_allclose(table.accuracy_pct, table.mean_test_acc * 100, rtol=0, atol=1e-10)

    started = perf_counter()
    scores = compute_scores(architectures)
    print(f'Computed and checked {len(scores)} initialized graphs in {perf_counter() - started:.2f} s.')
    n_nodes = 243
    assert scores.n_nodes.eq(n_nodes).all() and len(scores) == 216 * len(SEEDS)
    scores.to_csv(args.output / 'scores_per_initialization.csv', index=False)
    averaged = scores.groupby(['architecture_id', 'split'], as_index=False)[
        ['n_edges', 'resilience', 'wedge_count']].mean()
    # Derive both scores from the same integer edge totals so equal totals remain ties.
    averaged['average_degree'] = 2 * averaged.n_edges / n_nodes
    averaged['density'] = averaged.n_edges / (n_nodes * (n_nodes - 1))
    averaged.to_csv(args.output / 'scores_mean3.csv', index=False)

    rank_rows, correlation_rows = [], []
    holdout = averaged[averaged.split == 'holdout'].set_index('architecture_id')
    assert len(holdout) == 54
    for ds, table in tables.items():
        reference = table.loc[holdout.index, 'accuracy_pct']
        assert set(reference.index) == set(table[table.split == 'holdout'].index)
        # Each percentage is the mean over 5 x 10,000 test predictions.
        # Rank the integer totals so numerically equal outcomes stay tied.
        hits = np.rint(reference * 500).astype(np.int64)
        np.testing.assert_allclose(hits / 500, reference, rtol=0, atol=3e-6)
        ranking_metrics = holdout[list(METRICS)].assign(neuron_average_degree=table.loc[holdout.index, 'avg_degree'])
        for name in ranking_metrics.columns:
            values = ranking_metrics[name]
            rho = spearmanr(values, hits).statistic
            np.testing.assert_allclose(rho, np.corrcoef(rankdata(values), rankdata(hits))[0, 1], atol=1e-12)
            correlation_rows.append(dict(dataset=ds, method=name, n_holdout=len(reference),
                                         spearman_rho=rho, kendall_tau=kendalltau(values, hits).statistic,
                                         distinct_scores=values.nunique()))
        rank_rows.append(ranking_metrics.assign(dataset=ds, observed_pct=reference).reset_index())
    summary = pd.DataFrame(correlation_rows)
    summary.to_csv(args.output / 'holdout_ranking_summary.csv', index=False)
    pd.concat(rank_rows, ignore_index=True).to_csv(args.output / 'holdout_scores_and_labels.csv', index=False)
    (args.output / 'run.json').write_text(json.dumps(dict(
        seeds=SEEDS, n_architectures=216, n_holdout=54, input_shape=[3, 32, 32],
        graph='243 nodes, input channels and Conv0 through Conv3, directed adjacent-layer edges',
        initialization='Independent standard-normal kernel weights per CNN, seed and layer; zero bias',
        edge_rule='Positive sum of spatial ReLU responses to all-ones probe in one input channel',
        mapping='Original layer widths, grouping, strides and Keras SAME padding; all channels retained',
        score_aggregation='Average scores over three initializations before ranking',
        reference='Correct classifications across five runs on 10,000 test images each',
        article='10.1002/advs.202516574', source='https://github.com/Zhenhan-Huang/NASGraph-Public'),
        indent=2) + '\n')
    print(summary.pivot(index='method', columns='dataset', values='spearman_rho').round(5).to_string())


if __name__ == '__main__':
    main()
