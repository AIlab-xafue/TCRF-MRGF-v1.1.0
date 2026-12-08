"""Reproduce the GAT sensitivity configurations with the shared training engine."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from supplement_utils import KEYS, ROOT, SEEDS, prediction_frame, read, read_json, scored

sys.path.insert(0, str(ROOT))
from src.training import train_model as runner


QUANTILES = (5, 8, 10, 12, 15)
CONFIGS = ('M0_BASE', 'M1_TCRF_ONLY', 'M2_GRAPH_ONLY', 'M3_FULL')
LABELS = ROOT/'data/distress_sensitivity'


def assets(q):
    protocol = read_json(ROOT/'configs/distress_sensitivity.json')
    schema = read_json(ROOT/'data/metadata/feature_schema.json')
    assert schema['formal_seeds'] == list(SEEDS)
    labels = read(LABELS/f'labels_q{q:02}.csv')
    counts = labels.groupby('split').distress_label.sum().to_dict()
    assert len(labels) == 3504 and counts == protocol['positive_counts'][f'Q{q:02}']
    nodes = read(ROOT/'data/model_input/node_features.csv')
    pd.testing.assert_frame_equal(labels[KEYS+['split']], nodes[KEYS+['split']], check_exact=True)
    graph = read(ROOT/'data/graph/joint_edges.csv')
    inputs = {}
    for number, name in enumerate(CONFIGS):
        x = nodes.copy()
        if number in (0, 2):
            x[schema['tcrf_features']] = 0.
        inputs[name] = (name, x, graph if number >= 2 else graph.iloc[:0])
    return labels, schema, inputs, protocol['batch_hashes']


def run_one(out, item, labels, schema, expected_hashes, seed):
    calls = []
    metadata = {}
    original_metrics = runner.metrics
    original_batch = runner.batches_from

    def capture(actual, probability, threshold):
        result = original_metrics(actual, probability, threshold)
        calls.append((actual.copy(), probability.copy(), threshold, result))
        return result

    def checked_batch(*args):
        batches, frames, hashes = original_batch(*args)
        assert hashes == expected_hashes
        metadata.update(frames)
        return batches, frames, hashes

    with patch.object(runner, 'metrics', capture), patch.object(runner, 'batches_from', checked_batch):
        runner.run_configurations([item], labels, {**schema, 'formal_seeds': [seed]}, out)
    assert len(calls) == 92
    grid = pd.DataFrame([{'threshold': threshold, **row} for _, _, threshold, row in calls[:-1]])
    np.testing.assert_array_equal(grid.threshold, np.arange(5, 96)/100)
    grid.to_csv(out/'validation_grid.csv', index=False)
    actual, prob, lock, _ = calls[-1]
    for split, (truth, probabilities, _, _) in [('Valid', calls[0]), ('Test', calls[-1])]:
        prediction_frame(metadata[split], truth, probabilities, lock).to_csv(out/f'{split.lower()}_predictions.csv', index=False)
    checkpoint = torch.load(out/f'{item[0]}_seed_{seed}.pt', map_location='cpu', weights_only=True)
    assert checkpoint['threshold'] == lock
    return {'threshold': lock, 'best_epoch': checkpoint['best_epoch'], **scored(actual, prob, lock)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--quantiles', type=int, nargs='+', choices=QUANTILES, default=[8, 12])
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    if len(set(args.quantiles)) != len(args.quantiles) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Quantile and seed values must be unique')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    results = []
    for q in args.quantiles:
        labels, schema, inputs, hashes = assets(q)
        n_pos = int(labels.loc[labels.split.eq('Train'), 'distress_label'].sum())
        for i, name in enumerate(CONFIGS):
            for seed in args.seeds:
                folder = args.output/f'Q{q:02}'/f'M{i}'/f'seed_{seed}'
                row = run_one(folder, inputs[name], labels, schema, hashes[f'M{i}'], seed)
                results.append({'definition': f'Q{q:02}', 'configuration': f'M{i}', 'seed': seed,
                                'train_positive_n': n_pos, 'positive_weight': (2336-n_pos)/n_pos, **row})
                pd.DataFrame(results).to_csv(args.output/'per_seed_results.csv', index=False)
                print(f'Q{q:02} M{i} seed {seed} complete', flush=True)


if __name__ == '__main__':
    main()
