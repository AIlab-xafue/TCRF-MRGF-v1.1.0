"""Reproduce the paired Finance-only and TCRF configurations for seven predictors."""

import argparse
import copy
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from supplement_utils import KEYS, ROOT, SEEDS, SPLITS, prediction_frame, read, read_json, scored, write_json

sys.path.insert(0, str(ROOT))
from src.models.baselines import classic_fit, mlp_fit, probability, threshold_grid
from src.training.sequence_selection import selector
from src.training.training_utils import seed_all


STATIC = ('LR', 'SVM', 'XGBoost', 'MLP')
TEMPORAL = ('1D-CNN', 'LSTM', 'GRU')
DATA = ROOT/'data/cross_model_transfer'


class CNN(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.c = nn.Conv1d(width, 32, 2)
        self.d = nn.Dropout(.3)
        self.o = nn.Linear(32, 1)

    def forward(self, inputs):
        encoded = self.d(F.relu(self.c(inputs.transpose(1, 2))))
        return self.o(F.adaptive_avg_pool1d(encoded, 1).squeeze(-1)).squeeze(-1)


class RNN(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.r = kind(width, 32, 1, batch_first=True)
        self.d = nn.Dropout(.3)
        self.o = nn.Linear(32, 1)

    def forward(self, inputs):
        return self.o(self.d(self.r(inputs)[0][:, -1])).squeeze(-1)


def static_inputs(tcrf):
    schema = read_json(ROOT/'data/metadata/feature_schema.json')
    labels = read(ROOT/'data/metadata/labels.csv')
    node = read(ROOT/'data/model_input/node_features.csv')
    pd.testing.assert_frame_equal(labels[KEYS+['split']], node[KEYS+['split']], check_exact=True)
    columns = schema['finance_features'] + (schema['tcrf_features'] if tcrf else [])
    frames = {name: labels.loc[labels.split.eq(name)] for name in SPLITS}
    matrices = {name: node.loc[labels.split.eq(name), columns].to_numpy(dtype=np.float64) for name in SPLITS}
    return frames, matrices


def temporal_inputs(tcrf):
    labels = read(DATA/'common_labels.csv')
    with np.load(DATA/'common_sequences.npz', allow_pickle=False) as file:
        for key in [*KEYS, 'split']:
            np.testing.assert_array_equal(file[key], labels[key].to_numpy())
        arrays = file['finance_sequence']
        if tcrf:
            arrays = np.concatenate([arrays, file['risk_sequence']], axis=-1)
    assert arrays.shape == (3066, 4, 27 if tcrf else 25)
    frames = {name: labels.loc[labels.split.eq(name)] for name in SPLITS}
    matrices = {name: torch.from_numpy(arrays[labels.split.eq(name).to_numpy()]) for name in SPLITS}
    return frames, matrices


def fit_temporal(name, arrays, targets, seed, weight):
    seed_all(seed)
    width = arrays['Train'].shape[-1]
    model = CNN(width) if name == '1D-CNN' else RNN(nn.LSTM if name == 'LSTM' else nn.GRU, width)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0001)
    y = {split: torch.tensor(label, dtype=torch.float32) for split, label in targets.items()}
    pw = torch.tensor([weight], dtype=torch.float32)
    best = None
    history = []
    for epoch in range(1, 301):
        model.train()
        optimizer.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(arrays['Train']), y['Train'], pos_weight=pw)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(arrays['Valid'])
            valid_loss = float(F.binary_cross_entropy_with_logits(logits, y['Valid'], pos_weight=pw))
            valid = torch.sigmoid(logits).numpy()
        t, key = selector(targets['Valid'], valid, historical=True)
        selected = best is None or key > best[0]
        if selected:
            best = key, epoch, valid_loss, copy.deepcopy(model.state_dict())
        history.append({'epoch': epoch, 'train_weighted_bce': float(loss.detach()), 'valid_weighted_bce': valid_loss,
                        'checkpoint_threshold': t, 'checkpoint_improved': selected})
        if epoch - best[1] >= 30:
            break
    model.load_state_dict(best[3])
    with torch.no_grad():
        validation_prob = 1/(1+np.exp(-model(arrays['Valid']).double().numpy()))
    threshold, _ = selector(targets['Valid'], validation_prob)
    return model, validation_prob, threshold, {'best_epoch': best[1], 'best_valid_loss': best[2]}, pd.DataFrame(history)


def run_one(folder, name, frames, arrays, seed, enabled):
    folder.mkdir(parents=True)
    y = {split: frame.distress_label.to_numpy(dtype=np.int64) for split, frame in frames.items()}
    assert [len(y[name]) for name in SPLITS] == ([2336, 584, 584] if name in STATIC else [1898, 584, 584])
    weight = float((y['Train'] == 0).sum()/y['Train'].sum())
    if name in TEMPORAL:
        model, valid, cutoff, health, history = fit_temporal(name, arrays, y, seed, weight)
    else:
        if name == 'MLP':
            model, valid, health, history = mlp_fit(arrays['Train'], y['Train'], arrays['Valid'], y['Valid'], seed, weight)
        else:
            model, valid, health, history = classic_fit(name, arrays['Train'], y['Train'], arrays['Valid'], seed, weight, {})
        cutoff, _, grid = threshold_grid(y['Valid'], valid)
        grid.to_csv(folder/'validation_grid.csv', index=False)
    if history is not None:
        history.to_csv(folder/'training_history.csv', index=False)
    config = 'plus_tcrf' if enabled else 'finance_only'
    record = {'model': name, 'configuration': config, 'seed': seed, 'train_n': len(y['Train']),
              'positive_weight': weight, 'threshold': cutoff, 'threshold_split': 'Valid', **health}
    if isinstance(model, nn.Module):
        torch.save({**record, 'state_dict': model.state_dict()}, folder/'checkpoint.pt')
    write_json(folder/'validation_selection.json', record)
    prediction_frame(frames['Valid'], y['Valid'], valid, cutoff).to_csv(folder/'valid_predictions.csv', index=False)
    if name in TEMPORAL:
        with torch.no_grad():
            test = 1/(1+np.exp(-model(arrays['Test']).double().numpy()))
    else:
        test = probability(model, arrays['Test'], name == 'MLP')
    prediction_frame(frames['Test'], y['Test'], test, cutoff).to_csv(folder/'test_predictions.csv', index=False)
    return {**record, **scored(y['Test'], test, cutoff)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--models', nargs='+', choices=(*STATIC, *TEMPORAL), default=[*STATIC, *TEMPORAL])
    parser.add_argument('--seeds', type=int, nargs='+', choices=SEEDS, default=list(SEEDS))
    args = parser.parse_args()
    if len(set(args.models)) != len(args.models) or len(set(args.seeds)) != len(args.seeds):
        parser.error('Model names and seed values must be unique')
    args.output.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.set_num_interop_threads(1)
    results = []
    for name in args.models:
        torch.set_num_threads(4 if name in STATIC else 2)
        load = static_inputs if name in STATIC else temporal_inputs
        for active in (False, True):
            frames, arrays = load(active)
            for seed in args.seeds:
                folder = args.output/name/('plus_tcrf' if active else 'finance_only')/f'seed_{seed}'
                results.append(run_one(folder, name, frames, arrays, seed, active))
                pd.DataFrame(results).to_csv(args.output/'per_seed_results.csv', index=False)
                print(f'{name} {results[-1]["configuration"]} seed {seed} complete', flush=True)


if __name__ == '__main__':
    main()
