"""Verify the packaged supplementary inputs, predictions, and statistics without fitting models."""

from fractions import Fraction
from hashlib import sha256
from itertools import product

import numpy as np
import pandas as pd
from scipy.stats import t, ttest_rel

from supplement_utils import KEYS, METRICS, ROOT, SEEDS, read, read_json, scored


BASE_METRICS = METRICS[:4]
QUANTILES = [5, 8, 10, 12, 15]
TARGETS = ['target_revenue_growth', 'target_ocf_growth', 'target_current_ratio']
SPLIT_KEYS = [*KEYS, 'split']


def label_inputs():
    q10 = read(ROOT/'data/metadata/labels.csv')
    sensitivity = {}
    previous = np.zeros(len(q10), dtype=int)
    protocol = read_json(ROOT/'configs/distress_sensitivity.json')
    reference = q10.groupby('target_quarter', sort=True)[TARGETS]
    for q in QUANTILES:
        name = f'Q{q:02}'
        frame = read(ROOT/f'data/distress_sensitivity/labels_q{q:02}.csv')
        pd.testing.assert_frame_equal(q10[SPLIT_KEYS], frame[SPLIT_KEYS], check_exact=True)
        cuts = reference.quantile(q/100, interpolation='linear')
        expected = q10[TARGETS].to_numpy() <= cuts.loc[q10.target_quarter].to_numpy()
        expected = (q10.target_net_profit.to_numpy() < 0) & expected.any(axis=1)
        y = frame.distress_label.to_numpy()
        np.testing.assert_array_equal(expected, y)
        assert bool(np.all(previous <= y))
        assert frame.groupby('split').distress_label.sum().to_dict() == protocol['positive_counts'][name]
        sensitivity[name] = frame
        previous = y
    np.testing.assert_array_equal(q10.distress_label, sensitivity['Q10'].distress_label)

    temporal = read(ROOT/'data/cross_model_transfer/common_labels.csv')
    expected = q10.loc[~q10.split.eq('Train') | q10.feature_quarter.ge('2019Q3')]
    fields = SPLIT_KEYS + ['distress_label']
    pd.testing.assert_frame_equal(expected[fields].reset_index(drop=True), temporal[fields], check_exact=True)
    assert temporal.groupby('split').size().to_dict() == {'Train': 1898, 'Valid': 584, 'Test': 584}
    assert temporal.groupby('split').distress_label.sum().to_dict() == {'Train': 204, 'Valid': 64, 'Test': 69}
    with np.load(ROOT/'data/cross_model_transfer/common_sequences.npz', allow_pickle=False) as z:
        for field in SPLIT_KEYS:
            np.testing.assert_array_equal(z[field], temporal[field].to_numpy())
        assert z['finance_sequence'].shape == (3066, 4, 25) and z['risk_sequence'].shape == (3066, 4, 2)
        assert np.isfinite(z['finance_sequence']).all() and np.isfinite(z['risk_sequence']).all()
    return q10, temporal, sensitivity


def verify_grouped_results(result_dir, keys, labels_for, expected_rows, metrics):
    archived = read(result_dir/'per_seed_results.csv')
    assert len(archived) == expected_rows and not archived.duplicated(keys).any()
    assert all(sorted(g.seed) == list(SEEDS) for _, g in archived.groupby(keys[:-1]))
    archived = archived.set_index(keys)
    exact = {}
    checked = set()
    for split in ['Valid', 'Test']:
        predictions = read(result_dir/f'{split.lower()}_predictions.csv')
        for group, frame in predictions.groupby(keys, sort=False):
            labels = labels_for(group)
            row = archived.loc[group]
            target = labels.loc[labels.split.eq(split), KEYS+['distress_label']].sort_values(KEYS).reset_index(drop=True)
            pred = frame.sort_values(KEYS).reset_index(drop=True)
            assert not pred.duplicated(KEYS).any() and len(pred) == len(target) == 584
            pd.testing.assert_frame_equal(pred[KEYS], target[KEYS], check_exact=True)
            np.testing.assert_array_equal(pred.y_true, target.distress_label)
            assert (pred.threshold == row.threshold).all()
            np.testing.assert_array_equal(pred.prediction, pred.probability.ge(row.threshold))
            checked.add((split, group))
            if split == 'Test':
                metric = scored(pred.y_true, pred.probability, row.threshold)
                np.testing.assert_allclose([metric[k] for k in metrics], row[metrics].to_numpy(dtype=float), atol=2e-14, rtol=0)
                exact[group] = Fraction(2*metric['TP'], 2*metric['TP']+metric['FP']+metric['FN'])
    assert len(checked) == expected_rows*2 and len(exact) == expected_rows
    return archived, exact


def f1_tests(lookup, lookup_exact, reference, contrasts, family_keys):
    raw_t, raw_w = [], []
    for row, (b, e) in zip(reference.itertuples(index=False), contrasts):
        delta = np.array([lookup[e+(s,)]-lookup[b+(s,)] for s in SEEDS])
        true_delta = [lookup_exact[e+(s,)]-lookup_exact[b+(s,)] for s in SEEDS]
        delta[np.array([d == 0 for d in true_delta])] = 0.
        m, sd = delta.mean(), delta.std(ddof=1)
        bounds = t.ppf(.975, 9)*sd/np.sqrt(10)
        np.testing.assert_allclose([m, sd, m-bounds, m+bounds],
            [row.delta_f1_mean,row.delta_f1_sd,row.ci95_lower,row.ci95_upper],atol=2e-13,rtol=0)
        assert row.positive_f1_seeds == sum(d > 0 for d in true_delta)
        assert row.zero_f1_seeds == sum(d == 0 for d in true_delta)
        raw_t.append(float(ttest_rel(delta, np.zeros_like(delta)).pvalue))
        rank_values = [abs(d) for d in true_delta if d]
        levels = sorted(rank_values)
        ranks = np.array([(levels.index(x)+1+len(levels)-levels[::-1].index(x))/2 for x in rank_values])
        observed = abs(np.dot(ranks, [1 if d > 0 else -1 for d in true_delta if d]))
        null = np.array(list(product([-1, 1], repeat=len(ranks)))) @ ranks
        raw_w.append(float((abs(null) >= observed).mean()))
    for prefix, raw in [('t', raw_t), ('wilcoxon', raw_w)]:
        np.testing.assert_allclose(raw, reference[f'{prefix}_p_raw'], atol=2e-13, rtol=0)
        adjusted = np.empty(len(raw))
        for family in set(family_keys):
            indices = sorted((i for i, key in enumerate(family_keys) if key == family), key=lambda i: raw[i])
            prior = 0.
            for j, i in enumerate(indices):
                prior = min(1., max(prior, (len(indices)-j)*raw[i]))
                adjusted[i] = prior
        np.testing.assert_allclose(adjusted, reference[f'{prefix}_p_holm'], atol=2e-13, rtol=0)


def main():
    for line in (ROOT/'docs/SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, filename = line.split('  ', 1)
        with (ROOT/filename).open('rb') as file:
            assert sha256(file.read()).hexdigest() == digest, filename
    q10, temporal, sensitivity = label_inputs()
    cross = ROOT/'results/cross_model_transfer'
    cross_data, _ = verify_grouped_results(cross, ['model','configuration','seed'],
        lambda key: temporal if key[0] in ('1D-CNN','LSTM','GRU') else q10, 140, BASE_METRICS)
    assert len(cross_data.groupby(level=[0,1])) == 14
    query = ROOT/'results/distress_sensitivity'
    sens, exact = verify_grouped_results(query, ['definition','configuration','seed'],
        lambda key: sensitivity[key[0]], 200, METRICS)
    compare = read(query/'f1_paired_statistics.csv')
    assert len(compare) == 15
    f1 = sens.f1.to_dict()
    sensitivities = [((r.definition,'M0'),(r.definition,r.comparison.split('-')[0])) for r in compare.itertuples()]
    f1_tests(f1, exact, compare, sensitivities, ['all_quantiles']*15)
    ablation = read(ROOT/'results/ablation/f1_paired_statistics.csv')
    assert ablation.family.tolist() == ['main_primary']*3 + ['main_secondary']*2
    pairs = [(('Q10',r.baseline),('Q10',r.enhanced)) for r in ablation.itertuples()]
    f1_tests(f1, exact, ablation, pairs, ablation.family.tolist())
    reference = read(ROOT/'results/ablation/module_ablation_per_seed.csv')
    check = sens.loc['Q10'].reset_index().merge(reference.assign(configuration=reference.configuration.str[:2]),
        on=['configuration','seed'], validate='one_to_one', suffixes=('','_base'))
    assert len(check) == 40
    for name in BASE_METRICS:
        np.testing.assert_allclose(check[name], check[name+'_base'], atol=2e-14, rtol=0)
    print('Supplement verification passed: 140 cross-model records, 200 sensitivity records, 20 paired F1 tests.')


if __name__ == '__main__':
    main()
