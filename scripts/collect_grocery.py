"""Aggregate paired Grocery predictions and export anonymous training curves."""
import argparse
import csv
import json
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (2024, 2025, 2026)
GROUPS = ('all', 'low', 'rest')
RECORD = re.compile(r'Epoch\s+(\d+)\s+loss=([.\d]+).*?dev=\(HR@10:([.\d]+),NDCG@10:([.\d]+)\)')


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def curve(folder, result):
    rows = RECORD.findall((folder / 'train.log').read_text(encoding='utf-8'))
    if [int(row[0]) for row in rows] != list(range(1, result['epochs'] + 1)):
        raise ValueError(f'Incomplete log: {folder}')
    return rows


def export(output, runs, ablation):
    output.mkdir(parents=True, exist_ok=True)
    multi = read(ablation / 'metrics.json')
    cfg = read(ablation / 'config.json')
    if cfg['args']['mg_loss'] != 'multibpr' or int(cfg['args']['num_neg']) != 32:
        raise ValueError('Expected 32-negative MultiBPR')
    curves = [('multibpr', 2024, *row) for row in curve(ablation, multi)]
    summaries = []
    reference = None
    contrasts = []
    for seed in SEEDS:
        pair = {'seed': seed}
        scores = []
        for mode, amplitude in [('baseline', 0), ('adaptive', .05)]:
            folder = runs / str(seed) / mode
            conf = read(folder / 'config.json')
            metrics = read(folder / 'metrics.json')
            if (conf['amplitude'] != amplitude or conf['seed'] != seed or
                    conf['base_config']['split_sha256'] != cfg['split_sha256']):
                raise ValueError('Mismatched pair or splits')
            if reference is None:
                reference = conf
            for k in ('source_sha256', 'runtime', 'device', 'base_config'):
                if conf[k] != reference[k]:
                    raise ValueError('Mismatched context: ' + k)
            with np.load(folder / 'test_ranks.npz') as npz:
                user, low, rank = (npz[k] for k in ('user', 'low', 'rank'))
            if len(np.unique(user)) != 14681 or len(user) != 14681 or low.sum() != 6724:
                raise ValueError('Unexpected Grocery population')
            if np.any((rank < 1) | (rank > 100)):
                raise ValueError('Rank outside fixed candidates')
            if not summaries and not scores:
                ids, low_mask = user, low
                masks = dict(all=np.ones_like(low), low=low, rest=~low)
            if not np.array_equal(ids, user) or not np.array_equal(low_mask, low):
                raise ValueError('User order or degree stratum changed')
            ndcg = (rank <= 10) / np.log2(1 + rank)
            for name, mask in masks.items():
                np.testing.assert_allclose(ndcg[mask].mean(), metrics['test'][name]['NDCG@10'], atol=1e-12)
            scores.append(ndcg)
            pair[mode] = {key: metrics[key] for key in ('training', 'dev', 'test')}
            curves.extend((mode, seed, *row) for row in curve(folder, metrics['training']))
        summaries.append(pair)
        contrasts.append(100 * (scores[1] - scores[0]))
    # Average each user's three paired differences before resampling independent users.
    per_user = np.mean(contrasts, axis=0)
    intervals = {}
    for name in GROUPS:
        rng = np.random.default_rng(26)
        x = per_user[masks[name]]
        draws = np.concatenate([rng.choice(x, size=(100, len(x))).mean(axis=1) for _ in range(20)])
        intervals[name] = dict(n=len(x), delta_pp=float(x.mean()),
                               ci95_pp=np.quantile(draws, [.025, .975]).tolist())
    # Resample the two disjoint groups independently to compare their mean changes.
    rng = np.random.default_rng(26)
    def resample(group):
        x = per_user[masks[group]]
        return np.concatenate([rng.choice(x, size=(100, len(x))).mean(axis=1) for _ in range(20)])
    gap = resample('low') - resample('rest')
    contrast = dict(delta_pp=intervals['low']['delta_pp'] - intervals['rest']['delta_pp'],
                    ci95_pp=np.quantile(gap, [.025, .975]).tolist())
    record = dict(low_minus_rest=contrast, dataset='Grocery_and_Gourmet_Food', user_degree_max_low=4,
                  runtime=reference['runtime'], device=reference['device'],
                  source_sha256=reference['source_sha256'], split_sha256=cfg['split_sha256'],
                  multibpr=multi, multibpr_environment=cfg['environment'],
                  pairs=summaries, paired_user_bootstrap=intervals,
                  bootstrap_seed=26, bootstrap_replicates=2000)
    (output / 'grocery.json').write_text(json.dumps(record, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    with (output / 'curves.csv').open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(('method','seed','epoch','loss','dev_HR@10','dev_NDCG@10'))
        w.writerows(curves)
    print(json.dumps(intervals, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', type=Path, default=ROOT / '.scratch/heldout/grocery')
    parser.add_argument('--ablation', type=Path, default=ROOT / '.scratch/reproduction/ablation/grocery/MGDCF')
    parser.add_argument('--output', type=Path, default=ROOT / '.scratch/supplement')
    args = parser.parse_args()
    export(args.output, args.runs, args.ablation)
