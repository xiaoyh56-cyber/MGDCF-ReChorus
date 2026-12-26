"""Recompute the report tables from the published metrics (Python standard library)."""
from pathlib import Path
from statistics import mean
import json
import csv

RESULTS = Path(__file__).resolve().parents[1] / 'results'
KEYS = ('HR@5','HR@10','NDCG@5','NDCG@10')


def read(file):
    return json.loads((RESULTS/file).read_text(encoding='utf-8'))


def main():
    print('Table 1 | Splits: users, items, train, dev, test')
    for name in ('Grocery_and_Gourmet_Food','MINDTOPK'):
        d = read(f'data/{name}.json')
        print(name, d['users'], d['items'], *(d[p]['rows'] for p in ('train','dev','test')))
    print('\nTable 2 | Test', *KEYS)
    for dataset in ('grocery','mind'):
        for model in ('BPRMF','LightGCN','MGDCF'):
            test = read(f'main/{dataset}/{model}/metrics.json')['test']
            print(dataset, model, *(f'{test[k]:.4f}' for k in KEYS))

    s = read('supplement/grocery.json')
    b, m = s['pairs'][0]['baseline'], s['multibpr']
    a = b['test']['all']
    print('\nTable 3 | Grocery loss, epoch,', *KEYS)
    for name, epoch, test in [('InfoBPR', b['training']['best_epoch'], a),
                              ('MultiBPR', m['best_epoch'], m['test'])]:
        print(name, epoch, *(f'{test[k]:.4f}' for k in KEYS))
    n = s['paired_user_bootstrap']['all']['n']
    five, ten = [round((a[k]-m['test'][k])*n) for k in ('HR@5','HR@10')]
    print('InfoBPR minus MultiBPR, hit counts at 1-5, 6-10, 1-10:', five, ten-five, ten)
    print('\nTable 4 | Validation NDCG@10, base, adaptive, delta, low, mid, high (pp)')
    records = read('degree_extension/paired_summary.json')
    for dataset, data in records.items():
        if [p['seed'] for p in data['pairs']] != [2024,2025,2026]:
            raise ValueError('Expected three paired seeds')
        changes = [mean(p[k] for p in data['pairs']) for k in
                   ('ndcg_pp','low_ndcg_pp','mid_ndcg_pp','high_ndcg_pp')]
        print(dataset, f"{data['avg_ndcg_base_pct']:.3f}%", f"{data['avg_ndcg_variant_pct']:.3f}%",
              *(f'{v:.3f}' for v in changes))
    g = records['grocery']
    share = g['pairs'][0]['low_n'] / g['validation_rows']
    part = share * g['avg_low_ndcg_pp']
    print(f"Grocery low: {share:.1%} of users, {part:.4f} / {g['avg_ndcg_pp']:.4f} pp "
          f"= {part/g['avg_ndcg_pp']:.1%} of validation net gain")

    print('\nTable 5 | Grocery test NDCG@10, base, adaptive, 2024, 2025, 2026, mean, user bootstrap 95% CI (pp)')
    for group in ('low','rest','all'):
        before, after = [[p[mode]['test'][group]['NDCG@10']*100 for p in s['pairs']]
                         for mode in ('baseline','adaptive')]
        diff = [v-u for u,v in zip(before, after)]
        interval = s['paired_user_bootstrap'][group]
        if abs(mean(diff)-interval['delta_pp']) > 1e-9:
            raise ValueError('Paired difference mismatch')
        print(group, f'{mean(before):.3f}%', f'{mean(after):.3f}%', *(f'{v:+.3f}' for v in diff),
              f'{mean(diff):+.3f}', [round(v,3) for v in interval['ci95_pp']])
    gap = s['low_minus_rest']
    print('Low minus rest (pp):', round(gap['delta_pp'],3), [round(x,3) for x in gap['ci95_pp']])
    with (RESULTS/'supplement/curves.csv').open(encoding='utf-8') as f:
        logs = list(csv.DictReader(f))
    for p in s['pairs']:
        for method in ('baseline','adaptive','multibpr'):
            if method=='multibpr' and p['seed']!=2024:
                continue
            result = m if method=='multibpr' else p[method]
            tr = result.get('training',result)
            curve = [r for r in logs if int(r['seed'])==p['seed'] and r['method']==method]
            if len(curve)!=tr['epochs'] or abs(float(curve[tr['best_epoch']-1]['dev_NDCG@10']) -
                                                result['dev']['NDCG@10']) > .000051:
                raise ValueError('Curve does not match selected checkpoint')
    print('\nVerified seven Grocery curves:',len(logs),'epochs')


if __name__ == '__main__':
    main()
