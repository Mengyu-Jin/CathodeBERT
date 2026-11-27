"""Ensemble regression: average the predictions of several models, evaluate on the test sets and score candidates.

  - Language-model part: models trained with the same recipe (BatteryBERT, intermediate-task training, structure
    description cards, patience 8) with different seeds, 35,000 or 56,000 intermediate-task materials, and with or
    without a log transform of the two stability targets. Test predictions are averaged within each split; candidate predictions over all members and 5 main splits.
  - Optional gradient-boosting model (--gb), combined with the language-model part by weight --w-lm (default 0.5).
  - Only members trained on all four targets are used.
  - Metrics as in finetune.py (per ion, mean ± standard deviation over 5 splits), plus R², RMSE and MAE over all ions.
  - After averaging, negative max_delta_volume and stability values are set to 0 (postprocess.py); average voltage is
    kept. --no-clip skips this.

Usage:  python -I -X utf8 cathodebert/training/ensemble_eval.py --name NAME --lm GROUP [GROUP ...] [--gb GROUP]
        [--w-lm 0.5] [--no-clip]
Output: results/ensemble/{name}/: {name}__{split}.json, predictions/, candidates.csv (8,991 candidates), summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, csv, glob, json, sys
from collections import defaultdict
from pathlib import Path

NEW = config.ROOT
config.setup_path()
import numpy as np  # noqa: E402
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score  # noqa: E402
import train_gbdt as tg  # noqa: E402
import postprocess as pp  # noqa: E402

PX = NEW / 'results/phase4x'
OUT = NEW / 'results/ensemble'
IONS, TARGETS = tg.IONS, tg.TARGETS
MAIN = [f'split{k}' for k in range(1, 6)]


def one_file(pattern):
    fs = glob.glob(pattern)
    return fs[0] if len(fs) == 1 else None


def read_pred(path):
    return {(r['task'], r['id']): (r['ion'], float(r['y_true']), float(r['y_pred'])) for r in csv.DictReader(open(path, encoding='utf-8-sig'))}


def read_cand(path):
    rows = list(csv.DictReader(open(path, encoding='utf-8-sig')))
    return {r['id']: np.array([float(r[t]) for t in TARGETS]) for r in rows} if rows and all(t in rows[0] for t in TARGETS) else None


def group_files(g, split, sub):
    return one_file(str(PX / g / sub / f'*__reg__{split}.csv'))


def average(dicts, weights):
    keys = set.intersection(*[set(d) for d in dicts])
    out = {}
    for k in keys:
        ys = {round(d[k][1], 6) for d in dicts}
        assert len(ys) == 1, ('true values differ for the same sample', k, ys)
        out[k] = (dicts[0][k][0], dicts[0][k][1], float(sum(w * d[k][2] for w, d in zip(weights, dicts))))
    return out


def metrics(pred, pos, sp):
    res = {'by_ion': {i: {} for i in IONS}, 'pooled': {}}
    for t in TARGETS:
        rows = [(v[0], v[1], v[2]) for k, v in pred.items() if k[0] == t]
        ion = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); p = np.array([r[2] for r in rows])
        for i in IONS:
            s = ion == i
            if s.sum() >= 3:
                ytr = [pos[b][t] for b in sp[i]['pos_train'] if not pos[b]['out_' + t] and pos[b][t] is not None]
                res['by_ion'][i][t] = tg.reg_metrics(y[s], p[s], np.array(ytr))
        res['pooled'][t] = {'r2': float(r2_score(y, p)), 'rmse': float(np.sqrt(mean_squared_error(y, p))), 'mae': float(mean_absolute_error(y, p)),
                            'n': int(len(y))}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--lm', nargs='*', default=[])
    ap.add_argument('--gb', default=None)
    ap.add_argument('--w-lm', type=float, default=0.5, help='weight of the language-model part when --gb is given (default 0.5)')
    ap.add_argument('--no-clip', action='store_true', help='do not set negative values to 0 (postprocess.py)')
    args = ap.parse_args()
    pos = tg.load_positives()
    out = OUT / args.name
    (out / 'predictions').mkdir(parents=True, exist_ok=True)
    summ = {'name': args.name, 'lm': args.lm, 'gb': args.gb, 'w_lm': args.w_lm if args.gb and args.lm else None,
            'postprocess': 'none' if args.no_clip else 'training/postprocess.py: ' + ', '.join(pp.NONNEG) + ' < 0 -> 0; average_voltage as is',
            'clipped_test': {}, 'splits': {}}
    for split in MAIN:
        sp = json.load(open(tg.SPLITS_DIR / f'{split}.json', encoding='utf-8'))
        lm = [(g, f) for g in args.lm for f in [group_files(g, split, 'predictions')] if f]
        gb = group_files(args.gb, split, 'predictions') if args.gb else None
        if len(lm) != len(args.lm):
            raise SystemExit(f'{split}: test predictions missing for groups: {sorted(set(args.lm) - {g for g, _ in lm})}')
        if not lm and not gb:
            continue
        parts, w = [], []
        if lm:
            lm_avg = average([read_pred(f) for _, f in lm], [1 / len(lm)] * len(lm))
            parts.append(lm_avg)
            w.append(args.w_lm if gb else 1.0)
        if gb:
            parts.append(read_pred(gb))
            w.append(1 - args.w_lm if lm else 1.0)
        pred = average(parts, w)
        if not args.no_clip:   # negative values -> 0 (same rule for candidates)
            summ['clipped_test'][split] = {t: sum(1 for k, v in pred.items() if k[0] == t and pp.tidy(t, v[2]) != v[2]) for t in TARGETS}
            pred = {k: (v[0], v[1], pp.tidy(k[0], v[2])) for k, v in pred.items()}
        res = metrics(pred, pos, sp)
        res.update({'split': split, 'lm_members': [g for g, _ in lm], 'gb': args.gb if gb else None})
        json.dump(res, open(out / f'{args.name}__{split}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        with open(out / 'predictions' / f'{args.name}__{split}.csv', 'w', encoding='utf-8-sig', newline='') as fo:
            wr = csv.writer(fo)
            wr.writerow(['ion', 'task', 'id', 'y_true', 'y_pred'])
            wr.writerows([v[0], k[0], k[1], v[1], v[2]] for k, v in sorted(pred.items()))
        summ['splits'][split] = {'n_lm': len(lm), 'gb': bool(gb),
                                 'r2_ion_mean': {t: float(np.mean([res['by_ion'][i][t]['r2'] for i in IONS])) for t in TARGETS},
                                 'r2_pooled': {t: res['pooled'][t]['r2'] for t in TARGETS}}
    # mean ± standard deviation over the 5 main splits
    agg = {}
    for t in TARGETS:
        a = [summ['splits'][s]['r2_ion_mean'][t] for s in MAIN]
        b = [summ['splits'][s]['r2_pooled'][t] for s in MAIN]
        agg[t] = {'r2_ion_mean': [float(np.mean(a)), float(np.std(a, ddof=1))], 'r2_pooled': [float(np.mean(b)), float(np.std(b, ddof=1))]}
    summ['main_mean_sd'] = agg
    # candidates: average over members and splits, then weight with the gradient-boosting part
    cl = [read_cand(f) for g in args.lm for s in MAIN for f in [group_files(g, s, 'candidates')] if f]
    cg = [read_cand(f) for s in MAIN for f in [group_files(args.gb, s, 'candidates') if args.gb else None] if f]
    cl, cg = [c for c in cl if c], [c for c in cg if c]
    if cl or cg:
        ids = sorted(set.intersection(*[set(c) for c in cl + cg]))
        lm_c = {k: np.mean([c[k] for c in cl], axis=0) for k in ids} if cl else None
        gb_c = {k: np.mean([c[k] for c in cg], axis=0) for k in ids} if cg else None
        nclip = {t: 0 for t in TARGETS}
        with open(out / 'candidates.csv', 'w', encoding='utf-8', newline='') as fo:
            wr = csv.writer(fo)
            wr.writerow(['id'] + TARGETS)
            for k in ids:
                v = (args.w_lm * lm_c[k] + (1 - args.w_lm) * gb_c[k]) if (lm_c and gb_c) else (lm_c or gb_c)[k]
                v = [float(x) for x in v]
                if not args.no_clip:
                    for j, t in enumerate(TARGETS):
                        y = pp.tidy(t, v[j])
                        nclip[t] += y != v[j]
                        v[j] = y
                wr.writerow([k] + [round(x, 5) for x in v])
        summ['candidates'] = {'n': len(ids), 'n_lm_files': len(cl), 'n_gb_files': len(cg), 'clipped': nclip}
    json.dump(summ, open(out / 'summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(args.name, '| R² mean over ions (5 splits)', {t[:12]: f"{agg[t]['r2_ion_mean'][0]:.3f}±{agg[t]['r2_ion_mean'][1]:.3f}" for t in TARGETS})
    print(args.name, '| R² all ions pooled        ', {t[:12]: f"{agg[t]['r2_pooled'][0]:.3f}±{agg[t]['r2_pooled'][1]:.3f}" for t in TARGETS})

if __name__ == '__main__':
    main()
