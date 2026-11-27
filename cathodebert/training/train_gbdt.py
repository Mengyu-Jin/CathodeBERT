"""Train LightGBM on frozen embeddings (output of embed.py), separately for each ion.

Classification: cathode or not. Positives are the discharged battery structures, negatives the same-ion materials
sampled as in Energy-GNoME. Train on pos_train + neg_train, test on pos_test + neg_test; metrics ROC AUC and
accuracy, precision, recall and F1 at probability 0.5.
Regression: average voltage, maximum volume change, charge and discharge stability, positives only; interquartile-range
outliers removed from training and test sets. Metrics R², MAE, RMSE and the MAE of predicting the training mean.
Splits data/splits/split1-5, reported as mean ± sample standard deviation. Fixed tree settings (PARAMS), no
tuning; the tree seed equals the split seed. Structures with empty text are dropped from training and kept as NaN in
the test set; tasks with embeddings not yet computed are skipped.

Usage:  python -I -X utf8 cathodebert/training/train_gbdt.py [options]
  --model    model names, comma-separated; all = every model in the embedding folder
  --kind     text variant folders (e.g. card, robocrys__chunk512), comma-separated; all = every variant
  --pool     auto | mean | cls; auto = mean, plus [CLS] where available
  --ions, --tasks, --splits, --emb-root, --out
  --summary  only rebuild the summary table
Output (default results/phase3/): {model}__{variant}__{pool}.json, predictions/{model}__{variant}__{pool}.csv,
        summary.csv
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, csv, gzip, json, math, os, time, warnings

os.environ.setdefault('OMP_NUM_THREADS', '4')
warnings.filterwarnings('ignore')
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import lightgbm as lgb  # noqa: E402
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score,  # noqa: E402
                             recall_score, roc_auc_score)

NEW = config.ROOT
EMB = (config.LARGE / 'embeddings')
SPLITS_DIR = NEW / 'data/splits'
OUT = NEW / 'results/phase3'
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']
TARGETS = ['average_voltage', 'max_delta_volume', 'stability_charge', 'stability_discharge']
TASKS = ['cls'] + TARGETS
SPLITS = [f'split{k}' for k in range(1, 6)]
# Fixed settings: few samples (hundreds per ion), high dimension (512-4096) -> small trees, 30% features per tree, low learning rate
PARAMS = dict(n_estimators=500, learning_rate=0.03, num_leaves=15, min_child_samples=10, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.3, reg_lambda=1.0, n_jobs=4, deterministic=True, force_row_wise=True, verbose=-1)
CLS_METRICS = ['roc_auc', 'accuracy', 'precision', 'recall', 'f1']
REG_METRICS = ['r2', 'mae', 'rmse', 'mae_predict_train_mean']


def load_positives():
    """battery_id -> ion, text id (pos:ion:material_id), four targets and outlier flags."""
    pos = {}
    for line in gzip.open(NEW / 'data/dataset/positives.jsonl.gz', 'rt', encoding='utf-8'):
        d = json.loads(line)
        r = {'ion': d['ion'], 'tid': f'pos:{d["ion"]}:{d["material_id"]}'}
        for t in TARGETS:
            r[t] = d[t]
            r['out_' + t] = bool(d.get('iqr_outlier_' + t))
        pos[d['id']] = r
    return pos


class Emb:
    """Embeddings of positives or negatives; rows() returns rows by id, NaN where missing."""

    def __init__(self, root, model, variant, group, pool):
        d = root / model / variant
        f = d / (f'{group}_cls.npy' if pool == 'cls' else f'{group}.npy')
        self.ok = f.exists()
        if not self.ok:
            return
        self.X = np.load(f).astype(np.float32)
        self.index = {k: i for i, k in enumerate(json.load(open(d / f'{group}_ids.json', encoding='utf-8')))}
        meta = json.load(open(d / f'{group}_meta.json', encoding='utf-8'))
        self.no_text = set(meta.get('missing_text_ids', []))
        self.meta = {'n_rows': meta['n_rows'], 'dim': meta['dim'], 'n_missing_text': meta['n_missing_text'],
                     'max_len': meta['settings']['max_len'], 'long': meta['settings']['long'], 'dtype': meta['settings']['dtype'],
                     'n_truncated': meta['tokens_with_special']['n_truncated'], 'frac_truncated': meta['frac_truncated']}

    def pending(self, ids):
        """IDs without an embedding that do not have empty text."""
        return [k for k in ids if k not in self.index and k not in self.no_text]

    def rows(self, ids):
        X = np.full((len(ids), self.X.shape[1]), np.nan, dtype=np.float32)
        have = np.zeros(len(ids), dtype=bool)
        for r, k in enumerate(ids):
            i = self.index.get(k)
            if i is not None:
                X[r], have[r] = self.X[i], True
        return X, have


def fit_predict(task, Xtr, ytr, Xte, seed):
    if task == 'cls':
        return lgb.LGBMClassifier(**PARAMS, random_state=seed).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
    return lgb.LGBMRegressor(**PARAMS, random_state=seed).fit(Xtr, ytr).predict(Xte)


def cls_metrics(y, p):
    yh = (p >= 0.5).astype(int)
    return {'roc_auc': float(roc_auc_score(y, p)), 'accuracy': float(accuracy_score(y, yh)),
            'precision': float(precision_score(y, yh, zero_division=0)), 'recall': float(recall_score(y, yh, zero_division=0)),
            'f1': float(f1_score(y, yh, zero_division=0))}


def reg_metrics(y, p, ytr):
    return {'r2': float(r2_score(y, p)), 'mae': float(mean_absolute_error(y, p)), 'rmse': float(math.sqrt(mean_squared_error(y, p))),
            'mae_predict_train_mean': float(mean_absolute_error(y, np.full(len(y), np.mean(ytr))))}


def one_task(task, s, pos, P, N, seed):
    """One split, one ion, one task. Returns (metrics, test prediction rows)."""
    if task == 'cls':
        if not N.ok:
            return {'skipped': 'no negative embeddings (negatives not embedded yet)'}, []
        ptr, pte = [pos[b]['tid'] for b in s['pos_train']], [pos[b]['tid'] for b in s['pos_test']]
        parts_tr = [(P, ptr, np.ones(len(ptr))), (N, s['neg_train'], np.zeros(len(s['neg_train'])))]
        parts_te = [(P, pte, np.ones(len(pte))), (N, s['neg_test'], np.zeros(len(s['neg_test'])))]
    else:
        btr = [b for b in s['pos_train'] if not pos[b]['out_' + task]]  # drop outliers
        bte = [b for b in s['pos_test'] if not pos[b]['out_' + task]]
        parts_tr = [(P, [pos[b]['tid'] for b in btr], np.array([pos[b][task] for b in btr], dtype=float))]
        parts_te = [(P, [pos[b]['tid'] for b in bte], np.array([pos[b][task] for b in bte], dtype=float))]
    pend = sum(len(E.pending(ids)) for E, ids, _ in parts_tr + parts_te)
    if pend:
        return {'skipped': f'{pend} structures have no embeddings yet'}, []

    def build(parts):  # -> X, y, has_embedding, ids
        got = [E.rows(ids) for E, ids, _ in parts]
        return (np.vstack([g[0] for g in got]), np.concatenate([y for _, _, y in parts]), np.concatenate([g[1] for g in got]),
                [k for _, ids, _ in parts for k in ids])

    Xtr, ytr, htr, _ = build(parts_tr)
    Xte, yte, hte, te_ids = build(parts_te)
    Xtr, ytr = Xtr[htr], ytr[htr]  # drop training rows with empty text
    p = fit_predict(task, Xtr, ytr, Xte, seed)
    m = cls_metrics(yte, p) if task == 'cls' else reg_metrics(yte, p, ytr)
    m.update({'n_train': int(len(ytr)), 'n_test': int(len(yte)), 'n_train_dropped_no_text': int((~htr).sum()),
              'n_test_no_text_nan': int((~hte).sum())})
    if task == 'cls':
        m.update({'n_test_pos': int(yte.sum()), 'n_test_neg': int(len(yte) - yte.sum())})
    rows = [(k, float(a), float(b), bool(h)) for k, a, b, h in zip(te_ids, yte, p, hte)]
    return m, rows


def aggregate(runs):
    agg = {}
    for sname, by_ion in runs.items():
        typ = 'main'
        for ion, by_task in by_ion.items():
            for task, m in by_task.items():
                for k in CLS_METRICS + REG_METRICS + ['n_test']:
                    if k in m:
                        agg.setdefault(typ, {}).setdefault(ion, {}).setdefault(task, {}).setdefault(k, []).append(m[k])
    for typ in agg.values():
        for ion in typ.values():
            for task in ion.values():
                for k, v in task.items():
                    task[k] = {'mean': float(np.mean(v)), 'std': float(np.std(v, ddof=1)) if len(v) > 1 else None, 'n_splits': len(v)}
    return agg


def run_combo(model, variant, pool, args, pos):
    P = Emb(args.emb_root, model, variant, 'positives', pool)
    if not P.ok:
        print(f'{model}/{variant}/{pool}: no positive embeddings, skipped', flush=True)
        return
    N = Emb(args.emb_root, model, variant, 'negatives', pool)
    tag = f'{model}__{variant}__{pool}'
    res = {'model': model, 'variant': variant, 'pool': pool, 'params': PARAMS, 'date': time.strftime('%Y-%m-%d %H:%M'),
           'embedding_meta': {'positives': P.meta, 'negatives': N.meta if N.ok else None}, 'runs': {}}
    pred_rows = []
    t0 = time.time()
    for sname in args.splits:
        sp = json.load(open(SPLITS_DIR / f'{sname}.json', encoding='utf-8'))
        seed = 41 + int(sname.replace('split', ''))
        for ion in args.ions:
            for task in args.tasks:
                m, rows = one_task(task, sp[ion], pos, P, N, seed)
                res['runs'].setdefault(sname, {}).setdefault(ion, {})[task] = m
                pred_rows += [(sname, ion, task) + r for r in rows]
                if 'skipped' not in m:
                    key = 'roc_auc' if task == 'cls' else 'r2'
                    print(f'  {tag} {sname} {ion} {task}: {key} {m[key]:.3f} (n_train {m["n_train"]}, n_test {m["n_test"]})', flush=True)
    res['aggregate'] = aggregate(res['runs'])
    res['seconds'] = round(time.time() - t0, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(args.out / f'{tag}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    (args.out / 'predictions').mkdir(exist_ok=True)
    with open(args.out / 'predictions' / f'{tag}.csv', 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.writer(fo)
        w.writerow(['split', 'ion', 'task', 'id', 'y_true', 'y_pred', 'has_embedding'])
        w.writerows(pred_rows)
    skipped = sorted({f'{ion}:{t}: {m["skipped"]}' for by_ion in res['runs'].values() for ion, bt in by_ion.items()
                      for t, m in bt.items() if 'skipped' in m})
    print(f'{tag}: {res["seconds"]} s' + (f'; skipped {len(skipped)}: ' + '; '.join(skipped) if skipped else ''), flush=True)


def summary(out):
    rows = []
    for f in sorted(out.glob('*__*__*.json')):
        r = json.load(open(f, encoding='utf-8'))
        pm = r['embedding_meta']['positives']
        for typ, by_ion in r['aggregate'].items():
            for ion, by_task in by_ion.items():
                for task, mets in by_task.items():
                    n_test = mets.get('n_test', {}).get('mean')
                    for k, v in mets.items():
                        if k == 'n_test':
                            continue
                        rows.append({'model': r['model'], 'variant': r['variant'], 'pool': r['pool'], 'split': typ, 'ion': ion, 'task': task,
                                     'metric': k, 'mean': round(v['mean'], 4), 'std': None if v['std'] is None else round(v['std'], 4),
                                     'n_splits': v['n_splits'], 'n_test_mean': n_test, 'max_len': pm['max_len'], 'long': pm['long'],
                                     'pos_frac_truncated': pm['frac_truncated']})
    if rows:
        with open(out / 'summary.csv', 'w', encoding='utf-8-sig', newline='') as fo:
            w = csv.DictWriter(fo, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print('summary written to', out / 'summary.csv', len(rows), 'rows')


def main():
    ap = argparse.ArgumentParser(description='Frozen embeddings + LightGBM')
    ap.add_argument('--model', default='all', help='model names, comma-separated; all = every model in the embedding folder')
    ap.add_argument('--kind', default='all', help='text variant folders (e.g. card, robocrys__chunk512), comma-separated; all = every variant')
    ap.add_argument('--pool', default='auto', choices=['auto', 'mean', 'cls'], help='auto = mean, plus [CLS] where available')
    ap.add_argument('--ions', nargs='+', default=IONS)
    ap.add_argument('--tasks', nargs='+', default=TASKS)
    ap.add_argument('--splits', nargs='+', default=SPLITS)
    ap.add_argument('--emb-root', type=Path, default=EMB)
    ap.add_argument('--out', type=Path, default=OUT)
    ap.add_argument('--summary', action='store_true', help='only rebuild the summary table')
    args = ap.parse_args()
    if not args.summary:
        pos = load_positives()
        models = sorted(p.name for p in args.emb_root.iterdir() if p.is_dir()) if args.model == 'all' else args.model.split(',')
        for model in models:
            kinds = sorted(p.name for p in (args.emb_root / model).iterdir() if p.is_dir()) if args.kind == 'all' else args.kind.split(',')
            for kind in kinds:
                pools = [args.pool] if args.pool != 'auto' else ['mean'] + (['cls'] if (args.emb_root / model / kind / 'positives_cls.npy').exists() else [])
                for pool in pools:
                    run_combo(model, kind, pool, args, pos)
    summary(args.out)


if __name__ == '__main__':
    main()
