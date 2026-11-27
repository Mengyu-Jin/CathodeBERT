"""Split the data into training and test sets with the method of Energy-GNoME.

Uses the element-balanced random split of Energy-GNoME (eg_split.py), test fraction 20 %, seed 42 (its default).
Per ion, positives and negatives are split separately, as in its split_classifier; regression uses the positive split.
Seeds 43-46 give four more splits to show the spread across splits.

Usage:  python -I -X utf8 cathodebert/data_prep/make_splits.py
Output: data/splits/split{1..5}.json, split_summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import gzip, json, sys
from pathlib import Path

NEW = config.ROOT
config.setup_path()
from eg_split import random_split_by_formula  # noqa: E402

OUT = NEW / 'data/splits'
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']


def load(name):
    return [json.loads(l) for l in gzip.open(NEW / f'data/dataset/{name}.jsonl.gz', 'rt', encoding='utf-8')]


def eg_split(rows, seed):
    tr, _, te = random_split_by_formula([r['formula'] for r in rows], valid_size=0.0, test_size=0.2, seed=seed)
    left = sorted(set(range(len(rows))) - set(tr) - set(te))
    tr = list(tr) + left  # samples not assigned by any element go to the training set (counted)
    return [rows[i]['id'] for i in tr], [rows[i]['id'] for i in te], len(left)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pos, neg = load('positives'), load('negatives')
    summary = {}
    for seed in (42, 43, 44, 45, 46):
        sp = {}
        for ion in IONS:
            p = sorted([r for r in pos if r['ion'] == ion], key=lambda r: r['id'])
            n = sorted([r for r in neg if r['ion'] == ion], key=lambda r: r['id'])
            ptr, pte, pl = eg_split(p, seed)
            ntr, nte, nl = eg_split(n, seed)
            sp[ion] = {'pos_train': ptr, 'pos_test': pte, 'neg_train': ntr, 'neg_test': nte}
            summary[f'split{seed - 41}:{ion}'] = {'pos_train': len(ptr), 'pos_test': len(pte), 'neg_train': len(ntr), 'neg_test': len(nte),
                                                 'pos_test_fraction': round(len(pte) / len(p), 3), 'unassigned_put_in_train': pl + nl}
        json.dump(sp, open(OUT / f'split{seed - 41}.json', 'w', encoding='utf-8'))
    json.dump(summary, open(OUT / 'split_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    for k, v in summary.items():
        if k.startswith('split1:'):
            print(k, v)


if __name__ == '__main__':
    main()
