"""Post-process the generated texts without rerunning Robocrystallographer (its saved condensed output is reused).

1. Rebuild the card field with cards.py: oxidation states are recomputed with the bond-valence method and the recomputed
   charge compensation x_max is checked against the stored one; rebuilt records get card_rev = 2.
2. Add two short forms of the Robocrystallographer description:
   robocrys_short  - StructureDescriber(describe_symmetry_labels=False, describe_bond_lengths=False);
   robocrys_numtok - bond lengths and angles replaced by [NUM] and [ANG] (follows the preprocessing of LLM-Prop).
Other fields are unchanged. Run after make_texts.py.

Usage:  python -I -X utf8 cathodebert/text_gen/postprocess_texts.py [number of processes, default 16]
Output: overwrites data/texts/{positives,negatives,candidates}.jsonl; data/texts/postprocess_summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import json, os, re, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

NEW = config.ROOT
config.setup_path()
import make_texts as mt  # noqa: E402

GROUPS = ['positives', 'negatives', 'candidates']


def numtok(text):
    """LLM-Prop number replacement, without adding [CLS]."""
    text = re.sub(r'\d+(\.\d+)?\s*Å', '[NUM] Å', text)
    return re.sub(r'\d+(\.\d+)?\s*°', '[ANG] °', text)


def work(task):
    warnings.filterwarnings('ignore')
    from pymatgen.core import Structure
    from robocrys import StructureDescriber
    from cards import card_text
    rec, src, cond_json = task
    out = {'id': rec['id'], 'x_max_same': None, 'n_mismatch': 0, 'card': None, 'robocrys_short': '', 'error': None}
    try:
        s = Structure.from_dict(src) if isinstance(src, dict) else Structure.from_file(src)
        ox, _ = mt.oxidation(s)
        xm = mt.x_max(s, rec['ion'], ox)
        out['x_max_same'] = xm == rec.get('x_max')
        d = json.loads(cond_json) if cond_json else None
        cond = mt._restore_keys(d['condensed']) if d and d.get('condensed') else None
        out['card'], out['n_mismatch'] = card_text(s, rec['ion'], rec['symmetry'], cond, ox, xm)
        if cond:
            out['robocrys_short'] = StructureDescriber(describe_symmetry_labels=False, describe_bond_lengths=False).describe(cond)
    except Exception as e:
        out['error'] = repr(e)[:200]
    return out


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    tasks = mt.tasks()
    summary = {}
    for g in GROUPS:
        src = {k: v for k, _, v in tasks[g]}
        recs = {}
        for line in open(mt.OUT / f'{g}.jsonl', encoding='utf-8'):
            r = json.loads(line)
            recs[r['id']] = r
        conds = {}
        for line in open(mt.COND / f'{g}.jsonl', encoding='utf-8'):
            conds[json.loads(line[:200].split(', "condensed"')[0] + '}')['id']] = line
        jobs = [(r, src[i], conds.get(i)) for i, r in recs.items() if 'error' not in r]
        t = time.time()
        stat = {'records': len(recs), 'rebuilt': 0, 'x_max_differs': 0, 'element_mismatch_sites': 0, 'errors': 0,
                'robocrys_short_empty': 0}
        with Pool(nproc) as pool:
            for o in pool.imap_unordered(work, jobs, chunksize=8):
                r = recs[o['id']]
                if o['error'] or o['card'] is None:
                    stat['errors'] += 1
                    r['postprocess_error'] = o['error']
                    continue
                r['card'], r['card_rev'] = o['card'], 2
                r['robocrys_short'] = o['robocrys_short']
                stat['rebuilt'] += 1
                stat['x_max_differs'] += 0 if o['x_max_same'] else 1
                stat['element_mismatch_sites'] += o['n_mismatch']
                stat['robocrys_short_empty'] += 0 if o['robocrys_short'] else 1
        for r in recs.values():
            r['robocrys_numtok'] = numtok(r.get('robocrys') or '')
            r.setdefault('robocrys_short', '')
        tmp = mt.OUT / f'{g}.jsonl.tmp'
        with open(tmp, 'w', encoding='utf-8') as fo:
            for r in recs.values():
                fo.write(json.dumps(r, ensure_ascii=False) + '\n')
        os.replace(tmp, mt.OUT / f'{g}.jsonl')
        stat['seconds'] = round(time.time() - t)
        summary[g] = stat
        print(g, stat, flush=True)
    json.dump(summary, open(mt.OUT / 'postprocess_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
