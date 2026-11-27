"""Prescreen the Energy-GNoME candidates.

Removes candidates of the five ions that contain radioactive elements, As or Pb, and keeps all others. Only the id,
ion, formula and CIF path are read; no Energy-GNoME predictions are used.

Input:  data/energy_gnome/2026-10-05/candidates.csv (from fetch_energy_gnome.py)
Usage:  python -I -X utf8 cathodebert/data_prep/prescreen.py
Output: data/prescreen/pool.csv (candidates to score), data/prescreen/summary.json (counts per step)
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import csv, json, re
from collections import Counter
from pathlib import Path

NEW = config.ROOT
SRC = NEW / 'data/energy_gnome/2026-10-05/candidates.csv'
OUT = NEW / 'data/prescreen'
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']
RADIO = set('Tc Pm Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr'.split())
TOXIC = {'As', 'Pb'}
ANION = set('O F S Se Te Cl Br I N'.split())             # for statistics only, not a filter


def elements(comp):
    return set(re.findall(r'[A-Z][a-z]?', comp))


def main():
    rows = list(csv.DictReader(open(SRC, encoding='utf-8-sig')))
    by = {i: Counter() for i in IONS}
    pool = []
    for r in rows:
        ion, els = r['ion'], elements(r['Composition'])
        by[ion]['total'] += 1
        if els & RADIO:
            by[ion]['radioactive'] += 1
            continue
        if els & TOXIC:
            by[ion]['toxic'] += 1
            continue
        by[ion]['kept'] += 1
        has_anion = bool(els & ANION)
        by[ion]['kept_no_anion'] += (not has_anion)
        pool.append({'id': r['id'], 'ion': ion, 'formula': r['Formula'], 'composition': r['Composition'],
                     'has_anion_element': int(has_anion), 'cif': r['cif']})
    keys = ['total', 'radioactive', 'toxic', 'kept', 'kept_no_anion']
    summary = {'source': str(SRC.relative_to(NEW.parent)).replace('\\', '/'), 'radioactive_elements': sorted(RADIO), 'toxic_elements': sorted(TOXIC),
               'anion_elements_for_statistics_only': sorted(ANION),
               'all': {k: sum(by[i][k] for i in IONS) for k in keys}, 'by_ion': {i: {k: by[i][k] for k in keys} for i in IONS}}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / 'pool.csv', 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(pool[0]))
        w.writeheader()
        w.writerows(pool)
    json.dump(summary, open(OUT / 'summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(summary['all'], ensure_ascii=False))
    for i in IONS:
        print(i, dict(by[i]))


if __name__ == '__main__':
    main()
