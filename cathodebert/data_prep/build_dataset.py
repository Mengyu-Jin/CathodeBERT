"""Build positives and negatives.

Positives: Materials Project insertion electrodes (release 2023-11-01) for Na, K, Mg, Ca and Al, 1,369 in total; the
structure is the discharged material. Outliers of each property are flagged per ion with the interquartile-range rule
(k = 3) and left out of regression.
Negatives: per ion, the same number of materials drawn from the same release (not deprecated, 2-7 elements, containing
the ion, id and formula not among that ion's electrodes), sorted by id and sampled with numpy PCG64(42).

Usage:  python -I -X utf8 cathodebert/data_prep/build_dataset.py
Output: data/dataset/positives.jsonl.gz, negatives.jsonl.gz, build_summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import glob, gzip, json
from pathlib import Path
import numpy as np
from numpy.random import Generator, PCG64

NEW = config.ROOT
SNAP = NEW / 'data/mp_insertion_electrodes_history/2023-11-01'
STRUCT = NEW / 'data/mp_structures/structures_2023-11-01.jsonl.gz'
ARCH = (config.LARGE / 'mp_materials_2023-11-01')
OUT = NEW / 'data/dataset'
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']
TARGETS = ['average_voltage', 'max_delta_volume', 'stability_charge', 'stability_discharge']
EXTRA = ['capacity_grav', 'capacity_vol', 'energy_grav', 'energy_vol', 'max_voltage_step', 'num_steps', 'nelements',
         'battery_formula', 'framework_formula', 'formula_charge', 'formula_discharge', 'fracA_charge', 'fracA_discharge']


def iqr_flags(vals, k=3.0):
    v = np.array([np.nan if x is None else x for x in vals], dtype=float)
    q1, q3 = np.nanpercentile(v, 25), np.nanpercentile(v, 75)
    lo, hi = q1 - k * (q3 - q1), q3 + k * (q3 - q1)
    return [bool(np.isnan(x) or x < lo or x > hi) for x in v], [round(float(lo), 6), round(float(hi), 6)]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    S = {}
    for line in gzip.open(STRUCT, 'rt', encoding='utf-8'):
        d = json.loads(line)
        S[d['material_id']] = d
    summary = {'positives': {}, 'negatives': {}, 'iqr_bounds': {}, 'iqr_removed': {}}
    pos_all, battery_ids, battery_formulas = [], {i: set() for i in IONS}, {i: set() for i in IONS}
    for ion in IONS:
        ents = []
        for f in sorted(glob.glob(str(SNAP / '*' / f'working_ion={ion}.jsonl.gz'))):
            for line in gzip.open(f, 'rt', encoding='utf-8'):
                ents.append(json.loads(line))
        ents.sort(key=lambda e: e['battery_id'])
        flags = {}
        for t in TARGETS:
            flags[t], summary['iqr_bounds'][f'{ion}:{t}'] = iqr_flags([e.get(t) for e in ents])
            summary['iqr_removed'][f'{ion}:{t}'] = sum(flags[t])
        for i, e in enumerate(ents):
            dis = S[e['id_discharge']]
            battery_ids[ion] |= {e['id_charge'], e['id_discharge']}
            battery_formulas[ion] |= {S[e['id_charge']]['formula_pretty'], dis['formula_pretty']}
            rec = {'id': e['battery_id'], 'ion': ion, 'material_id': e['id_discharge'], 'id_charge': e['id_charge'],
                   'formula': dis['formula_pretty'], 'structure': dis['structure']}
            rec.update({t: e.get(t) for t in TARGETS})
            rec.update({f'iqr_outlier_{t}': flags[t][i] for t in TARGETS})
            rec.update({k: e.get(k) for k in EXTRA})
            pos_all.append(rec)
        summary['positives'][ion] = len(ents)
    with gzip.open(OUT / 'positives.jsonl.gz', 'wt', encoding='utf-8') as fo:
        for r in pos_all:
            fo.write(json.dumps(r) + '\n')

    pools = {i: [] for i in IONS}
    for f in sorted(glob.glob(str(ARCH / '*' / '*.jsonl.gz'))):
        for line in gzip.open(f, 'rt', encoding='utf-8'):
            if '"material_id"' not in line:
                continue
            d = json.loads(line)
            if d.get('deprecated') or not (2 <= len(d.get('elements', [])) <= 7):
                continue
            els = set(d['elements'])
            for ion in IONS:
                if ion in els and d['material_id'] not in battery_ids[ion] and d['formula_pretty'] not in battery_formulas[ion]:
                    pools[ion].append({'material_id': d['material_id'], 'formula': d['formula_pretty'], 'structure': d['structure']})
    with gzip.open(OUT / 'negatives.jsonl.gz', 'wt', encoding='utf-8') as fo:
        for ion in IONS:
            pool = sorted(pools[ion], key=lambda r: r['material_id'])
            n = summary['positives'][ion]
            pick = Generator(PCG64(42)).choice(len(pool), n, replace=False)
            for j in sorted(pick):
                r = pool[j]
                fo.write(json.dumps({'id': f'neg:{ion}:{r["material_id"]}', 'ion': ion, **r}) + '\n')
            summary['negatives'][ion] = {'pool': len(pool), 'sampled': n}
    summary['structure_state'] = 'discharge (discharged state, contains the working ion)'
    json.dump(summary, open(OUT / 'build_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: summary[k] for k in ('positives', 'negatives', 'iqr_removed')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
