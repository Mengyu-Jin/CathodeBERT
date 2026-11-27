"""Extract the structures of the electrode materials from the Materials Project archive.

Reads the 1,369 Na, K, Mg, Ca and Al insertion electrodes (release 2023-11-01) used to train Energy-GNoME and takes
the original structures of their charged and discharged materials from the materials collection of the same release.

Usage:  python -I -X utf8 cathodebert/data_prep/extract_archive_structures.py
Output: data/mp_structures/structures_2023-11-01.jsonl.gz, extract_summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import glob, gzip, json
from pathlib import Path

NEW = config.ROOT
SNAP = NEW / 'data/mp_insertion_electrodes_history/2023-11-01'
ARCH = (config.LARGE / 'mp_materials_2023-11-01')
OUT = NEW / 'data/mp_structures'
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']


def main():
    need = {}
    for f in glob.glob(str(SNAP / '*' / '*.jsonl.gz')):
        ion = f.split('working_ion=')[1].split('.')[0]
        if ion not in IONS:
            continue
        for line in gzip.open(f, 'rt', encoding='utf-8'):
            d = json.loads(line)
            for st in ('charge', 'discharge'):
                need.setdefault(d[f'id_{st}'], set()).add(st)
    found = {}
    for f in glob.glob(str(ARCH / '*' / '*.jsonl.gz')):
        for line in gzip.open(f, 'rt', encoding='utf-8'):
            if '"material_id"' not in line:
                continue
            d = json.loads(line)
            mid = d.get('material_id')
            if mid in need:
                found[mid] = {'material_id': mid, 'roles': sorted(need[mid]), 'formula_pretty': d.get('formula_pretty'), 'deprecated': d.get('deprecated'),
                              'nsites': d.get('nsites'), 'structure': d['structure']}
    with gzip.open(OUT / 'structures_2023-11-01.jsonl.gz', 'wt', encoding='utf-8') as fo:
        for mid in sorted(found):
            fo.write(json.dumps(found[mid]) + '\n')
    missing = sorted(set(need) - set(found))
    summary = {'needed': len(need), 'found': len(found), 'missing': missing, 'deprecated_in_2023': sum(1 for v in found.values() if v['deprecated'])}
    json.dump(summary, open(OUT / 'extract_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    main()
