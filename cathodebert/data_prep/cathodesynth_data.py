"""Build the CathodeSynth dataset: synthesizable and non-synthesizable structures written as crystal strings.

Positives: experimental COD structures containing Na, K, Mg, Ca or Al (46,993 in the local index
data/cod/cod_index.sqlite). Negatives: CSLLM theoretical structures labelled as highly unlikely to be synthesizable
(Figshare 29086931, unsym_structs_screen.zip, CC BY 4.0), read from $CATHODEBERT_LARGE/cathodesynth/.
Filters, same as the candidate prescreen: at least one of Na, K, Mg, Ca, Al; 2-7 elements; no radioactive elements,
As, Pb or H; ordered structure; at most 40 atoms in the primitive cell (all CSLLM negatives are within 40).
Text: the CSLLM material string (make_texts.material_string).
Deduplication: positives by (reduced formula, space group), negatives by material string; a negative with the same
(formula, space group) as a positive is dropped; entries whose string is in the CSLLM test set
(data/csllm_checks/csllm_test_all.csv) are dropped; formulas of the 1,369 battery materials are marked and not used
in training.

Usage:  python -I -X utf8 cathodebert/data_prep/cathodesynth_data.py [number of processes, default 16]
Output: data/cathodesynth/structures.jsonl, build_summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import collections, csv, gzip, json, sqlite3, sys, time, warnings, zipfile, zlib
from multiprocessing import Pool
from pathlib import Path

NEW = config.ROOT
ROOT = config.ROOT / 'external'   # third-party files downloaded by the user
OUT = NEW / 'data/cathodesynth'
NEGZIP = (config.LARGE / 'cathodesynth/unsym_structs_screen.zip')
IONS = {'Na', 'K', 'Mg', 'Ca', 'Al'}
RAD = {'Tc', 'Pm', 'Po', 'At', 'Rn', 'Fr', 'Ra', 'Ac', 'Th', 'Pa', 'U', 'Np', 'Pu', 'Am', 'Cm', 'Bk', 'Cf', 'Es', 'Fm', 'Md', 'No', 'Lr'}
BAD = {'As', 'Pb', 'H', 'D'}


def work(task):
    warnings.filterwarnings('ignore')
    config.setup_path()
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifParser
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    import make_texts as mt
    sid, source, label, text = task
    try:
        if source == 'cod':
            s = CifParser.from_str(text, occupancy_tolerance=1.0).parse_structures(primitive=False)[0]
        else:
            s = Structure.from_str(text, fmt='cif')
    except Exception as e:
        return {'id': sid, 'drop': 'parse'}
    if not s.is_ordered:
        return {'id': sid, 'drop': 'disordered'}
    els = {e.symbol for e in s.composition.elements}
    if not (els & IONS):
        return {'id': sid, 'drop': 'no_ion'}
    if els & (RAD | BAD):
        return {'id': sid, 'drop': 'excluded_element'}
    if not (2 <= len(els) <= 7):
        return {'id': sid, 'drop': 'n_elements'}
    try:
        sga = SpacegroupAnalyzer(s, symprec=0.01, angle_tolerance=5)
        prim = sga.get_primitive_standard_structure()
        if len(prim) > 40:
            return {'id': sid, 'drop': 'over_40_atoms'}
        ms, nprim = mt.material_string(s)
        spg = sga.get_space_group_number()
    except Exception:
        return {'id': sid, 'drop': 'symmetry_or_string'}
    return {'id': sid, 'source': source, 'label': label, 'ions': sorted(els & IONS), 'formula': s.composition.reduced_formula,
            'n_elements': len(els), 'n_prim': nprim, 'spg': spg, 'material_string': ms}


def tasks():
    con = sqlite3.connect(str(NEW / 'data/cod/cod_index.sqlite'))
    for cid, blob in con.execute('select id, cif from cifs'):
        try:
            yield (f'cod:{cid}', 'cod', 1, zlib.decompress(blob).decode('utf-8', 'ignore'))
        except Exception:
            continue
    import re
    z = zipfile.ZipFile(NEGZIP)
    for info in z.infolist():
        if info.filename.endswith('.cif'):
            text = z.read(info).decode('utf-8', 'ignore')
            m = re.search(r"_chemical_formula_sum\s+'([^']+)'", text[:3000])
            if m and not ({re.match(r'([A-Z][a-z]?)', x).group(1) for x in m.group(1).split()} & IONS):
                continue  # skip files without the five ions before parsing
            name = info.filename.rsplit('/', 1)[-1][:-4]
            yield (f'csllmneg:{name}', 'csllm_neg', 0, text)


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kept, drops = [], collections.Counter()
    with Pool(nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks(), chunksize=32)):
            if 'drop' in r:
                drops[(r['id'].split(':')[0], r['drop'])] += 1
            else:
                kept.append(r)
            if (i + 1) % 10000 == 0:
                print(i + 1, len(kept), round(time.time() - t0), 's', flush=True)
    # deduplication and test-set overlap
    test_strings = {r['material_string'] for r in csv.DictReader(open(NEW / 'data/csllm_checks/csllm_test_all.csv', encoding='utf-8-sig'))}
    battery = set()
    for l in gzip.open(NEW / 'data/dataset/positives.jsonl.gz', 'rt', encoding='utf-8'):
        from pymatgen.core import Composition
        battery.add(Composition(json.loads(l)['formula']).reduced_formula)
    pos_keys, rows, seen_neg = set(), [], set()
    for r in sorted(kept, key=lambda r: (r['label'] == 0, r['id'])):  # positives first
        if r['material_string'] in test_strings:
            drops[(r['source'], 'in_csllm_test')] += 1
            continue
        key = (r['formula'], r['spg'])
        if r['label'] == 1:
            if key in pos_keys:
                drops[('cod', 'duplicate')] += 1
                continue
            pos_keys.add(key)
        else:
            if r['material_string'] in seen_neg or key in pos_keys:
                drops[('csllm_neg', 'duplicate_or_conflict')] += 1
                continue
            seen_neg.add(r['material_string'])
        r['battery_formula'] = r['formula'] in battery
        rows.append(r)
    with open(OUT / 'structures.jsonl', 'w', encoding='utf-8') as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')
    summ = {'kept': collections.Counter(r['source'] for r in rows), 'battery_formula_marked': sum(r['battery_formula'] for r in rows),
            'drops': {f'{a}:{b}': n for (a, b), n in sorted(drops.items())}, 'seconds': round(time.time() - t0)}
    json.dump(summ, open(OUT / 'build_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
