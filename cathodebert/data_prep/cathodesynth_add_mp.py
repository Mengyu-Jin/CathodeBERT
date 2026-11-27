"""Add Materials Project materials with an experimental record as CathodeSynth positives (source mp_exp).

COD positives are experimental structures and CSLLM negatives are computed ones. Materials Project entries with
theoretical=False are DFT-relaxed like the negatives, so they are added as a second positive source.
Steps:
  1. IDs: query the Materials Project API (MPRester) for each ion (Na, K, Mg, Ca, Al), theoretical=False, 2-7 elements;
     merge and save to mp_experimental_ids.json. New-format IDs are converted to legacy IDs with emmet AlphaID.
     An existing file is reused (--refresh-ids queries again). The API key is read from MP_API_KEY.
  2. Structures: taken from the local Materials Project 2023-11-01 archive; entries deprecated in the archive or whose
     formula differs from the current database are dropped.
  3. Filters and material strings: each structure is written as a P1 CIF (pymatgen CifWriter) and passed to
     cathodesynth_data.work() with label 1, the same path used for the CSLLM negatives.
  4. Merge with structures.jsonl into v2:
     - drop COD entries whose CIF formula contains H or does not match the parsed structure;
     - deduplicate mp_exp by (reduced formula, space group), keeping the smallest ID;
     - drop positives and negatives that match the CSLLM test set (data/csllm_checks/csllm_test_all.csv) by material
       string or by (formula, space group); test-set formulas come from Wyckoff multiplicities (pyxtal);
     - drop negatives whose (formula, space group) equals a positive;
     - mark battery_formula for formulas of the 1,369 battery materials (not used in training);
     - add overlap_mp_exp to COD rows.

Usage:  python -I -X utf8 cathodebert/data_prep/cathodesynth_add_mp.py [--nproc 14] [--refresh-ids]
Output: data/cathodesynth/mp_experimental_ids.json, structures_v2.jsonl, build_summary_v2.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, collections, csv, datetime, gzip, json, re, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

NEW = config.ROOT
config.setup_path()
import cathodesynth_data as CD  # noqa: E402  filters and material strings come from its work()

OUT = NEW / 'data/cathodesynth'
ARCH = (config.LARGE / 'mp_materials_2023-11-01')
IDS = OUT / 'mp_experimental_ids.json'
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']
SOURCES = ['cod', 'mp_exp', 'csllm_neg']
BINS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 24), (25, 32), (33, 40)]
FIELDS = ['material_id', 'theoretical', 'deprecated', 'formula_pretty']
RE_MID = re.compile(r'"material_id": "([^"]+)"')
RE_SITE = re.compile(r'\(([A-Z][a-z]?)-(\d+)([A-Za-z])\[')


def id_key(mid):
    """Sort key for IDs: mp-10224 -> ('mp', 10224), numeric order."""
    p, n = mid.split(':')[-1].rsplit('-', 1)
    return (p, int(n)) if n.isdigit() else (p, 10 ** 12)


def bin_label(n):
    return next((f'{lo}–{hi}' for lo, hi in BINS if lo <= n <= hi), 'other')


def fetch_ids():
    """Step 1: query IDs of materials with an experimental record; stop on any API error (key masked in the message)."""
    import importlib.metadata as md
    from mp_key import load_key
    from mp_api.client import MPRester
    from emmet.core.mpid import AlphaID
    key = load_key()
    if not key:
        sys.exit('Materials Project API key not found')
    by_ion, formula, n_alpha, flags = {}, {}, 0, collections.Counter()
    try:
        with MPRester(key, mute_progress_bars=True) as mpr:
            dbv = mpr.get_database_version()
            for ion in IONS:
                docs = mpr.materials.summary.search(elements=[ion], theoretical=False, num_elements=(2, 7), fields=FIELDS)
                by_ion[ion] = set()
                for d in docs:
                    raw = str(d.material_id)
                    mid = AlphaID(raw).string  # legacy ID, to match the 2023 archive
                    n_alpha += mid != raw
                    by_ion[ion].add(mid)
                    formula[mid] = d.formula_pretty
                    flags[('theoretical', d.theoretical)] += 1
                    flags[('deprecated', d.deprecated)] += 1
                print(ion, len(docs), flush=True)
    except Exception as e:
        sys.exit(f'Materials Project API error, stopped: {type(e).__name__}: {str(e).replace(key, "***")[:1000]}')
    rec = {'query_date': datetime.date.today().isoformat(), 'database_version': dbv, 'mp_api_version': md.version('mp-api'),
           'query': f"mpr.materials.summary.search(elements=[ion], theoretical=False, num_elements=(2, 7), fields={FIELDS}), for each ion in {IONS}",
           'count_by_ion': {ion: len(v) for ion, v in by_ion.items()}, 'n_unique': len(formula),
           'returned_flags': {f'{a}={b}': n for (a, b), n in sorted(flags.items(), key=str)},
           'id_note': f'all ids are written in the old format, as in the archive; returned in the new format and converted with AlphaID: {n_alpha} ids',
           'formula_by_id': {mid: formula[mid] for mid in sorted(formula, key=id_key)}}
    json.dump(rec, open(IDS, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    return rec


def read_file(task):
    """Step 2: read one archive file; return (id, deprecated, formula, structure) for the requested IDs."""
    path, need = task
    out = []
    for line in gzip.open(path, 'rt', encoding='utf-8'):
        m = RE_MID.search(line)  # quick regex check before parsing JSON
        if not m or m.group(1) not in need:
            continue
        d = json.loads(line)
        if d['material_id'] in need:
            out.append((d['material_id'], bool(d.get('deprecated')), d.get('formula_pretty'), d['structure']))
    return out


def mp_work(task):
    """Step 3: write the structure as CIF text and pass it to cathodesynth_data.work(), as for the negatives."""
    warnings.filterwarnings('ignore')
    from pymatgen.core import Structure
    from pymatgen.io.cif import CifWriter
    mid, sd = task
    try:
        cif = str(CifWriter(Structure.from_dict(sd)))
    except Exception:
        return {'id': f'mp_exp:{mid}', 'drop': 'to_cif'}
    return CD.work((f'mp_exp:{mid}', 'mp_exp', 1, cif))


def csllm_test_keys():
    """Material strings and (reduced formula, space group) keys of the CSLLM test set; multiplicities from pyxtal."""
    from pymatgen.core import Composition
    from pyxtal.symmetry import Group
    strings, keys, mult, bad = set(), set(), {}, 0
    for r in csv.DictReader(open(NEW / 'data/csllm_checks/csllm_test_all.csv', encoding='utf-8-sig')):
        s = r['material_string']
        strings.add(s)
        spg = int(s.split('|')[0])
        if spg not in mult:
            mult[spg] = {wp.letter: wp.multiplicity for wp in Group(spg).Wyckoff_positions}
        sites = RE_SITE.findall(s)
        if not sites or len(sites) != s.count('(') or any(lt not in mult[spg] for _, _, lt in sites):
            bad += 1
            continue
        cnt = collections.Counter()
        for el, _, lt in sites:
            cnt[el] += mult[spg][lt]
        keys.add((Composition(cnt).reduced_formula, spg))
    return strings, keys, bad


def cod_formula_check(formula_by_id):
    """Return {id: reason} for COD entries whose CIF formula (_chemical_formula_sum) does not match the structure:
    the formula contains H or D (H atoms often missing from X-ray structures), the elements differ, or an atomic
    fraction differs by more than 0.01. Formulas that cannot be parsed are kept."""
    import sqlite3, zlib
    from pymatgen.core import Composition
    want = {i.split(':', 1)[1]: i for i in formula_by_id}
    bad = {}
    con = sqlite3.connect(str(CD.NEW / 'data/cod/cod_index.sqlite'))
    for cid, blob in con.execute('select id, cif from cifs'):
        sid = want.get(str(cid))
        if sid is None:
            continue
        t = zlib.decompress(blob).decode('utf-8', 'ignore')
        m = re.search(r"_chemical_formula_sum\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))", t)
        if not m:
            continue
        try:
            a = Composition(next(g for g in m.groups() if g is not None).replace(' ', '')).fractional_composition
        except Exception:
            continue
        b = Composition(formula_by_id[sid]).fractional_composition
        if {e.symbol for e in a.elements} & {'H', 'D'}:
            bad[sid] = 'cif_formula_has_h'
        elif set(a.as_dict()) != set(b.as_dict()):
            bad[sid] = 'cif_formula_elements_differ'
        elif max(abs(a[e] - b[e]) for e in a.as_dict()) > 0.01:
            bad[sid] = 'cif_formula_ratio_differs'
    return bad


def main():
    warnings.filterwarnings('ignore')  # pymatgen electronegativity warnings for noble gases
    ap = argparse.ArgumentParser()
    ap.add_argument('--nproc', type=int, default=14)
    ap.add_argument('--refresh-ids', action='store_true')
    args = ap.parse_args()
    t0 = time.time()
    drops = collections.Counter()
    # step 1: IDs
    rec = fetch_ids() if args.refresh_ids or not IDS.exists() else json.load(open(IDS, encoding='utf-8'))
    api_formula = rec['formula_by_id']
    print('Materials Project IDs with experimental record', len(api_formula), 'database version', rec['database_version'], flush=True)
    # step 2: IDs present in the archive, grouped by file
    import pyarrow.parquet as pq
    man = pq.read_table(ARCH / 'legacy_materials_manifest.parquet', columns=['material_id', 'path']).to_pydict()
    by_file = collections.defaultdict(set)
    for mid, p in zip(man['material_id'], man['path']):
        if mid in api_formula:
            by_file[str(ARCH / p.split('/materials/', 1)[1])].add(mid)
    in_arch = sum(len(v) for v in by_file.values())
    drops[('mp_exp', 'not_in_2023_archive')] = len(api_formula) - in_arch
    print('in the 2023-11-01 archive', in_arch, 'in', len(by_file), 'files', flush=True)
    structs = []
    with Pool(args.nproc) as pool:
        for got in pool.imap_unordered(read_file, sorted(by_file.items(), key=lambda kv: -len(kv[1]))):
            for mid, dep, f, sd in got:
                if dep:
                    drops[('mp_exp', 'deprecated_in_2023')] += 1
                elif f != api_formula[mid]:
                    drops[('mp_exp', 'formula_changed')] += 1
                else:
                    structs.append((mid, sd))
    drops[('mp_exp', 'not_found_in_file')] = in_arch - len(structs) - drops[('mp_exp', 'deprecated_in_2023')] - drops[('mp_exp', 'formula_changed')]
    print('structures read', len(structs), round(time.time() - t0), 's', flush=True)
    # step 3: filters and material strings
    structs.sort(key=lambda t: id_key(t[0]))
    mp_rows = []
    with Pool(args.nproc) as pool:
        for i, r in enumerate(pool.imap_unordered(mp_work, structs, chunksize=8)):
            if 'drop' in r:
                drops[('mp_exp', r['drop'])] += 1
            else:
                mp_rows.append(r)
            if (i + 1) % 2000 == 0:
                print(i + 1, len(mp_rows), round(time.time() - t0), 's', flush=True)
    n_mp_filtered = len(mp_rows)
    print('mp_exp after filters', n_mp_filtered, round(time.time() - t0), 's', flush=True)

    # step 4: merge into v2
    old = [json.loads(l) for l in open(OUT / 'structures.jsonl', encoding='utf-8')]
    bad_cod = cod_formula_check({r['id']: r['formula'] for r in old if r['source'] == 'cod'})
    for why in bad_cod.values():
        drops[('cod', why)] += 1
    old = [r for r in old if r['id'] not in bad_cod]
    key = lambda r: (r['formula'], r['spg'])
    seen, mp_kept = set(), []
    for r in sorted(mp_rows, key=lambda r: id_key(r['id'])):  # deduplicate mp_exp
        if key(r) in seen:
            drops[('mp_exp', 'duplicate')] += 1
            continue
        seen.add(key(r))
        mp_kept.append(r)
    test_strings, test_keys, test_bad = csllm_test_keys()
    rows = []
    for r in [x for x in old if x['source'] == 'cod'] + mp_kept + [x for x in old if x['source'] == 'csllm_neg']:  # remove CSLLM test-set overlap
        if r['material_string'] in test_strings:
            drops[(r['source'], 'in_csllm_test_string')] += 1
        elif key(r) in test_keys or (r['formula'], int(r['material_string'].split('|')[0])) in test_keys:
            drops[(r['source'], 'in_csllm_test_formula_spg')] += 1
        else:
            rows.append(r)
    cod_keys = {key(r) for r in rows if r['source'] == 'cod'}
    mp_keys = {key(r) for r in rows if r['source'] == 'mp_exp'}
    battery = set()
    from pymatgen.core import Composition
    for l in gzip.open(NEW / 'data/dataset/positives.jsonl.gz', 'rt', encoding='utf-8'):
        battery.add(Composition(json.loads(l)['formula']).reduced_formula)
    out = []
    for r in rows:
        if r['label'] == 0 and (key(r) in cod_keys or key(r) in mp_keys):  # negative with the same (formula, space group) as a positive
            drops[('csllm_neg', 'conflict_with_' + ('cod' if key(r) in cod_keys else 'mp_exp'))] += 1
            continue
        r['battery_formula'] = r['formula'] in battery
        if r['source'] == 'cod':
            r['overlap_mp_exp'] = key(r) in mp_keys
        out.append(r)
    with open(OUT / 'structures_v2.jsonl', 'w', encoding='utf-8') as fo:
        for r in out:
            fo.write(json.dumps(r, ensure_ascii=False) + '\n')

    # summary: counts per source and atom-count bin, balanced counts per side, drop reasons
    import statistics
    labels = [f'{lo}–{hi}' for lo, hi in BINS]
    cnt = lambda sub: {s: sum(r['source'] == s for r in sub) for s in SOURCES}
    nb = [r for r in out if not r['battery_formula']]
    per_bin = lambda sub: {b: {s: sum(r['source'] == s and bin_label(r['n_prim']) == b for r in sub) for s in SOURCES} for b in labels}
    bins_nb = per_bin(nb)
    balanced = {}
    for pos in ('mp_exp', 'cod'):
        k = {b: min(bins_nb[b][pos], bins_nb[b]['csllm_neg']) for b in labels}
        balanced[pos] = {**k, 'total_per_side': sum(k.values())}
    summ = {'note': 'structures_v2.jsonl = structures.jsonl (COD, CSLLM negatives) + mp_exp, then deduplicated and checked for leakage as described in this script; records with battery_formula true are not used for training',
            'mp_ids': {'api_theoretical_false': len(api_formula), 'database_version': rec['database_version'], 'query_date': rec['query_date'],
                       'count_by_ion': rec['count_by_ion'], 'in_2023_archive': in_arch,
                       'deprecated_in_2023': drops[('mp_exp', 'deprecated_in_2023')], 'formula_differs_from_current': drops[('mp_exp', 'formula_changed')],
                       'structures_used': len(structs), 'passed_filter': n_mp_filtered, 'after_dedup': len(mp_kept)},
            'kept': cnt(out), 'kept_non_battery': cnt(nb), 'battery_formula_marked': {s: sum(r['source'] == s and r['battery_formula'] for r in out) for s in SOURCES},
            'cod_overlap_mp_exp': sum(r.get('overlap_mp_exp', False) for r in out),
            'median_n_prim': {s: statistics.median([r['n_prim'] for r in out if r['source'] == s]) for s in SOURCES},
            'median_n_prim_non_battery': {s: statistics.median([r['n_prim'] for r in nb if r['source'] == s]) for s in SOURCES},
            'by_atoms': per_bin(out), 'by_atoms_non_battery': bins_nb, 'balanced_per_side_non_battery': balanced,
            'drops': {f'{a}:{b}': n for (a, b), n in sorted(drops.items()) if n},
            'drops_v1_for_reference': json.load(open(OUT / 'build_summary.json', encoding='utf-8'))['drops'],
            'leak_removed': {s: drops[(s, 'in_csllm_test_string')] + drops[(s, 'in_csllm_test_formula_spg')] for s in SOURCES},
            'csllm_test_keys': len(test_keys), 'csllm_test_unparsed': test_bad, 'seconds': round(time.time() - t0)}
    json.dump(summ, open(OUT / 'build_summary_v2.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(summ, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
