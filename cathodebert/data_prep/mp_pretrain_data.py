"""Select Materials Project materials for intermediate-task training and fetch three target values.

The language model is first trained on many ordinary materials to predict energy above hull, formation energy and
band gap, then fine-tuned on the battery data (pretrain_mp.py).
Selection (local MP 2023-11-01 archive): contains at least one of Na, K, Mg, Ca, Al (working ion = the one with the
largest atomic fraction, ties broken in that order); no noble-gas or radioactive elements; not deprecated; at most
--max-sites atoms in the cell (default 80).
Leakage removal: drop every material whose id or reduced formula appears in the battery data
(data/dataset/positives.jsonl.gz, negatives.jsonl.gz) or in the matching raw electrode entries, including
intermediate phases. --exclude-battery-ions also drops all electrode entries of the given ions.
Values: mp_api materials.summary.search per ion (include_gnome=False); materials whose formula changed, that are now
deprecated, or that miss a value are dropped. New-format ids are mapped back with emmet AlphaID. The API key is read
in memory only; results are cached in mp_api_values.json (--refresh-api to query again).
Rows are shuffled with numpy PCG64(42), so taking the first N equals a random sample of N.

Usage:  python -I -X utf8 cathodebert/data_prep/mp_pretrain_data.py [--nproc 10] [--max-sites 80] [--ions Na,K,Mg,Ca,Al]
        [--exclude-battery-ions Li,Zn] [--out DIR] [--refresh-api] [--refresh-archive]
Output: $CATHODEBERT_LARGE/mp_pretrain/ archive_structures.jsonl.gz, archive_meta.jsonl, mp_api_values.json,
        materials.jsonl (selected materials, shuffled), select_summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, collections, datetime, glob, gzip, json, re, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from numpy.random import Generator, PCG64

NEW = config.ROOT
config.setup_path()
ARCH = (config.LARGE / 'mp_materials_2023-11-01')
SNAP = NEW / 'data/mp_insertion_electrodes_history/2023-11-01'
OUT = (config.LARGE / 'mp_pretrain')
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']
VALUES = ['energy_above_hull', 'formation_energy_per_atom', 'band_gap']
API_FIELDS = ['material_id'] + VALUES + ['deprecated', 'theoretical', 'formula_pretty']
RE_MID = re.compile(r'"material_id": "([^"]+)"')


def id_key(mid):
    """Sort key for ids: mp-10224 -> ('mp', 10224)."""
    p, n = mid.rsplit('-', 1)
    return (p, int(n)) if n.isdigit() else (p, 10 ** 12)


def pick_ion(comp):
    """Working ion: largest atomic fraction; ties follow the order of IONS."""
    return max((i for i in IONS if comp.get(i)), key=lambda i: comp[i])


def reduced(f):
    from pymatgen.core import Composition
    try:
        return Composition(f).reduced_formula
    except Exception:
        return None


def read_file(task):
    """Read one archive file; return (id, deprecated, nsites, formula, composition, structure JSON) for the wanted ids."""
    path, need = task
    out = []
    for line in gzip.open(path, 'rt', encoding='utf-8'):
        m = RE_MID.search(line)  # quick regex filter before parsing JSON
        if not m or m.group(1) not in need:
            continue
        d = json.loads(line)
        if d['material_id'] in need:
            out.append((d['material_id'], bool(d.get('deprecated')), d.get('nsites') or len(d['structure']['sites']), d.get('formula_pretty'),
                        d.get('composition'), json.dumps(d['structure'])))
    return out


def archive_candidates(nproc, refresh, stat):
    """Find archive ids with a working ion and no noble-gas or radioactive element; save their structures; return {id: record}."""
    from pymatgen.core import Element
    import pyarrow.parquet as pq
    meta_path, st_path = OUT / 'archive_meta.jsonl', OUT / 'archive_structures.jsonl.gz'
    man = pq.read_table(ARCH / 'legacy_materials_manifest.parquet', columns=['material_id', 'elements', 'path']).to_pydict()
    bad_el = {e.symbol for e in Element if e.is_noble_gas or e.is_radioactive}
    stat['manifest_rows'] = len(man['material_id'])
    by_file, n_ion, n_bad = collections.defaultdict(set), 0, collections.Counter()
    for mid, els, p in zip(man['material_id'], man['elements'], man['path']):
        if not set(els) & set(IONS):
            continue
        n_ion += 1
        bad = set(els) & bad_el
        if bad:
            n_bad['noble_gas' if any(Element(e).is_noble_gas for e in bad) else 'radioactive'] += 1
            continue
        by_file[str(ARCH / p.split('/materials/', 1)[1])].add(mid)
    stat['with_working_ion'] = n_ion
    stat['drop_noble_gas'] = n_bad['noble_gas']
    stat['drop_radioactive'] = n_bad['radioactive']
    want = sum(len(v) for v in by_file.values())
    if meta_path.exists() and st_path.exists() and not refresh:
        meta = {}
        for line in open(meta_path, encoding='utf-8'):
            d = json.loads(line)
            meta[d['id']] = d
        print('read cached archive extract', len(meta), flush=True)
    else:
        meta, t0 = {}, time.time()
        with Pool(nproc) as pool, gzip.open(st_path, 'wt', encoding='utf-8') as fs, open(meta_path, 'w', encoding='utf-8') as fm:
            for k, got in enumerate(pool.imap_unordered(read_file, sorted(by_file.items(), key=lambda kv: -len(kv[1])))):
                for mid, dep, nsites, f, comp, sj in got:
                    d = {'id': mid, 'deprecated': dep, 'nsites': nsites, 'formula': f, 'composition': comp}
                    meta[mid] = d
                    fm.write(json.dumps(d) + '\n')
                    if not dep:
                        fs.write('{"id": ' + json.dumps(mid) + ', "structure": ' + sj + '}\n')
                if (k + 1) % 20 == 0:
                    print('archive files read', k + 1, '/', len(by_file), round(time.time() - t0), 's', flush=True)
    stat['not_found_in_archive_file'] = want - len(meta)
    stat['drop_deprecated_in_archive'] = sum(d['deprecated'] for d in meta.values())
    return {k: d for k, d in meta.items() if not d['deprecated']}


def battery_keys(extra_ions=()):
    """Ids and reduced formulas found in the battery data, per source; extra_ions adds all raw entries of those ions (sources named xion_*)."""
    ids, forms = collections.defaultdict(set), collections.defaultdict(set)
    bids = set()
    for line in gzip.open(NEW / 'data/dataset/positives.jsonl.gz', 'rt', encoding='utf-8'):
        d = json.loads(line)
        bids.add(d['id'])
        ids['pos_discharge_id'].add(d['material_id'])
        ids['pos_charge_id'].add(d['id_charge'])
        ids['pos_battery_id'].add(d['id'].rsplit('_', 1)[0])
        for k in ('formula', 'formula_charge', 'formula_discharge', 'framework_formula'):
            if d.get(k):
                forms['pos_' + k].add(reduced(d[k]))
    for line in gzip.open(NEW / 'data/dataset/negatives.jsonl.gz', 'rt', encoding='utf-8'):
        d = json.loads(line)
        ids['neg_id'].add(d['material_id'])
        forms['neg_formula'].add(reduced(d['formula']))
    n_raw, n_extra = 0, collections.Counter()
    ids['raw_electrode_material_ids'], forms['raw_electrode_all_formulas']  # create keys now to fix source order (each material is counted under its first matching source)
    if extra_ions:
        for k in ('xion_discharge_id', 'xion_charge_id', 'xion_battery_id', 'xion_material_ids'):
            ids[k]
        for k in ('xion_formula_charge', 'xion_formula_discharge', 'xion_framework_formula', 'xion_all_formulas'):
            forms[k]
    for f in glob.glob(str(SNAP / '*' / '*.jsonl.gz')):
        for line in gzip.open(f, 'rt', encoding='utf-8'):
            d = json.loads(line)
            if d['battery_id'] in bids:
                n_raw += 1
                ids['raw_electrode_material_ids'] |= set(d.get('material_ids') or [])
                forms['raw_electrode_all_formulas'] |= {reduced(x) for x in (d.get('entries_composition_summary') or {}).get('all_formulas', [])}
            elif d.get('working_ion') in extra_ions:  # electrode entries of the extra ions
                n_extra[d['working_ion']] += 1
                ids['xion_discharge_id'].add(d['id_discharge'])
                ids['xion_charge_id'].add(d['id_charge'])
                ids['xion_battery_id'].add(d['battery_id'].rsplit('_', 1)[0])
                ids['xion_material_ids'] |= set(d.get('material_ids') or [])
                for k in ('formula_charge', 'formula_discharge', 'framework_formula'):
                    if d.get(k):
                        forms['xion_' + k].add(reduced(d[k]))
                forms['xion_all_formulas'] |= {reduced(x) for x in (d.get('entries_composition_summary') or {}).get('all_formulas', [])}
    for v in forms.values():
        v.discard(None)
    bk = {'battery_entries': len(bids), 'raw_electrode_entries_matched': n_raw}
    if extra_ions:
        bk['extra_ion_battery_entries'] = dict(sorted(n_extra.items()))
    return ids, forms, bk


def fetch_api(refresh):
    """Fetch values from the MP API; stop on error (key masked in the message)."""
    path = OUT / 'mp_api_values.json'
    if path.exists() and not refresh:
        return json.load(open(path, encoding='utf-8'))
    import importlib.metadata as md
    from mp_key import load_key
    from mp_api.client import MPRester
    from emmet.core.mpid import AlphaID
    key = load_key()
    if not key:
        sys.exit('Materials Project API key not found')
    vals, by_ion, n_alpha, t0 = {}, {}, 0, time.time()
    try:
        with MPRester(key, mute_progress_bars=True) as mpr:
            dbv = mpr.get_database_version()
            for ion in IONS:
                docs = mpr.materials.summary.search(elements=[ion], include_gnome=False, fields=API_FIELDS)
                by_ion[ion] = len(docs)
                for d in docs:
                    raw = str(d.material_id)
                    mid = AlphaID(raw).string  # map new-format id to the old id used in the 2023 archive
                    n_alpha += mid != raw
                    vals[mid] = {f: getattr(d, f, None) for f in API_FIELDS[1:]}
                print(ion, len(docs), round(time.time() - t0), 's', flush=True)
    except Exception as e:
        sys.exit(f'Materials Project API error, stopped: {type(e).__name__}: {str(e).replace(key, "***")[:1000]}')
    rec = {'query_date': datetime.date.today().isoformat(), 'database_version': dbv, 'mp_api_version': md.version('mp-api'),
           'query': f'mpr.materials.summary.search(elements=[ion], include_gnome=False, fields={API_FIELDS}), for each ion in {IONS}',
           'count_by_ion': by_ion, 'n_unique': len(vals), 'seconds': round(time.time() - t0),
           'id_note': f'all ids are written in the old format, as in the archive; returned in the new format and converted with AlphaID: {n_alpha} ids',
           'values': {k: vals[k] for k in sorted(vals, key=id_key)}}
    json.dump(rec, open(path, 'w', encoding='utf-8'), ensure_ascii=False)
    return rec


def dist(v):
    v = np.array(v, dtype=float)
    q = np.percentile(v, [0, 1, 5, 25, 50, 75, 95, 99, 100])
    return {'n': len(v), 'mean': round(float(v.mean()), 4), 'std': round(float(v.std()), 4),
            **{f'p{p}': round(float(x), 4) for p, x in zip([0, 1, 5, 25, 50, 75, 95, 99, 100], q)}}


def main():
    global IONS, OUT  # used by the functions above; replaced by --ions / --out
    if hasattr(sys.stdout, 'reconfigure'):  # avoid crashes on consoles that cannot print some characters
        sys.stdout.reconfigure(errors='replace')
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--nproc', type=int, default=10)
    ap.add_argument('--max-sites', type=int, default=80)
    ap.add_argument('--refresh-api', action='store_true')
    ap.add_argument('--refresh-archive', action='store_true')
    ap.add_argument('--ions', default=','.join(IONS), help='working ions, comma-separated; order breaks ties (default Na,K,Mg,Ca,Al)')
    ap.add_argument('--exclude-battery-ions', default='', help='also remove all electrode entries of these ions (ids and formulas), comma-separated')
    ap.add_argument('--out', type=config.path_arg, default=OUT, help='output folder (default $CATHODEBERT_LARGE/mp_pretrain)')
    args = ap.parse_args()
    IONS = [x.strip() for x in args.ions.split(',') if x.strip()]
    OUT = args.out
    extra_ions = [x.strip() for x in args.exclude_battery_ions.split(',') if x.strip()]
    OUT.mkdir(parents=True, exist_ok=True)
    stat, t0 = {'ions': IONS, 'exclude_battery_ions': extra_ions}, time.time()
    meta = archive_candidates(args.nproc, args.refresh_archive, stat)
    stat['candidates'] = len(meta)
    print('candidates (working ion, no noble-gas / radioactive element, not deprecated)', len(meta), round(time.time() - t0), 's', flush=True)
    for d in meta.values():
        d['ion'] = pick_ion(d['composition'])
        d['reduced_formula'] = reduced(d['formula'])
    stat['nsites_all_candidates'] = dist([d['nsites'] for d in meta.values()])

    # Leakage removal: by id, then by reduced formula; each material is counted under its first matching source.
    ids, forms, bk = battery_keys(extra_ions)
    stat['battery_keys'] = {**bk, **{k: len(v) for k, v in ids.items()}, **{k: len(v) for k, v in forms.items()}}
    leak = collections.Counter()
    keep = {}
    all_ids = set().union(*ids.values())
    all_forms = set().union(*forms.values())
    for mid, d in meta.items():
        if mid in all_ids:
            leak['by_id:' + next(k for k, v in ids.items() if mid in v)] += 1
        elif d['reduced_formula'] in all_forms:
            leak['by_formula:' + next(k for k, v in forms.items() if d['reduced_formula'] in v)] += 1
        else:
            keep[mid] = d
    stat['leak_removed'] = dict(sorted(leak.items()))
    stat['leak_removed_by_id'] = sum(n for k, n in leak.items() if k.startswith('by_id'))
    stat['leak_removed_by_formula'] = sum(n for k, n in leak.items() if k.startswith('by_formula'))
    stat['leak_hits_per_source'] = {**{'id:' + k: sum(1 for m in meta if m in v) for k, v in ids.items()},  # hits per source (overlapping)
                                    **{'formula:' + k: sum(1 for d in meta.values() if d['reduced_formula'] in v) for k, v in forms.items()}}
    stat['leak_check_any_id_overlap_total'] = sum(1 for m in meta if m in all_ids)
    stat['leak_check_any_formula_overlap_total'] = sum(1 for d in meta.values() if d['reduced_formula'] in all_forms)
    stat['after_leak_removal'] = len(keep)
    print('after leakage removal', len(keep), stat['leak_removed'], flush=True)

    big = [m for m, d in keep.items() if d['nsites'] > args.max_sites]
    for m in big:
        del keep[m]
    stat['max_sites'] = args.max_sites
    stat['drop_nsites_over_max'] = len(big)
    stat['after_nsites_filter'] = len(keep)

    rec = fetch_api(args.refresh_api)
    api = rec['values']
    stat['api'] = {k: rec[k] for k in ('query_date', 'database_version', 'mp_api_version', 'query', 'count_by_ion', 'n_unique', 'id_note')}
    drop_api = collections.Counter()
    rows = []
    for mid in sorted(keep, key=id_key):
        d, v = keep[mid], api.get(mid)
        if v is None:
            drop_api['not_in_current_database'] += 1
        elif v.get('deprecated'):
            drop_api['deprecated_in_current_database'] += 1
        elif v.get('formula_pretty') != d['formula']:
            drop_api['formula_changed'] += 1
        elif any(v.get(k) is None for k in VALUES):
            drop_api['missing_value'] += 1
        else:
            rows.append({'id': mid, 'ion': d['ion'], 'formula': d['formula'], 'nsites': d['nsites'], 'nelements': len(d['composition']),
                         **{k: v[k] for k in VALUES}, 'deprecated': v['deprecated'], 'theoretical': v['theoretical']})
    stat['drop_api'] = dict(drop_api)
    stat['final'] = len(rows)
    order = Generator(PCG64(42)).permutation(len(rows))  # rows are sorted by id, so the shuffle is reproducible
    with open(OUT / 'materials.jsonl', 'w', encoding='utf-8') as fo:
        for k, j in enumerate(order):
            fo.write(json.dumps({'order': k, **rows[j]}) + '\n')
    stat['final_by_ion'] = dict(collections.Counter(r['ion'] for r in rows))
    stat['final_by_nelements'] = dict(sorted(collections.Counter(r['nelements'] for r in rows).items()))
    stat['final_theoretical'] = dict(collections.Counter(str(r['theoretical']) for r in rows))
    stat['final_nsites'] = dist([r['nsites'] for r in rows])
    stat['final_values'] = {k: dist([r[k] for r in rows]) for k in VALUES}
    stat['final_values_extra'] = {'energy_above_hull_eq_0': sum(r['energy_above_hull'] == 0 for r in rows),
                                  'energy_above_hull_gt_1': sum(r['energy_above_hull'] > 1 for r in rows),
                                  'band_gap_eq_0': sum(r['band_gap'] == 0 for r in rows)}
    stat['seconds'] = round(time.time() - t0)
    json.dump(stat, open(OUT / 'select_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps(stat, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
