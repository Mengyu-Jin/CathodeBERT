"""Fetch crystal structures of the battery materials.

For every Na, K, Mg, Ca and Al insertion electrode in the Materials Project 2023-11-01 release (1,369 entries), fetch the
charged (id_charge) and discharged (id_discharge) structures one by one from the Materials Project API, together with
the theoretical flag. The API key is read in memory only. Structures come from the current Materials Project database
and may differ slightly from the 2023-11-01 release.

Usage:  python -I -X utf8 cathodebert/data_prep/fetch_mp_structures.py
Output: data/mp_structures/structures.jsonl.gz, fetch_summary.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import glob, gzip, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

NEW = config.ROOT
config.setup_path()
from mp_key import load_key  # noqa: E402

SNAP = NEW / 'data/mp_insertion_electrodes_history/2023-11-01'
OUT = NEW / 'data/mp_structures'
IONS = ['Na', 'K', 'Mg', 'Ca', 'Al']
URL = 'https://api.materialsproject.org/materials/summary/'
FIELDS = 'material_id,formula_pretty,structure,theoretical,deprecated,energy_above_hull,nsites'


def collect_ids():
    ids, n = {}, 0
    for f in glob.glob(str(SNAP / '*' / '*.jsonl.gz')):
        ion = f.split('working_ion=')[1].split('.')[0]
        if ion not in IONS:
            continue
        for line in gzip.open(f, 'rt', encoding='utf-8'):
            d = json.loads(line)
            n += 1
            for st in ('charge', 'discharge'):
                ids.setdefault(d[f'id_{st}'], set()).add(st)
    return ids, n


def fetch_one(key, old_id):
    for attempt in range(4):
        try:
            r = requests.get(URL, params={'material_ids': old_id, '_fields': FIELDS}, headers={'X-API-KEY': key}, timeout=60)
            if r.status_code == 200:
                data = r.json().get('data') or []
                return old_id, (data[0] if data else None), None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2 * (attempt + 1))
                continue
            return old_id, None, f'HTTP {r.status_code}'
        except Exception as e:
            err = repr(e)[:120]
            time.sleep(2 * (attempt + 1))
    return old_id, None, err if 'err' in dir() else 'failed'


def main():
    key = load_key()
    assert key, 'Materials Project API key not found'
    ids, n_entries = collect_ids()
    print('battery entries', n_entries, '| unique material ids', len(ids), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    ok = fail = 0
    errors = {}
    with gzip.open(OUT / 'structures.jsonl.gz', 'wt', encoding='utf-8') as fo, ThreadPoolExecutor(4) as ex:
        for i, (old_id, doc, err) in enumerate(ex.map(lambda x: fetch_one(key, x), sorted(ids))):
            if doc:
                fo.write(json.dumps({'old_id': old_id, 'roles': sorted(ids[old_id]), **doc}) + '\n')
                ok += 1
            else:
                fail += 1
                errors[old_id] = err or 'not found'
            if (i + 1) % 200 == 0:
                print(i + 1, 'done', ok, 'ok', fail, 'fail', round(time.time() - t), 's', flush=True)
    summary = {'battery_entries': n_entries, 'unique_ids': len(ids), 'fetched': ok, 'failed': fail, 'seconds': round(time.time() - t),
               'errors': errors, 'note': 'structures are from the current Materials Project release, not from the archived version'}
    json.dump(summary, open(OUT / 'fetch_summary.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'errors'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
