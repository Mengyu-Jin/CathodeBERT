"""Download the Energy-GNoME cathode candidates and their CIF files.

Source: Energy-GNoME repository (https://github.com/paolodeangelis/Energy-GNoME, CC BY 4.0), fixed commit 19a7344,
files data/final/cathodes/insertion/{ion}/candidates.json and .../{ion}/cif/{Material Id}.CIF for Na, Mg, K, Ca, Al.
CIF files are taken from the source archive of that commit and checked against the Git blob hashes of the commit.
The five candidate lists are merged into one table; within each ion, rows are sorted by AI-experts confidence
(highest first), then by Material Id.

Usage:  python -I -X utf8 cathodebert/data_prep/fetch_energy_gnome.py
Output: data/energy_gnome/2026-10-05/{ion}_candidates.json, cif/{ion}/*.CIF,
        candidates.csv (columns ion, id = "ion:Material Id", the Energy-GNoME columns, cif = relative CIF path)
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import csv, hashlib, io, json, math, zipfile
import requests

SHA = '19a73444729cf142aa46669a77fca675673b59c0'
IONS = ['Na', 'Mg', 'K', 'Ca', 'Al']
RAW = f'https://raw.githubusercontent.com/paolodeangelis/Energy-GNoME/{SHA}/data/final/cathodes/insertion'
TREE = f'https://api.github.com/repos/paolodeangelis/Energy-GNoME/git/trees/{SHA}?recursive=1'
ARCHIVE = f'https://codeload.github.com/paolodeangelis/Energy-GNoME/zip/{SHA}'
OUT = config.ROOT / 'data/energy_gnome/2026-10-05'
CONF = 'AI-experts confidence (-)'


def confidence(r):
    v = r.get(CONF)
    return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else -math.inf


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, expected = [], {}
    for ion in IONS:
        raw = requests.get(f'{RAW}/{ion}/candidates.json', timeout=60)
        raw.raise_for_status()
        (OUT / f'{ion}_candidates.json').write_bytes(raw.content)
        j = raw.json()
        part = [{'ion': ion, 'id': f'{ion}:{j["Material Id"][i]}', **{k: v[i] for k, v in j.items()},
                 'cif': f'cif/{ion}/{j["Material Id"][i]}.CIF'} for i in j['Material Id']]
        part.sort(key=lambda r: (-confidence(r), str(r['Material Id'])))
        rows += part
        for r in part:
            expected[f'data/final/cathodes/insertion/{ion}/cif/{r["Material Id"]}.CIF'] = OUT / r['cif']
        print(ion, len(part), 'candidates', flush=True)

    tree = requests.get(TREE, timeout=60)
    tree.raise_for_status()
    blobs = {x['path']: x['sha'] for x in tree.json()['tree'] if x['type'] == 'blob'}
    missing = [p for p in expected if p not in blobs]
    if missing:
        raise SystemExit(f'{len(missing)} CIF files not in the commit, e.g. {missing[0]}')
    print('downloading the source archive', flush=True)
    archive = requests.get(ARCHIVE, timeout=(30, 600))
    archive.raise_for_status()
    n = 0
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        for name in z.namelist():
            p = name.split('/', 1)[-1]
            if p not in expected:
                continue
            data = z.read(name)
            if hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest() != blobs[p]:
                raise SystemExit(f'hash mismatch: {p}')
            expected[p].parent.mkdir(parents=True, exist_ok=True)
            expected[p].write_bytes(data)
            n += 1
    if n != len(expected):
        raise SystemExit(f'only {n} of {len(expected)} CIF files found in the archive')

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / 'candidates.csv', 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'{len(rows)} candidates and {n} CIF files written to {OUT}')


if __name__ == '__main__':
    main()
