"""Detect symmetry and write the text inputs for every structure.

Structures: positives (discharged state, unique material IDs), negatives and the 8,991 Energy-GNoME candidates (CIF).
Fields per structure:
  symmetry         space group at symprec 0.01 and 0.1 (candidate CIFs are P1, so symmetry is re-detected)
  card             structure description card: fixed English "field: value" template, computed from the structure only
  robocrys         Robocrystallographer description
  material_string  CSLLM crystal string (pymatgen primitive cell, symprec 0.01, angle_tolerance 5; PyXtal Wyckoff sites)
  x_max            charge compensation: electrons the framework can give at common maximum oxidation states (bond
                   valence oxidation states) / electrons needed to remove all working ions, capped at 1
The Robocrystallographer condensed structures (the slowest step) are also saved under $CATHODEBERT_LARGE, so new
descriptions can be built from load_condensed() in seconds. Resumable: IDs present in both outputs are skipped.

Usage:  python -I -X utf8 cathodebert/text_gen/make_texts.py [number of processes, default 16]
Output: data/texts/{positives,negatives,candidates}.jsonl, $CATHODEBERT_LARGE/robocrys_condensed/{same names}.jsonl
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import collections, csv, gzip, json, os, sys, time, warnings
from multiprocessing import Pool
from pathlib import Path

NEW = config.ROOT
ROOT = config.ROOT / 'external'   # third-party files downloaded by the user
OUT = NEW / 'data/texts'
COND = (config.LARGE / 'robocrys_condensed')
Z = {'Na': 1, 'K': 1, 'Mg': 2, 'Ca': 2, 'Al': 3,
     'Li': 1, 'Rb': 1, 'Cs': 1, 'Zn': 2, 'Y': 3}  # working-ion charge; the last five are for intermediate-task training
ANIONS = {'O', 'F', 'S', 'Se', 'Te', 'Cl', 'Br', 'I', 'N'}
POLY_CENTERS = {'P', 'Si', 'S', 'B', 'C', 'As', 'Se', 'Ge', 'Sb', 'N', 'V', 'Mo', 'W', 'Cr'}
# common maximum oxidation states
MAXOX = {'Ti': 4, 'V': 5, 'Cr': 4, 'Mn': 4, 'Fe': 3, 'Co': 4, 'Ni': 4, 'Cu': 3, 'Zr': 4, 'Nb': 5, 'Mo': 6, 'Ru': 5, 'Rh': 4, 'Pd': 4, 'Ag': 2, 'Hf': 4, 'Ta': 5, 'W': 6, 'Re': 7, 'Os': 6,
         'Ir': 5, 'Pt': 4, 'Au': 3, 'Sn': 4, 'Sb': 5, 'Bi': 5, 'Pb': 4, 'Tl': 3, 'Ge': 4, 'As': 5, 'Te': 6, 'Se': 6, 'Ce': 4, 'Pr': 4, 'Tb': 4, 'Eu': 3, 'Yb': 3, 'Sm': 3}


def oxidation(s):
    from pymatgen.analysis.bond_valence import BVAnalyzer
    if len(s) <= 160:
        try:
            v = BVAnalyzer().get_valences(s)
            return [float(a) for a in v], 'bond_valence'
        except Exception:
            pass
    try:
        g = s.composition.reduced_composition.oxi_state_guesses()
        if g:
            return [float(g[0][x.specie.symbol]) for x in s], 'composition_guess'
    except Exception:
        pass
    return None, None


def x_max(s, ion, ox):
    n_ion = sum(1 for x in s if x.specie.symbol == ion)
    need = n_ion * Z[ion]
    if ox is None or need <= 0:
        return None
    per = collections.defaultdict(float)
    for x, v in zip(s, ox):
        el = x.specie.symbol
        if el == ion or el in ANIONS:
            continue
        mx = MAXOX.get(el)
        if mx is not None and mx > v:
            per[el] += mx - v
    avail = sum(per.values())
    return {'x_max': round(min(1.0, avail / need), 2), 'electrons_needed': round(need, 2), 'electrons_available': round(avail, 2)}


def material_string(s, symprec=0.01):
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from pyxtal import pyxtal
    prim = SpacegroupAnalyzer(s, symprec=symprec, angle_tolerance=5).get_primitive_standard_structure()
    px = pyxtal()
    px._from_pymatgen(prim, tol=symprec)
    a, b, c, al, be, ga = [float(x.replace(' ', '')) for x in str(px.lattice).split(',')[:-1]]
    sites = [f"({x.specie}-{x.wp.multiplicity}{x.wp.letter}{x.position})" for x in px.atom_sites]
    return f"{px.group.number} |{a:.3f},{b:.3f},{c:.3f},{al:.2f},{be:.2f},{ga:.2f}| {'->'.join(sites)}", len(prim)


def card_text(s, ion, sym, cond, ox, xm):
    comp = s.composition
    els = sorted(comp.elements, key=lambda e: e.X)
    anions = [e.symbol for e in els if e.symbol in ANIONS]
    centers = set()
    if cond:  # polyanion centers: P, Si, S, B, ... with 3-4 neighbours, all anions (e.g. PO4, SiO4, SO4)
        for site in cond['sites'].values():
            nn_el = [cond['sites'][n]['element'] if n in cond['sites'] else cond['sites'].get(str(n), {}).get('element') for n in site.get('nn', [])]
            if site['element'] in POLY_CENTERS and site['element'] not in anions and len(nn_el) in (3, 4) and all(e in ANIONS for e in nn_el):
                centers.add(site['element'])
    centers = sorted(centers)
    lat = s.lattice
    parts = [f'ion: {ion}', f'formula: {comp.reduced_formula}', f'number of elements: {len(els)}',
             f'ion fraction: {comp.get_atomic_fraction(ion):.3f}',
             f'space group: {sym["spg_0.01"]} ({sym["spg_num_0.01"]})', f'crystal system: {sym["crystal_system"]}',
             f'lattice: a {lat.a:.2f} b {lat.b:.2f} c {lat.c:.2f} alpha {lat.alpha:.1f} beta {lat.beta:.1f} gamma {lat.gamma:.1f}',
             f'volume per atom: {lat.volume / len(s):.2f}', f'density: {s.density:.2f}',
             f'anions: {" ".join(anions) if anions else "none"}', f'polyanion centers: {" ".join(centers) if centers else "none"}']
    if cond:
        parts.append(f'dimensionality: {cond.get("dimensionality")}')
        m = (cond.get('mineral') or {}).get('type')
        if m:
            parts.append(f'prototype: {m}')
        site_txt = []
        oxmap = {}
        if ox:
            for i, v in enumerate(ox):
                oxmap[i] = v
        for idx, site in cond['sites'].items():
            idx = int(idx)
            d = cond.get('distances', {}).get(idx) or cond.get('distances', {}).get(str(idx)) or {}
            dl = [x for v in d.values() for x in v]
            geo = (site.get('geometry') or {}).get('type', '')
            o = f'{oxmap[idx]:+g}' if idx in oxmap else '?'
            site_txt.append(f'{site["element"]}({o}) CN{len(site.get("nn", []))} {geo} {sum(dl) / len(dl):.2f}' if dl else f'{site["element"]}({o}) CN0')
        parts.append('sites: ' + '; '.join(site_txt))
    if xm:
        parts.append(f'charge compensation x_max: {xm["x_max"]:.2f} (electrons needed {xm["electrons_needed"]:g}, available {xm["electrons_available"]:g})')
    else:
        parts.append('charge compensation x_max: not estimable')
    return ' | '.join(parts)


def _restore_keys(o):
    if isinstance(o, dict):
        return {(int(k) if isinstance(k, str) and k.lstrip('-').isdigit() else k): _restore_keys(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_restore_keys(x) for x in o]
    return o


def load_condensed(group):
    """Read Robocrystallographer condensed structures: {id: condensed dict}, ready for StructureDescriber().describe()."""
    out = {}
    for line in open(COND / f'{group}.jsonl', encoding='utf-8'):
        d = json.loads(line)
        out[d['id']] = _restore_keys(d['condensed']) if d['condensed'] else None
    return out


def _jsonable(o):
    return o.tolist() if hasattr(o, 'tolist') else str(o)


def work(task):
    warnings.filterwarnings('ignore')
    from pymatgen.core import Structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    gid, ion, src = task
    rec = {'id': gid, 'ion': ion}
    t0 = time.time()
    try:
        s = Structure.from_dict(src) if isinstance(src, dict) else Structure.from_file(src)
    except Exception as e:
        rec['error'] = 'structure: ' + repr(e)[:200]
        return rec
    rec['n_sites'] = len(s)
    sym = {}
    for tol in (0.01, 0.1):
        try:
            a = SpacegroupAnalyzer(s, symprec=tol, angle_tolerance=5)
            sym[f'spg_{tol}'], sym[f'spg_num_{tol}'] = a.get_space_group_symbol(), a.get_space_group_number()
            if tol == 0.01:
                sym['crystal_system'] = a.get_crystal_system()
        except Exception:
            sym[f'spg_{tol}'], sym[f'spg_num_{tol}'] = 'P1', 1
            sym.setdefault('crystal_system', 'triclinic')
    rec['symmetry'] = sym
    ox, method = oxidation(s)
    rec['ox_method'] = method
    xm = x_max(s, ion, ox)
    rec['x_max'] = xm
    cond = None
    try:
        from robocrys import StructureCondenser, StructureDescriber
        cond = StructureCondenser().condense_structure(s)
        rec['_condensed'] = json.dumps(cond, default=_jsonable)
        rec['robocrys'] = StructureDescriber().describe(cond)
    except Exception as e:
        rec['robocrys'] = ''
        rec['robocrys_error'] = repr(e)[:200]
    try:
        rec['card'] = card_text(s, ion, sym, cond, ox, xm)
    except Exception as e:
        rec['card'] = ''
        rec['card_error'] = repr(e)[:200]
    try:
        rec['material_string'], rec['n_sites_primitive'] = material_string(s)
    except Exception as e:
        rec['material_string'] = ''
        rec['ms_error'] = repr(e)[:200]
    rec['seconds'] = round(time.time() - t0, 2)
    return rec


def tasks():
    out = {'positives': [], 'negatives': [], 'candidates': []}
    seen = set()
    for line in gzip.open(NEW / 'data/dataset/positives.jsonl.gz', 'rt', encoding='utf-8'):
        d = json.loads(line)
        key = f'pos:{d["ion"]}:{d["material_id"]}'
        if key not in seen:
            seen.add(key)
            out['positives'].append((key, d['ion'], d['structure']))
    for line in gzip.open(NEW / 'data/dataset/negatives.jsonl.gz', 'rt', encoding='utf-8'):
        d = json.loads(line)
        out['negatives'].append((d['id'], d['ion'], d['structure']))
    for r in csv.DictReader(open(NEW / 'data/prescreen/pool.csv', encoding='utf-8-sig')):
        out['candidates'].append((r['id'], r['ion'], str(NEW / 'data/energy_gnome/2026-10-05' / r['cif'])))
    return out


def _read_rows(path):
    """Read complete lines (a partial last line from an interruption is dropped), unique by id."""
    rows = {}
    if path.exists():
        for line in open(path, encoding='utf-8'):
            try:
                d = json.loads(line)
            except Exception:
                continue
            rows[d['id']] = line if line.endswith('\n') else line + '\n'
    return rows


def _sync(path, cpath):
    """Before resuming, keep only the IDs present in both outputs."""
    a, b = _read_rows(path), _read_rows(cpath)
    keep = set(a) & set(b)
    for p, rows in ((path, a), (cpath, b)):
        if p.exists():
            with open(p, 'w', encoding='utf-8') as fo:
                for k, line in rows.items():
                    if k in keep:
                        fo.write(line)
    return keep


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    OUT.mkdir(parents=True, exist_ok=True)
    COND.mkdir(parents=True, exist_ok=True)
    groups = tasks()
    for g, items in groups.items():
        path, cpath = OUT / f'{g}.jsonl', COND / f'{g}.jsonl'
        done = _sync(path, cpath)
        todo = [t for t in items if t[0] not in done]
        print(g, 'total', len(items), 'done', len(done), 'todo', len(todo), flush=True)
        t = time.time()
        with Pool(nproc) as pool, open(path, 'a', encoding='utf-8') as fo, open(cpath, 'a', encoding='utf-8') as fc:
            for i, rec in enumerate(pool.imap_unordered(work, todo, chunksize=4)):
                cj = rec.pop('_condensed', None)
                fc.write('{"id": ' + json.dumps(rec['id']) + ', "condensed": ' + (cj or 'null') + '}\n')
                fo.write(json.dumps(rec, ensure_ascii=False) + '\n')
                if (i + 1) % 200 == 0:
                    fc.flush()
                    fo.flush()
                    print(g, i + 1, '/', len(todo), round(time.time() - t), 's', flush=True)
        print(g, 'finished in', round(time.time() - t), 's', flush=True)


if __name__ == '__main__':
    main()
