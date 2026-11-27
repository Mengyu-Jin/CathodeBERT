"""Structure description card.

Oxidation states are attached to each atom of the original structure as a site property, then the structure goes through
the same steps as Robocrystallographer (sort -> translate into the cell -> conventional cell at symprec 0.01), so each
oxidation state stays with its atom and matches Robocrystallographer's site numbering. Elements are checked site by site.
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import json

from make_texts import ANIONS, POLY_CENTERS


def ox_in_robocrys_frame(s, ox, symprec=0.01):
    """Structure in Robocrystallographer's frame with an 'ox' site property; None if no oxidation states."""
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    if ox is None:
        return None
    t = s.copy()
    t.add_site_property('ox', [float(v) for v in ox])
    t = t.get_sorted_structure()
    t.translate_sites(range(t.num_sites), [1, 1, 1])
    conv = SpacegroupAnalyzer(t, symprec=symprec).get_conventional_standard_structure(keep_site_properties=True)
    return conv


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
    n_mismatch = 0
    if cond:
        parts.append(f'dimensionality: {cond.get("dimensionality")}')
        m = (cond.get('mineral') or {}).get('type')
        if m:
            parts.append(f'prototype: {m}')
        conv = None
        try:
            conv = ox_in_robocrys_frame(s, ox)
        except Exception:
            conv = None
        site_txt = []
        for idx, site in cond['sites'].items():
            idx = int(idx)
            o = '?'
            if conv is not None and idx < len(conv):
                if conv[idx].specie.symbol == site['element'] and conv[idx].properties.get('ox') is not None:
                    o = f'{round(conv[idx].properties["ox"], 2):+g}'  # mixed valence keeps two decimals, e.g. +3.29
                else:
                    n_mismatch += 1
            d = cond.get('distances', {}).get(idx) or cond.get('distances', {}).get(str(idx)) or {}
            dl = [x for v in d.values() for x in v]
            geo = (site.get('geometry') or {}).get('type', '')
            site_txt.append(f'{site["element"]}({o}) CN{len(site.get("nn", []))} {geo} {sum(dl) / len(dl):.2f}' if dl else f'{site["element"]}({o}) CN0')
        parts.append('sites: ' + '; '.join(site_txt))
    if xm:
        parts.append(f'charge compensation x_max: {xm["x_max"]:.2f} (electrons needed {xm["electrons_needed"]:g}, available {xm["electrons_available"]:g})')
    else:
        parts.append('charge compensation x_max: not estimable')
    return ' | '.join(parts), n_mismatch
