"""Write structure description cards for the MP intermediate-training materials chosen by mp_pretrain_data.py.

Cards are made exactly as for the battery data (card_rev = 2): symmetry with symprec 0.01 and angle_tolerance 5,
bond-valence oxidation states and charge compensation from make_texts.py, the Robocrystallographer condensed structure
passed once through JSON, and card_text from cards.py.
Faster path with identical output: AFLOW prototypes that cannot match (different number of elements or no element
mapping giving the same fractional composition) are skipped before StructureMatcher.fit_anonymous; site fingerprints
are computed once; the molecule namer is built once per process; bonded-site queries are cached; bond-angle and
next-nearest-neighbour summaries, which the card does not use, are skipped (see condense_for_card).
--check and --check-mp recompute stored cards and compare them character by character.
Runtime: up to --nproc single-thread worker processes; each structure has a --timeout limit (timeouts are logged in
cards_failed.jsonl, not retried); below --min-free-gb free memory no new work is sent, and 0.5 GB lower the largest
worker is stopped and its structure queued once more. Materials are processed in materials.jsonl order, output is
appended and finished ids are skipped, so runs can be resumed. Only one generator may write to a folder
(cards_running.pid).
  --out-dir DIR: folder with materials.jsonl and archive_structures.jsonl.gz; cards and checks are written here
  --reuse-from DIR: copy cards with the same id, working ion and formula from DIR/cards.jsonl; values come from
    this folder's materials.jsonl; copied rows carry reused_from
  --freeze-code: copy make_texts.py and cards.py to {out-dir}/_code/ and load them from there, so one batch uses one
    version of the card code; their sha1 is recorded in the progress file

Usage:  python -I -X utf8 cathodebert/text_gen/mp_pretrain_cards.py --check 50     (--mode full / original for reference)
        python -I -X utf8 cathodebert/text_gen/mp_pretrain_cards.py --check-mp 400
        python -I -X utf8 cathodebert/text_gen/mp_pretrain_cards.py [--n 0] [--nproc 10] [--timeout 60] [--min-free-gb 4]
        ten ions: ... --out-dir $CATHODEBERT_LARGE/mp_pretrain_all --reuse-from $CATHODEBERT_LARGE/mp_pretrain --freeze-code
Output (--out-dir, default $CATHODEBERT_LARGE/mp_pretrain/):
  cards.jsonl: one material per line (id, working ion, formula, card, energy above hull, formation energy, band gap,
    number of sites, time); cards_failed.jsonl: timed-out or failed ids with reason;
  cards_progress.json: progress, speed, expected finish, finished = true when done;
  check_cards.json, check_cards_mp.json (with _full, _original suffixes): check results;
  cards_running.pid: process id of the running generator
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, collections, copy, gzip, itertools, json, os, random, sys, time, warnings, zlib

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_k, '1')  # one thread per process
import multiprocessing as mp  # noqa: E402
from multiprocessing.connection import wait  # noqa: E402
from pathlib import Path  # noqa: E402

NEW = config.ROOT
config.setup_path()
OUT = (config.LARGE / 'mp_pretrain')
VALUES = ['energy_above_hull', 'formation_energy_per_atom', 'band_gap']
CODE_FILES = ('make_texts.py', 'cards.py')  # card code (copied by --freeze-code)

# ---------------- worker process ----------------
_BASE = {}


def may_match(sm, p, s):
    """Same first two checks as StructureMatcher._anonymous_match: False if the number of elements differs or no element
    mapping gives the same fractional composition."""
    from pymatgen.core import Composition
    if sm._subset:
        return True
    c1, c2 = p.composition, s.composition
    sp1, sp2 = c1.elements, c2.elements
    if len(sp1) != len(sp2):
        return False
    h2 = sm._comparator.get_hash(c2)
    for perm in itertools.permutations(sp2):
        m = dict(zip(sp1, perm))
        if sm._comparator.get_hash(Composition({m[k]: v for k, v in c1.items()})) == h2:
            return True
    return False


def mineral_matcher(original=False):
    """New mineral matcher per structure (robocrys defaults). The mineral database is read once per process, impossible
    AFLOW prototypes are skipped, and a precomputed fingerprint (m._pre = (structure, fingerprint)) is reused."""
    from robocrys.condense.mineral import MineralMatcher, ReducedAflowPrototypeMatcher, _get_row_data
    from robocrys.condense.fingerprint import get_fingerprint_distance
    if original:
        return MineralMatcher()
    if 'm' not in _BASE:
        class Filtered(ReducedAflowPrototypeMatcher):
            def _match_prototype(self, structure_matcher, s):
                tags = []
                for _, row in self._mineral_db.iterrows():
                    if may_match(structure_matcher, row['structure'], s) and structure_matcher.fit_anonymous(row['structure'], s):
                        tags.append(_get_row_data(row))
                return tags

        class Fast(MineralMatcher):
            def get_aflow_matches(self, structure):
                self._set_distance_matrix(structure)
                return Filtered(initial_ltol=self.initial_ltol, initial_stol=self.initial_stol, initial_angle_tol=self.initial_angle_tol,
                                mineral_db=self._mineral_db).get_prototypes(structure)

            def _set_distance_matrix(self, structure):
                pre = getattr(self, '_pre', None)
                if pre is None or structure is not pre[0]:
                    return super()._set_distance_matrix(structure)
                if self._structure == structure and self._mineral_db is not None:
                    return
                # as in robocrys; its recomputation for fingerprint norm < 0.4 gives the same result and is skipped
                fp = pre[1]
                data = self.mineral_db.copy()
                data['distance'] = data['fingerprint'].apply(lambda x: get_fingerprint_distance(x, fp))
                self._mineral_db = data.sort_values(by='distance')
                self._structure = structure

        _BASE['m'] = Fast()
    m = copy.copy(_BASE['m'])  # share the loaded mineral database (read-only; _set_distance_matrix copies before changing)
    m._structure, m._mineral_db, m._pre = None, None, None
    return m


def condense_for_card(structure):
    """Step-by-step equivalent of robocrys StructureCondenser().condense_structure (same functions, parameters, order
    and failure cases), with repeated or unused work removed:
      - site fingerprints (CrystalNNFingerprint "ops") computed once; the structure fingerprint for mineral matching is
        their mean and standard deviation over sites;
      - MoleculeNamer built once per process;
      - bond-angle and next-nearest-neighbour summaries skipped (not used by the card);
      - get_connected_sites of the bonded structure cached (the graph does not change)."""
    import inspect
    import numpy as np
    from matminer.featurizers.structure import SiteStatsFingerprint
    from matminer.featurizers.utils.stats import PropertyStats
    from pymatgen.analysis.dimensionality import get_structure_components
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from robocrys import StructureCondenser
    import robocrys.condense.condenser as rcc
    from robocrys.condense.component import components_are_vdw_heterostructure, get_vdw_heterostructure_information
    from robocrys.condense.site import SiteAnalyzer
    sc = StructureCondenser(mineral_matcher=mineral_matcher())  # defaults otherwise: conventional cell, symprec 0.01, CrystalNN
    assert sc.use_conventional_cell and not sc.use_symmetry_equivalent_sites
    structure = structure.get_sorted_structure()
    structure.translate_sites(range(structure.num_sites), [1, 1, 1])
    sga = SpacegroupAnalyzer(structure, symprec=sc.symprec)
    structure = sga.get_conventional_standard_structure()
    bonded = sc.near_neighbors.get_bonded_structure(structure)
    _cs, _memo = bonded.get_connected_sites, {}

    def connected_sites(n, jimage=(0, 0, 0)):  # cached per (site, image)
        k = (n, tuple(int(x) for x in jimage))
        if k not in _memo:
            _memo[k] = _cs(n, jimage=jimage)
        return _memo[k]

    bonded.get_connected_sites = connected_sites
    components = get_structure_components(bonded, inc_orientation=True, inc_site_ids=True, inc_molecule_graph=True)
    dimensionality = max(c['dimensionality'] for c in components)
    ssf = SiteStatsFingerprint.from_preset('CrystalNNFingerprint_ops', stats=None)  # as robocrys get_site_fingerprints
    vals = ssf.featurize(bonded.structure)
    if bonded.structure is structure:  # as robocrys get_structure_fingerprint: mean and std_dev of site fingerprints
        sc.mineral_matcher._pre = (structure, np.array([PropertyStats().calc_stat(op, st) for op in vals for st in ('mean', 'std_dev')]))
    mineral = sc._condense_mineral(structure, components)
    formula = sc._condense_formula(structure, components)
    data = {'formula': formula, 'spg_symbol': sga.get_space_group_symbol(), 'crystal_system': sga.get_crystal_system(),
            'mineral': mineral, 'dimensionality': dimensionality}
    sa = SiteAnalyzer.__new__(SiteAnalyzer)  # as SiteAnalyzer.__init__, reusing the fingerprints above
    dflt = {k: v.default for k, v in inspect.signature(SiteAnalyzer.__init__).parameters.items() if v.default is not inspect.Parameter.empty}
    sa.bonded_structure, sa.use_iupac_formula, sa.minimum_geometry_op = bonded, dflt['use_iupac_formula'], dflt['minimum_geometry_op']
    sa.site_fingerprints = [dict(zip(ssf.feature_labels(), x)) for x in np.array(vals).T]
    equivalent = SpacegroupAnalyzer(bonded.structure, symprec=sc.symprec).get_symmetry_dataset().equivalent_atoms
    sa.equivalent_sites = sa._calculate_equivalent_sites()
    sa.symmetry_labels = sa._calculate_symmetry_labels(equivalent.tolist())
    data['sites'] = sa.get_all_site_summaries()
    data['distances'] = sa.get_all_bond_distance_summaries()
    if 'namer' not in _BASE:
        _BASE['namer'] = rcc.MoleculeNamer()
    orig, rcc.MoleculeNamer = rcc.MoleculeNamer, (lambda: _BASE['namer'])  # temporary swap; single-threaded process
    try:
        data['components'], data['component_makeup'] = sc._condense_components(components, sga, sa)
    finally:
        rcc.MoleculeNamer = orig
    data['vdw_heterostructure_info'] = (get_vdw_heterostructure_information(components, use_iupac_formula=sc.use_iupac_formula,
                                                                            use_common_formulas=sc.use_common_formulas)
                                        if components_are_vdw_heterostructure(components) else None)
    return data


def make_card(s, ion, mode='fast'):
    """Structure -> (card, info). mode: fast = this script's path; full = robocrys condense_structure with the filtered
    mineral matcher; original = unmodified robocrys (for checks)."""
    import make_texts as mt
    from cards import card_text
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    from robocrys import StructureCondenser
    sym = {}
    try:  # as the symprec 0.01 pass in make_texts.work
        a = SpacegroupAnalyzer(s, symprec=0.01, angle_tolerance=5)
        sym['spg_0.01'], sym['spg_num_0.01'] = a.get_space_group_symbol(), a.get_space_group_number()
        sym['crystal_system'] = a.get_crystal_system()
    except Exception:
        sym['spg_0.01'], sym['spg_num_0.01'] = 'P1', 1
        sym.setdefault('crystal_system', 'triclinic')
    ox, method = mt.oxidation(s)
    xm = mt.x_max(s, ion, ox)
    info = {'ox_method': method}
    cond = None
    try:
        if mode == 'fast':
            c = condense_for_card(s)
        else:
            c = StructureCondenser(mineral_matcher=mineral_matcher(mode == 'original')).condense_structure(s)
        cond = mt._restore_keys(json.loads(json.dumps(c, default=mt._jsonable)))  # JSON round trip, as in make_texts.py / postprocess_texts.py
    except Exception as e:
        info['robocrys_error'] = repr(e)[:200]
    card, info['n_mismatch'] = card_text(s, ion, sym, cond, ox, xm)
    return card, info


def work(task):
    """task = (id, ion, compressed structure JSON, mode)"""
    from pymatgen.core import Structure
    mid, ion, blob, mode = task
    t0 = time.time()
    try:
        s = Structure.from_dict(json.loads(zlib.decompress(blob)))
        card, info = make_card(s, ion, mode)
        return {'id': mid, 'card': card, 'n_sites': len(s), **info, 'seconds': round(time.time() - t0, 2)}
    except Exception as e:
        return {'id': mid, 'error': repr(e)[:300], 'seconds': round(time.time() - t0, 2)}


def _worker(conn, code_dir=None):
    warnings.filterwarnings('ignore')
    if code_dir:  # --freeze-code: load make_texts and cards from the copies
        sys.path.insert(0, code_dir)
    import make_texts, cards  # noqa: F401  import before reporting ready, so import time is not counted in the timeout
    import robocrys  # noqa: F401
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer  # noqa: F401
    from pymatgen.analysis.bond_valence import BVAnalyzer  # noqa: F401
    from pymatgen.analysis.dimensionality import get_structure_components  # noqa: F401
    from matminer.featurizers.structure import SiteStatsFingerprint  # noqa: F401
    mineral_matcher()
    conn.send('ready')
    while True:
        try:
            task = conn.recv()
        except (EOFError, OSError):
            break
        if task is None:
            break
        conn.send(work(task))


# ---------------- main process: scheduling, timeouts, memory ----------------
def free_gb():
    import psutil
    return psutil.virtual_memory().available / 1e9


def rss_gb(p):
    import psutil
    try:
        return psutil.Process(p.pid).memory_info().rss / 1e9
    except Exception:
        return 0.0


def run(tasks, on_result, nproc, timeout, min_free, log_every=200, total_note=None, code_dir=None):
    """tasks: [(id, ion, compressed structure, mode)]; on_result(record) is called once per structure (failures carry
    'failed'); code_dir: folder the workers load make_texts and cards from (None = the package copies)."""
    ctx = mp.get_context('spawn')
    todo = collections.deque(tasks)
    retried = set()
    ws, t0, n_done, last_mem, free, last_log, last_low = [], time.time(), 0, 0.0, free_gb(), time.time(), 0.0
    stats = collections.Counter()

    def start():
        a, b = ctx.Pipe()
        p = ctx.Process(target=_worker, args=(b, code_dir), daemon=True)
        p.start()
        b.close()
        return {'p': p, 'c': a, 'state': 'starting', 'task': None, 't': time.time()}

    def stop(w):
        try:
            w['p'].kill()
            w['p'].join(5)
        except Exception:
            pass
        try:
            w['c'].close()
        except Exception:
            pass

    for _ in range(min(nproc, len(todo))):
        ws.append(start())
    while todo or any(w['state'] == 'busy' for w in ws):
        now = time.time()
        if now - last_mem > 3:
            free, last_mem = free_gb(), now
            if free < min_free:  # low memory: close idle workers, keep at least 2
                last_low = now
                for w in [w for w in ws if w['state'] in ('idle', 'starting')]:
                    if len(ws) <= 2:
                        break
                    stop(w)
                    ws.remove(w)
                    stats['worker_closed_low_mem'] += 1
            if free < min_free - 0.5:  # still low: stop the largest busy worker, requeue its structure once
                busy = [w for w in ws if w['state'] == 'busy']
                if busy:
                    w = max(busy, key=lambda w: rss_gb(w['p']))
                    stop(w)
                    ws.remove(w)
                    stats['worker_killed_low_mem'] += 1
                    if w['task'][0] in retried:
                        on_result({'id': w['task'][0], 'failed': 'memory', 'seconds': round(now - w['t'], 1)})
                        n_done += 1
                    else:
                        retried.add(w['task'][0])
                        todo.append(w['task'])
            if free > min_free + 2 and len(ws) < nproc and todo and now - last_low > 30:  # add workers back after memory has recovered for 30 s
                ws.append(start())
            if not ws and todo:
                ws.append(start())
        # send work
        for w in ws:
            if w['state'] == 'idle' and todo and free >= min_free:
                w['task'] = todo.popleft()
                w['c'].send(w['task'])
                w['state'], w['t'] = 'busy', time.time()
        # collect results
        live = [w for w in ws if w['state'] in ('busy', 'starting')]
        ready = wait([w['c'] for w in live], timeout=1.0) if live else (time.sleep(1.0) or [])
        for w in live:
            if w['c'] not in ready:
                continue
            try:
                msg = w['c'].recv()
            except (EOFError, OSError):
                msg = None
            if msg == 'ready':
                w['state'] = 'idle'
                continue
            if msg is None:  # worker died
                if w['state'] == 'busy':
                    on_result({'id': w['task'][0], 'failed': 'worker_crashed', 'seconds': round(time.time() - w['t'], 1)})
                    n_done += 1
                stop(w)
                ws[ws.index(w)] = start()
                stats['worker_crashed'] += 1
                continue
            if 'error' in msg:
                msg['failed'] = 'error'
            on_result(msg)
            n_done += 1
            w['state'], w['task'] = 'idle', None
        # timeouts
        for i, w in enumerate(ws):
            if w['state'] == 'busy' and time.time() - w['t'] > timeout:
                on_result({'id': w['task'][0], 'failed': 'timeout', 'seconds': round(time.time() - w['t'], 1)})
                n_done += 1
                stats['timeout'] += 1
                stop(w)
                ws[i] = start()
            elif w['state'] == 'starting' and time.time() - w['t'] > 300:
                stop(w)
                ws[i] = start()
                stats['worker_start_slow'] += 1
        if log_every and (n_done and time.time() - last_log > 60):
            el = time.time() - t0
            left = len(todo) + sum(w['state'] == 'busy' for w in ws)
            rate = n_done / el
            print(f'{time.strftime("%m-%d %H:%M:%S")} done {n_done}, left {left}, {rate * 3600:.0f} per hour, '
                  f'about {left / rate / 3600:.2f} h to go, workers {len(ws)}, free memory {free:.1f} GB, {dict(stats)}', flush=True)
            if total_note:
                total_note(n_done, left, rate, free, dict(stats))
            last_log = time.time()
    for w in ws:
        try:
            w['c'].send(None)
        except Exception:
            pass
        stop(w)
    return dict(stats)


# ---------------- check: recompute stored cards and compare ----------------
def check(n, args, mp_cards=False):
    """mp_cards = False: sample n battery positives and n negatives (seed 42) and compare with data/texts;
    mp_cards = True: recompute the first n cards of cards.jsonl with --mode and compare."""
    tasks, stored, groups = [], {}, {}
    if mp_cards:
        recs = []
        for line in open(OUT / 'cards.jsonl', encoding='utf-8'):
            if line.endswith('\n') and len(recs) < n:
                recs.append(json.loads(line))
        want = {r['id']: r for r in recs}
        for line in gzip.open(OUT / 'archive_structures.jsonl.gz', 'rt', encoding='utf-8'):
            mid = line[8:line.index('"', 8)]
            if mid in want:
                stored[mid], groups[mid] = want[mid]['card'], 'mp_cards'
                tasks.append((mid, want[mid]['ion'], zlib.compress(line[line.index('"structure": ') + 13:line.rindex('}')].encode()), args.mode))
    else:
        src = {}
        for line in gzip.open(NEW / 'data/dataset/positives.jsonl.gz', 'rt', encoding='utf-8'):
            d = json.loads(line)
            src.setdefault(f'pos:{d["ion"]}:{d["material_id"]}', (d['ion'], d['structure']))
        for line in gzip.open(NEW / 'data/dataset/negatives.jsonl.gz', 'rt', encoding='utf-8'):
            d = json.loads(line)
            src[d['id']] = (d['ion'], d['structure'])
        for g in ('positives', 'negatives'):
            recs = {}
            for line in open(NEW / f'data/texts/{g}.jsonl', encoding='utf-8'):
                d = json.loads(line)
                recs[d['id']] = d
            pick = random.Random(42).sample(sorted(k for k, d in recs.items() if d.get('card_rev') == 2), n)
            for k in pick:
                stored[k] = recs[k]['card']
                groups[k] = g
                ion, sd = src[k]
                tasks.append((k, ion, zlib.compress(json.dumps(sd).encode()), args.mode))
    res = {}
    t0 = time.time()
    run(tasks, lambda r: res.__setitem__(r['id'], r), args.nproc, args.timeout, args.min_free_gb, log_every=0)
    wall = time.time() - t0
    out = {'reference': 'cards.jsonl (first n)' if mp_cards else 'data/texts/{positives,negatives}.jsonl (n sampled at random from each, seed 42)',
           'n_per_group': n, 'mode': args.mode, 'wall_seconds': round(wall, 1), 'nproc': args.nproc, 'by_group': {}, 'mismatches': []}
    for g in sorted(set(groups.values())):
        ks = [k for k in groups if groups[k] == g]
        same = [k for k in ks if res.get(k, {}).get('card') == stored[k]]
        secs = sorted(res[k]['seconds'] for k in ks if 'seconds' in res.get(k, {}))
        out['by_group'][g] = {'n': len(ks), 'identical': len(same), 'failed': sum('failed' in res.get(k, {}) for k in ks),
                              'seconds_median': secs[len(secs) // 2] if secs else None, 'seconds_mean': round(sum(secs) / len(secs), 2) if secs else None,
                              'seconds_max': secs[-1] if secs else None, 'with_prototype': sum('| prototype:' in stored[k] for k in ks)}
        for k in ks:
            if k not in same:
                out['mismatches'].append({'id': k, 'stored': stored[k], 'new': res.get(k, {}).get('card'), 'info': {a: b for a, b in res.get(k, {}).items() if a != 'card'}})
    name = ('check_cards_mp' if mp_cards else 'check_cards') + ('' if args.mode == 'fast' else '_' + args.mode) + '.json'
    json.dump(out, open(OUT / name, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != 'mismatches'}, ensure_ascii=False, indent=1))
    print('mismatches', len(out['mismatches']), 'ids', [m['id'] for m in out['mismatches']][:20])


# ---------------- generation ----------------
def _done_ids(path):
    ids = set()
    if path.exists():
        for line in open(path, encoding='utf-8'):
            try:
                ids.add(json.loads(line)['id'])
            except Exception:
                continue  # partial line from an interrupted run
    return ids


def _fix_tail(path):
    """Cut a partial last line left by an interrupted run."""
    if path.exists() and path.stat().st_size:
        with open(path, 'rb+') as f:
            data = f.read()
            if not data.endswith(b'\n'):
                f.seek(data.rfind(b'\n') + 1)
                f.truncate()


def _single_instance(out):
    """Allow one generator per folder: exit if the process in cards_running.pid is alive and runs mp_pretrain_cards."""
    import psutil
    pid_path = out / 'cards_running.pid'
    if pid_path.exists():
        try:
            pid = int(pid_path.read_text().strip())
            if pid != os.getpid() and any('mp_pretrain_cards' in c for c in psutil.Process(pid).cmdline()):
                sys.exit(f'{out} already has a running generator (process {pid}); stop it first to restart (taskkill /PID {pid} /T /F)')
        except (ValueError, psutil.Error):
            pass
    pid_path.write_text(str(os.getpid()))


def freeze_code(out):
    """--freeze-code: copy make_texts.py and cards.py to {out}/_code/ (kept if present); return (folder, info)."""
    import hashlib, shutil
    d = out / '_code'
    d.mkdir(parents=True, exist_ok=True)
    for f in CODE_FILES:
        if not (d / f).exists():
            shutil.copyfile(config.PKG / 'text_gen' / f, d / (f + '.tmp'))  # atomic write via temporary file
            os.replace(d / (f + '.tmp'), d / f)

    def sha(p):
        return hashlib.sha1(p.read_bytes()).hexdigest()[:12]
    return str(d), {'dir': str(d), 'sha1': {f: sha(d / f) for f in CODE_FILES}, 'tools_sha1_at_start': {f: sha(config.PKG / 'text_gen' / f) for f in CODE_FILES}}


def reuse_cards(src, mats, done, ok_path):
    """--reuse-from: copy cards (card_rev 2) with the same id, working ion and formula from src/cards.jsonl; values and
    number of sites come from this folder's materials.jsonl; finished ids are skipped. Return the number copied."""
    old = {}
    for line in open(Path(src) / 'cards.jsonl', encoding='utf-8'):
        try:
            d = json.loads(line)
        except Exception:
            continue
        old[d['id']] = d
    n = 0
    with open(ok_path, 'a', encoding='utf-8') as fo:
        for m in mats:
            o = old.get(m['id'])
            if m['id'] in done or not o or o.get('card_rev') != 2 or not o.get('card') or (o['ion'], o['formula']) != (m['ion'], m['formula']):
                continue
            fo.write(json.dumps({'id': m['id'], 'ion': m['ion'], 'formula': m['formula'], 'card': o['card'], **{k: m[k] for k in VALUES},
                                 'nsites': m['nsites'], 'card_rev': 2, 'ox_method': o.get('ox_method'), 'robocrys_error': o.get('robocrys_error'),
                                 'n_mismatch': o.get('n_mismatch'), 'seconds': o.get('seconds'), 'reused_from': str(src)}, ensure_ascii=False) + '\n')
            done.add(m['id'])
            n += 1
    return n


def generate(args):
    try:  # keep Windows awake while running (released on exit)
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
    except Exception:
        pass
    _single_instance(OUT)
    mats = [json.loads(l) for l in open(OUT / 'materials.jsonl', encoding='utf-8')]
    mats = mats[:args.n] if args.n else mats
    ok_path, fail_path, prog_path = OUT / 'cards.jsonl', OUT / 'cards_failed.jsonl', OUT / 'cards_progress.json'
    for p in (ok_path, fail_path):
        _fix_tail(p)
    done = _done_ids(ok_path) | _done_ids(fail_path)
    n_reused = reuse_cards(args.reuse_from, mats, done, ok_path) if args.reuse_from else 0
    code_dir, code_info = freeze_code(OUT) if args.freeze_code else (None, None)
    meta = {m['id']: m for m in mats if m['id'] not in done}
    print(f'total {len(mats)}, already finished or failed {len(mats) - len(meta)}, this run {len(meta)} materials'
          + (f' (copied from {args.reuse_from}: {n_reused} of the finished)' if args.reuse_from else '')
          + (f'; make_texts.py, cards.py loaded from {code_dir}' if code_dir else ''), flush=True)
    blobs = {}
    for line in gzip.open(OUT / 'archive_structures.jsonl.gz', 'rt', encoding='utf-8'):
        mid = line[8:line.index('"', 8)]  # each line is {"id": "mp-...", "structure": {...}}
        if mid in meta:
            blobs[mid] = zlib.compress(line[line.index('"structure": ') + 13:line.rindex('}')].encode())  # keep only the compressed structure
    tasks = [(m, meta[m]['ion'], blobs[m], args.mode) for m in meta if m in blobs]  # materials.jsonl order
    t0, cnt = time.time(), collections.Counter()
    fo, ff = open(ok_path, 'a', encoding='utf-8'), open(fail_path, 'a', encoding='utf-8')

    def note(n_done, left, rate, free, stats, finished=False):
        prog = {'total': len(mats), 'done_before_this_run': len(mats) - len(meta), 'done_this_run': n_done, 'left': left,
                'ok_this_run': cnt['ok'], 'failed_this_run': cnt['failed'], 'per_hour': round(rate * 3600),
                'eta': time.strftime('%Y-%m-%d %H:%M', time.localtime(time.time() + left / rate)) if left and n_done and rate > 0 else None,
                'free_gb': round(free, 1), 'workers': stats, 'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'finished': finished}
        if args.reuse_from:
            prog['reused_this_run'] = n_reused
        if code_info:
            prog['code'] = code_info
        tmp = prog_path.with_suffix('.tmp')
        json.dump(prog, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        os.replace(tmp, prog_path)

    def on_result(r):
        m = meta[r['id']]
        if 'failed' in r:
            cnt['failed'] += 1
            ff.write(json.dumps({'id': r['id'], 'ion': m['ion'], 'formula': m['formula'], 'nsites': m['nsites'], 'reason': r['failed'],
                                 'error': r.get('error'), 'seconds': r.get('seconds')}, ensure_ascii=False) + '\n')
            ff.flush()
            return
        cnt['ok'] += 1
        fo.write(json.dumps({'id': r['id'], 'ion': m['ion'], 'formula': m['formula'], 'card': r['card'], **{k: m[k] for k in VALUES},
                             'nsites': m['nsites'], 'card_rev': 2, 'ox_method': r.get('ox_method'), 'robocrys_error': r.get('robocrys_error'),
                             'n_mismatch': r.get('n_mismatch'), 'seconds': r['seconds']}, ensure_ascii=False) + '\n')
        if cnt['ok'] % 20 == 0:
            fo.flush()

    note(0, len(tasks), 1e-9, free_gb(), {})
    stats = run(tasks, on_result, args.nproc, args.timeout, args.min_free_gb, total_note=note, code_dir=code_dir)
    fo.close()
    ff.close()
    el = time.time() - t0
    note(len(tasks), 0, len(tasks) / max(el, 1), free_gb(), stats, finished=True)
    print(f'{time.strftime("%m-%d %H:%M:%S")} all done: this run {len(tasks)}, ok {cnt["ok"]}, failed {cnt["failed"]}, time {el / 3600:.2f} h, {stats}', flush=True)


def main():
    global OUT  # replaced by --out-dir
    if hasattr(sys.stdout, 'reconfigure'):  # avoid crashes on non-UTF-8 consoles
        sys.stdout.reconfigure(errors='replace')
    warnings.filterwarnings('ignore')
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', type=int, default=0, help='check cards on N battery positives and N negatives')
    ap.add_argument('--check-mp', type=int, default=0, help='recompute the first N cards of cards.jsonl with --mode and compare')
    ap.add_argument('--mode', choices=['fast', 'full', 'original'], default='fast',
                    help='fast = this script (default); full = robocrys condense_structure + filtered mineral matcher; original = unmodified robocrys')
    ap.add_argument('--n', type=int, default=0, help='only the first N of materials.jsonl (0 = all)')
    ap.add_argument('--nproc', type=int, default=10)
    ap.add_argument('--timeout', type=float, default=60)
    ap.add_argument('--min-free-gb', type=float, default=4.0)
    ap.add_argument('--out-dir', type=config.path_arg, default=OUT, help='data folder: reads materials.jsonl and structures, writes cards and checks (default mp_pretrain)')
    ap.add_argument('--reuse-from', type=Path, default=None, help='copy cards with the same id, working ion and formula from this folder\'s cards.jsonl')
    ap.add_argument('--freeze-code', action='store_true', help='copy make_texts.py, cards.py to {out-dir}/_code/ and load them from there')
    args = ap.parse_args()
    OUT = args.out_dir
    if args.check:
        check(args.check, args)
    elif args.check_mp:
        check(args.check_mp, args, mp_cards=True)
    else:
        generate(args)


if __name__ == '__main__':
    main()
