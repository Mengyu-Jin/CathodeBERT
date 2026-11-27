"""Fine-tune CathodeBERT-Synth: predict whether a crystal structure can be synthesized, and compare with CSLLM.

Data: data/cathodesynth/structures_v2.jsonl. Positives (--positives): mp_exp (default) = Materials Project materials
with experimental records (DFT-relaxed structures); cod = experimental structures from COD. Negatives = theoretical
structures that CSLLM lists as highly unlikely to be synthesized. Formulas of the 1,369 battery materials are kept out
of training. Positives and negatives are balanced within bins of primitive-cell atom count (1-4, 5-8, 9-12, 13-16,
17-24, 25-32, 33-40), then split 80/10/10 into training/validation/test, grouped by reduced formula.
Model: fine-tuned from MatSciBERT (default) on the material string; early stopping on validation loss.
Evaluation: (1) own test set, by string length and atom count; (2) stratified sample of 1,694 from the CSLLM test set;
(3) known battery materials; (4) the 8,991 candidates, compared with CSLLM scores; (5) external positives from the
other source whose (formula, space group) is not in this source and not a battery formula, combined with the own
test negatives for AUC.
--round-coords N rounds all fractional coordinates to N decimals, so the number of decimals does not reveal the source.
--limit N runs a quick test into a temporary folder; --compare-out DIR is for base-model comparison (no weights saved).

Usage:  python -I -X utf8 cathodebert/training/cathodesynth_train.py [--positives mp_exp|cod] [--model matscibert] [--epochs 6] [--round-coords 4]
Output: results/cathodesynth/ (metrics_*.json, candidates_*.csv, known_materials_*.csv, csllm_test_compare_*.csv,
        external_*.csv, CathodeSynth_results_*.md); weights in $CATHODEBERT_LARGE/cathodesynth/{model}_{positives}.pt
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, csv, json, os, random, re, sys, tempfile, time
from collections import defaultdict
from pathlib import Path

NEW = config.ROOT
config.setup_path()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import finetune as F  # noqa: E402
from sklearn.metrics import accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupShuffleSplit  # noqa: E402

OUT = NEW / 'results/cathodesynth'
BIG = (config.LARGE / 'cathodesynth')
BINS = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 24), (25, 32), (33, 40)]
ABINS = [f'{lo}–{hi}' for lo, hi in BINS]
LBINS = [(0, 128, '≤128'), (129, 256, '129–256'), (257, 512, '257–512'), (513, 10 ** 9, '>512')]


def lbin(n):
    return next(lab for lo, hi, lab in LBINS if lo <= n <= hi)


def abin(n):
    return next((f'{lo}–{hi}' for lo, hi in BINS if lo <= n <= hi), 'other')


def mean(x):
    return float(np.mean(x)) if len(x) else float('nan')


def median(x):
    return float(np.median(x)) if len(x) else float('nan')


def auc(y, p):
    """AUC, or NaN when only one class is present."""
    return float(roc_auc_score(y, p)) if len(set(np.asarray(y).tolist())) == 2 else float('nan')


def fmt(x):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '—'
    return f'{x:.3f}' if isinstance(x, float) else str(x)


def round_coords(ms, nd):
    """Round the fractional coordinates of every site to nd decimals (trailing zeros dropped); lattice unchanged.
    Experimental and DFT structures use different numbers of decimals, which would otherwise reveal the source."""
    def fix(m):
        vals = [round(float(v), nd) + 0.0 for v in m.group(1).split()]
        return '[' + ' '.join(f'{v:.{nd}f}'.rstrip('0').rstrip('.') or '0' for v in vals) + ']'
    head, lat, body = ms.split('|', 2)
    return head + '|' + lat + '|' + re.sub(r'\[([^\]]*)\]', fix, body)


def write_md(path, res, limit):
    """Write the main numbers as a one-page Markdown summary."""
    o, e = res['own_test'], res['external']
    L = [f'# CathodeSynth results (positives: {res["positives"]}, model: {res["model"]}' +
         (f', coordinates rounded to {res["round_coords"]} decimals' if res.get('round_coords') else '') + ')', '']
    if limit:
        L += [f'> Test run with --limit {limit}: very little data, so the numbers are not meaningful.', '']
    L += [f'- Data: `data/cathodesynth/{res["data"]}`; positives = {res["positives"]}, negatives = theoretical structures that CSLLM published as highly unlikely to be synthesizable; '
          'battery formulas are excluded from training.',
          f'- Balanced by atom-count bin: {res["balanced_per_side"]} per side; train / validation / test = {res["n"]["train"]} / {res["n"]["val"]} / {res["n"]["test"]}'
          ' (split grouped by reduced formula).',
          f'- Device {res["device"]}, at most {res["epochs_max"]} epochs, early stopping on validation loss; training time {res["train_sec"]} s.', '',
          '## Training', '', '| Epoch | Validation loss | Validation AUC | Cumulative seconds |', '|---|---|---|---|']
    L += [f'| {h["epoch"]} | {fmt(h["val_loss"])} | {fmt(h["val_auc"])} | {h["sec"]} |' for h in res['history']]
    L += ['', '## (1) Own test set', '', f'Total {o["n"]} samples, AUC {fmt(o["auc"])}, accuracy {fmt(o["accuracy"])}.', '',
          '| Atom-count bin | Positives | Negatives | Positive recall | Negative recall | AUC |', '|---|---|---|---|---|---|']
    L += [f'| {b} | {v["n_pos"]} | {v["n_neg"]} | {fmt(v["recall_synth"])} | {fmt(v["recall_unsynth"])} | {fmt(v["auc"])} |'
          for b, v in o['by_atoms'].items()]
    L += ['', '| Text length (tokens) | Count | Positive recall | Negative recall |', '|---|---|---|---|']
    L += [f'| {b} | {v["n"]} | {fmt(v["recall_synth"])} | {fmt(v["recall_unsynth"])} |' for b, v in o['by_length'].items()]
    L += ['', f'## (5) External check (scoring positives from {e["source"]})', '', e['rule'], '',
          f'Total {e["n"]} samples: share predicted synthesizable {fmt(e["frac_synth"])}, median score {fmt(e["median"])}; '
          f'together with the {e["n_own_test_neg"]} negatives of the own test set, AUC {fmt(e["auc_with_own_test_negatives"])}.', '',
          '| Atom-count bin | External positives | Predicted synthesizable | Median | Test-set negatives | AUC |', '|---|---|---|---|---|---|']
    L += [f'| {b} | {v["n"]} | {fmt(v["frac_synth"])} | {fmt(v["median"])} | {v["n_own_test_neg"]} | {fmt(v["auc"])} |'
          for b, v in e['by_atoms'].items()]
    L += ['', '## (2) Stratified sample of the CSLLM test set (same samples as CSLLM)', '',
          '| Length bin | Count | CathodeSynth positive recall | CathodeSynth negative recall | CSLLM positive recall | CSLLM negative recall |', '|---|---|---|---|---|---|']
    L += [f'| {b} | {v["n"]} | {fmt(v["cathodesynth_recall_synth"])} | {fmt(v["cathodesynth_recall_unsynth"])} | '
          f'{fmt(v["csllm_recall_synth"])} | {fmt(v["csllm_recall_unsynth"])} |'
          for b, v in sorted(res['csllm_test'].items(), key=lambda kv: ['<=128', '129-256', '257-512', '>512', kv[0]].index(kv[0]))]
    L += ['', '## (3) Known battery materials', '', '| Group | Count | Median | Predicted synthesizable |', '|---|---|---|---|']
    L += [f'| {g} | {v["n"]} | {fmt(v["median"])} | {fmt(v["frac_synth"])} |' for g, v in sorted(res['known_materials'].items())]
    c = res['candidates']
    L += ['', '## (4) Candidates', '', f'Total {c["n"]} candidates: share predicted synthesizable {fmt(c["frac_synth"])}, median {fmt(c["median"])}, '
          f'Spearman correlation with CSLLM scores {fmt(c["spearman_vs_csllm"])}.', '',
          '| Ion | Predicted synthesizable |', '|---|---|']
    L += [f'| {ion} | {fmt(v)} |' for ion, v in c['by_ion_frac_synth'].items()]
    open(path, 'w', encoding='utf-8').write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--positives', choices=['mp_exp', 'cod'], default='mp_exp')
    ap.add_argument('--data', default='structures_v2.jsonl', help='file name under data/cathodesynth/, or a full path')
    ap.add_argument('--model', default='matscibert')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--patience', type=int, default=2)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--limit', type=int, default=0, help='test run: use only this many samples per set; no final output')
    ap.add_argument('--round-coords', type=int, default=0, help='round coordinates to this many decimals (0 = unchanged); adds _r{N} to output names')
    ap.add_argument('--seed', type=int, default=42, help='random seed for sampling, split and training; adds _s{seed} to output names if not 42')
    ap.add_argument('--compare-out', default='', help='base-model comparison: write outputs to this folder (relative to the project), file names include the model; '
                                                      'no weights or candidate details saved')
    ap.add_argument('--gpu-mem-gb', type=float, default=0, help='GPU memory limit for this process in GB; 0 = no limit')
    args = ap.parse_args()
    dev, tag = args.device, args.positives
    name = tag + (f'_r{args.round_coords}' if args.round_coords else '') + (f'_s{args.seed}' if args.seed != 42 else '')  # for output names; tag stays the positive source
    S = (lambda s: round_coords(s, args.round_coords)) if args.round_coords else (lambda s: s)  # same rounding for training and all evaluation sets
    if dev == 'cpu':
        torch.set_num_threads(min(8, os.cpu_count() or 8))  # do not use all CPU cores
    amp = dev.startswith('cuda')
    if amp and args.gpu_mem_gb > 0:  # fail fast instead of silently spilling into system memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_mem_gb * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    cmp_out = None
    if args.compare_out:
        cmp_out = Path(args.compare_out)
        if not cmp_out.is_absolute():
            cmp_out = NEW / cmp_out
    out = Path(tempfile.mkdtemp(prefix='cathodesynth_limit_')) if args.limit else (cmp_out or OUT)  # test runs write to a temporary folder
    out.mkdir(parents=True, exist_ok=True)
    stem = f'{args.model}_{name}' if cmp_out else name  # one file set per model when comparing
    cap = (lambda lst: lst[::max(1, len(lst) // args.limit)][:args.limit]) if args.limit else (lambda lst: lst)  # test run: take an even subsample
    data_path = Path(args.data)
    if not data_path.is_absolute() and not data_path.exists():
        data_path = NEW / 'data/cathodesynth' / data_path
    allrows = [json.loads(l) for l in open(data_path, encoding='utf-8')]
    key = lambda r: (r['formula'], r['spg'])
    rows = [r for r in allrows if not r['battery_formula'] and (r['label'] == 0 or r['source'] == args.positives)]
    if not any(r['label'] == 1 for r in rows):
        sys.exit(f'{data_path.name}: no positives from source {args.positives} found')
    rng = random.Random(args.seed)
    data, per_bin = [], {}
    for (lo, hi), b in zip(BINS, ABINS):  # balance positives and negatives per atom-count bin
        p = [r for r in rows if r['label'] == 1 and lo <= r['n_prim'] <= hi]
        n = [r for r in rows if r['label'] == 0 and lo <= r['n_prim'] <= hi]
        k = per_bin[b] = min(len(p), len(n))
        data += rng.sample(p, k) + rng.sample(n, k)
    data = cap(data)
    groups = [r['formula'] for r in data]
    idx = np.arange(len(data))
    tr, rest = next(GroupShuffleSplit(1, test_size=0.2, random_state=args.seed).split(idx, groups=groups))
    va_i, te_i = next(GroupShuffleSplit(1, test_size=0.5, random_state=args.seed).split(rest, groups=[groups[i] for i in rest]))
    va, te = rest[va_i], rest[te_i]
    print('positive source', tag, 'per side', sum(per_bin.values()), 'samples', len(data), 'train', len(tr), 'validation', len(va), 'test', len(te), flush=True)

    tok, net, prep, arch = F.build_model(args.model, 1, dev)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    enc = lambda texts: F.encode(tok, prep, texts, args.max_len)
    ids_all = enc([S(r['material_string']) for r in data])
    y = torch.tensor([float(r['label']) for r in data])
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(tr) + args.batch - 1) // args.batch)
    warm = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    lossf = torch.nn.BCEWithLogitsLoss()

    def probs(indices, ids):
        o = F.predict(net, indices, ids, args.batch, pad, dev)
        return np.array([1 / (1 + np.exp(-o[j][0])) for j in indices])

    best, state, bad, hist, t0, best_ep = 1e9, None, 0, [], time.time(), 0
    for ep in range(args.epochs):
        net.train()
        for b, x, m in F.batches(tr, ids_all, args.batch, pad, dev, shuffle_seed=ep + (0 if args.seed == 42 else 1000 * args.seed)):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=amp):
                o = net(x, m)
            loss = lossf(o.float().squeeze(-1), y[b].to(dev))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
        pv = probs(list(va), ids_all)
        yv = y[va].numpy()
        vl = float(np.mean(-(yv * np.log(pv + 1e-7) + (1 - yv) * np.log(1 - pv + 1e-7))))
        hist.append({'epoch': ep + 1, 'val_loss': round(vl, 4), 'val_auc': round(auc(yv, pv), 4), 'sec': round(time.time() - t0)})
        print(hist[-1], flush=True)
        if vl < best - 1e-4 or state is None:
            best, bad, best_ep = vl, 0, ep + 1
            state = {k: v.detach().to('cpu', copy=True) for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    net.load_state_dict(state)
    if not args.limit and not cmp_out:
        BIG.mkdir(parents=True, exist_ok=True)
        torch.save(state, BIG / f'{args.model}_{name}.pt')

    res = {'model': args.model, 'positives': tag, 'round_coords': args.round_coords, 'seed': args.seed, 'data': data_path.name, 'device': dev, 'limit': args.limit,
           'batch': args.batch, 'epochs_max': args.epochs, 'lr': args.lr, 'max_len': args.max_len, 'patience': args.patience,
           'best_val_loss': round(best, 4), 'best_epoch': best_ep,
           'balanced_per_side': sum(per_bin.values()), 'balanced_by_atoms': per_bin,
           'n': {'train': int(len(tr)), 'val': int(len(va)), 'test': int(len(te))}, 'history': hist, 'train_sec': round(time.time() - t0)}
    # (1) own test set
    pt = probs(list(te), ids_all)
    yt = y[te].numpy()
    ntok = [len(ids_all[j]) for j in te]
    nat = [abin(data[j]['n_prim']) for j in te]
    res['own_test'] = {'n': int(len(te)), 'auc': auc(yt, pt), 'accuracy': float(accuracy_score(yt, pt > 0.5)) if len(te) else float('nan'),
                       'by_length': {lab: {'n': int(sum(lbin(n) == lab for n in ntok)),
                                           'recall_synth': mean([p > 0.5 for p, yy, n in zip(pt, yt, ntok) if yy == 1 and lbin(n) == lab]),
                                           'recall_unsynth': mean([p <= 0.5 for p, yy, n in zip(pt, yt, ntok) if yy == 0 and lbin(n) == lab])}
                                     for _, _, lab in LBINS},
                       'by_atoms': {b: {'n_pos': int(sum(yy == 1 and a == b for yy, a in zip(yt, nat))),
                                        'n_neg': int(sum(yy == 0 and a == b for yy, a in zip(yt, nat))),
                                        'recall_synth': mean([p > 0.5 for p, yy, a in zip(pt, yt, nat) if yy == 1 and a == b]),
                                        'recall_unsynth': mean([p <= 0.5 for p, yy, a in zip(pt, yt, nat) if yy == 0 and a == b]),
                                        'auc': auc([yy for yy, a in zip(yt, nat) if a == b], [p for p, a in zip(pt, nat) if a == b])}
                                    for b in ABINS}}
    # (5) external check: positives from the other source + own test negatives
    other = 'cod' if tag == 'mp_exp' else 'mp_exp'
    own_keys = {key(r) for r in allrows if r['source'] == tag}
    ext = cap([r for r in allrows if r['source'] == other and not r['battery_formula'] and key(r) not in own_keys])
    pe = probs(list(range(len(ext))), enc([S(r['material_string']) for r in ext])) if ext else np.array([])
    neg = [(p, a) for p, yy, a in zip(pt, yt, nat) if yy == 0]
    eat = [abin(r['n_prim']) for r in ext]
    res['external'] = {'source': other, 'n': len(ext), 'n_own_test_neg': len(neg),
                       'rule': f'{other} positives whose (formula, space group number) is not in any {tag} entry and that are not battery formulas; AUC negatives are taken from the own test set.',
                       'frac_synth': mean(pe > 0.5), 'median': median(pe),
                       'auc_with_own_test_negatives': auc([1] * len(pe) + [0] * len(neg), list(pe) + [p for p, _ in neg]),
                       'by_atoms': {}}
    for b in ABINS:
        pb = [p for p, a in zip(pe, eat) if a == b]
        nb = [p for p, a in neg if a == b]
        res['external']['by_atoms'][b] = {'n': len(pb), 'frac_synth': mean([p > 0.5 for p in pb]), 'median': median(pb), 'n_own_test_neg': len(nb),
                                          'auc': auc([1] * len(pb) + [0] * len(nb), pb + nb)}
    with open(out / f'external_{stem}.csv', 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.writer(fo); w.writerow(['id', 'source', 'formula', 'spg', 'n_prim', 'cathodesynth'])
        w.writerows([r['id'], r['source'], r['formula'], r['spg'], r['n_prim'], round(float(p), 4)] for r, p in zip(ext, pe))
    # (2) stratified sample of the CSLLM test set; skipped when the comparison files are not present.
    res['csllm_test'], res['known_materials'] = {}, {}
    f_cs, f_csl = NEW / 'data/csllm_checks/csllm_test_sample.csv', NEW / 'data/csllm_scores/csllm_test_sample.csv'
    cs = cap(list(csv.DictReader(open(f_cs, encoding='utf-8-sig')))) if f_cs.exists() else []
    csl = {r['id']: float(r['p_synth']) for r in csv.DictReader(open(f_csl, encoding='utf-8-sig'))} if f_csl.exists() else {}
    ids_cs = enc([S(r['material_string']) for r in cs]) if cs else []
    pc = probs(list(range(len(cs))), ids_cs) if cs else []
    comp = defaultdict(lambda: {'n': 0, 'cs_T': [], 'cs_F': [], 'csllm_T': [], 'csllm_F': []})
    rows_out = []
    for r, p in zip(cs, pc):
        b = r['length_bin']
        lab = 'T' if r['label'] == 'True' else 'F'
        comp[b]['n'] += 1
        comp[b]['cs_' + lab].append((p > 0.5) if lab == 'T' else (p <= 0.5))
        q = csl.get(r['id'])
        if q is not None:
            comp[b]['csllm_' + lab].append((q > 0.5) if lab == 'T' else (q <= 0.5))
        rows_out.append({'id': r['id'], 'label': r['label'], 'length_bin': b, 'cathodesynth': round(float(p), 4), 'csllm': q})
    if cs:
        res['csllm_test'] = {b: {'n': v['n'], 'cathodesynth_recall_synth': mean(v['cs_T']), 'cathodesynth_recall_unsynth': mean(v['cs_F']),
                                 'csllm_recall_synth': mean(v['csllm_T']), 'csllm_recall_unsynth': mean(v['csllm_F'])} for b, v in comp.items()}
        with open(out / f'csllm_test_compare_{stem}.csv', 'w', encoding='utf-8-sig', newline='') as fo:
            w = csv.DictWriter(fo, fieldnames=['id', 'label', 'length_bin', 'cathodesynth', 'csllm']); w.writeheader(); w.writerows(rows_out)
    # (3) known battery materials; skipped when data/csllm_checks/known_materials.csv is not present.
    f_km = NEW / 'data/csllm_checks/known_materials.csv'
    km = {r['text_id']: r for r in csv.DictReader(open(f_km, encoding='utf-8-sig'))} if f_km.exists() else {}
    pos_t = {json.loads(l)['id']: json.loads(l) for l in open(NEW / 'data/texts/positives.jsonl', encoding='utf-8')}
    kid = cap([k for k in km if k in pos_t and pos_t[k].get('material_string')])
    ids_k = enc([S(pos_t[k]['material_string']) for k in kid]) if kid else []
    pk = probs(list(range(len(kid))), ids_k) if kid else []
    known = defaultdict(list)
    with open(out / f'known_materials_{stem}.csv', 'w', encoding='utf-8-sig', newline='') if kid else open(os.devnull, 'w') as fo:
        w = csv.writer(fo); w.writerow(['id', 'theoretical', 'over_40_atoms', 'cathodesynth'])
        for k, p in zip(kid, pk):
            th = km[k]['theoretical']; o40 = km[k]['over_40_atoms']
            w.writerow([k, th, o40, round(float(p), 4)])
            known[(th, o40)].append(p)
    res['known_materials'] = {f'theoretical={a},over40={b}': {'n': len(v), 'median': median(v), 'frac_synth': mean([x > 0.5 for x in v])}
                              for (a, b), v in known.items()}
    # (4) candidates
    cand = [json.loads(l) for l in open(NEW / 'data/texts/candidates.jsonl', encoding='utf-8')]
    cand = cap([c for c in cand if c.get('material_string')])
    ids_c = enc([S(c['material_string']) for c in cand])
    pcand = probs(list(range(len(cand))), ids_c)
    f_csl_c = NEW / 'data/csllm_scores/candidates.csv'   # optional: CSLLM scores, only used for comparison columns
    csl_c = {r['id']: float(r['p_synth']) for r in csv.DictReader(open(f_csl_c, encoding='utf-8-sig'))} if f_csl_c.exists() else {}
    if not cmp_out:  # no candidate details when comparing
        with open(out / f'candidates_{name}.csv', 'w', encoding='utf-8', newline='') as fo:
            w = csv.writer(fo); w.writerow(['id', 'ion', 'n_sites_primitive', 'p_synth_cathodesynth', 'p_synth_csllm'])
            for c, p in zip(cand, pcand):
                w.writerow([c['id'], c['ion'], c.get('n_sites_primitive'), round(float(p), 4), csl_c.get(c['id'])])
    from scipy.stats import spearmanr
    both = [(p, csl_c[c['id']]) for c, p in zip(cand, pcand) if c['id'] in csl_c]
    res['candidates'] = {'n': len(cand), 'frac_synth': mean(pcand > 0.5), 'median': median(pcand),
                         'spearman_vs_csllm': float(spearmanr([a for a, _ in both], [b for _, b in both]).correlation) if len(both) > 2 else float('nan'),
                         'by_ion_frac_synth': {ion: mean([p > 0.5 for c, p in zip(cand, pcand) if c['ion'] == ion]) for ion in ['Na', 'K', 'Mg', 'Ca', 'Al']}}
    json.dump(res, open(out / f'metrics_{args.model}_{name}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1, default=float)
    write_md(out / f'CathodeSynth_results_{stem}.md', res, args.limit)
    print(json.dumps({k: res[k] for k in ('n', 'own_test', 'external', 'csllm_test', 'known_materials', 'candidates')}, ensure_ascii=False, indent=1, default=float))
    print('output folder', out, '(--limit test run, not final results)' if args.limit else '', flush=True)


if __name__ == '__main__':
    main()
