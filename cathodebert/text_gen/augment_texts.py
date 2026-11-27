"""Text augmentation: write each positive and negative in a few equivalent forms for training.

Variants are used for the training set only; validation, test and candidates always use the original text.
  card           - structure description card: shuffle the sites; shuffle the fields except ion and formula; write
                   lattice parameters, volume per atom, density and bond lengths with one decimal more or less,
                   rounded from the unrounded values recomputed from the structure.
  robocrys_short - English description without bond lengths and symmetry labels: the overview sentences stay first;
                   components, element groups and sites are shuffled, sentences of one site stay together and
                   "In the first/second ... site" is renumbered.
Texts longer than --max-len tokens (BatteryBERT or MatSciBERT): only the part the model reads is shuffled, the rest is
left as is, and card decimals are not changed, so the model sees the same content. Every variant is checked
(same information, numbers within rounding, same visible part, length); failing variants are dropped.

Usage:  python -I -X utf8 cathodebert/text_gen/augment_texts.py [--n 4] [--seed 42] [--max-len 512]
Output: data/texts/aug/{card,robocrys_short}_aug.jsonl (one {"id", "variants"} per line, original not included),
        data/texts/aug/README.md
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import argparse, collections, json, os, random, re, statistics, sys, time
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''  # CPU only
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
NEW = config.ROOT
config.setup_path()
import make_texts as mt  # noqa: E402

TEXTS = NEW / 'data/texts'
MODELS = config.MODELS
# truncation is checked with both tokenizers (MatSciBERT reads cards, BatteryBERT reads descriptions); lengths use BatteryBERT
TOKENIZERS = {'BatteryBERT': 'batterybert-cased', 'MatSciBERT': 'matscibert'}
GROUPS = ['positives', 'negatives']
KINDS = ['card', 'robocrys_short']
KIND_CN = {'card': 'Structure description card', 'robocrys_short': 'English description (without bond lengths and symmetry labels)'}
INF = float('inf')
P_USE = 0.5  # chance of each card change (sites, fields, decimals) per variant; at least one is used
TRIES = 30   # attempts per requested variant

# ---------- structure description card ----------
CARD_FIELDS = ['ion', 'formula', 'number of elements', 'ion fraction', 'space group', 'crystal system', 'lattice', 'volume per atom', 'density',
               'anions', 'polyanion centers', 'dimensionality', 'prototype', 'sites', 'charge compensation x_max']
NUM = r'(\d+(?:\.\d+)?)'
LAT_RE = re.compile(rf'^a {NUM} b {NUM} c {NUM} alpha {NUM} beta {NUM} gamma {NUM}$')
CSITE_RE = re.compile(r'^([A-Z][a-z]?\([^()]*\) CN\d+)(?: (.*) (\d+\.\d+))?$')  # element(oxidation state) CN<n> geometry mean bond length
NUM_GROUPS = ['lat_len', 'lat_ang', 'vpa', 'density', 'bonds']  # numbers whose decimals may change
NUM_CN = {'lat_len': 'lattice lengths a b c', 'lat_ang': 'lattice angles', 'vpa': 'volume per atom', 'density': 'density', 'bonds': 'bond lengths'}

# ---------- sentence structure of the English description (see robocrys/describe/describer.py) ----------
SENT_RE = re.compile(r'(?<=\.) (?=[A-Z])')  # split at period + space + capital letter
MAKEUP_RE = re.compile(r'^The structure (?:is [a-z-]+-dimensional and )?consists of .+\.$')  # second overview sentence
COMP_RE = re.compile(r'^(In (?:the|each|[a-z]+(?:[ -][a-z]+)* of the) \S+ (?:framework|sheet|ribbon|cluster)s?), (.+)$')  # start of a component
HEAD_RE = re.compile(r'^([Tt])here are ([a-z]+(?:[ -][a-z]+)*) inequivalent ([A-Z][a-z]?) sites\.$')  # start of an element group
ORD_RE = re.compile(r'^In the ([a-z]+(?:[ -][a-z]+)*) ([A-Z][a-z]?) site, (.+)$')  # numbered site within a group
SITE_RE = re.compile(r'^([A-Z][a-z]?) is bonded .*\.$')  # main sentence of a site
TILT_RE = re.compile(r'^The corner-sharing octahedra(?:l tilt angles (?:are|range from) .+| are not tilted)\.$')  # octahedral tilt sentence after a site
INT2WORD, WORD2INT, ORDINALS = {}, {}, []


def init_words():
    """Number words as in Robocrystallographer (inflect): two, twenty-one; first, one hundred and first."""
    import inflect
    en = inflect.engine()
    INT2WORD.update({k: en.number_to_words(k) for k in range(1, 2001)})
    WORD2INT.update({v: k for k, v in INT2WORD.items()})
    ORDINALS.extend(en.number_to_words(en.ordinal(k)) for k in range(1, 2001))


def model_text(kind, ion, text):
    """Text the model reads, as in finetune.py: descriptions get the prefix "ion: ... | "."""
    return text if kind == 'card' else f'ion: {ion} | ' + text


class Reader:
    """Token lengths and truncation points for BatteryBERT and MatSciBERT."""

    def __init__(self, max_len):
        from transformers import AutoTokenizer, logging
        logging.set_verbosity_error()
        self.toks = {k: AutoTokenizer.from_pretrained(str(MODELS / d)) for k, d in TOKENIZERS.items()}
        self.max_len = max_len

    def read(self, s):
        """Return ({tokenizer: tokens including special tokens}, {tokenizer: end of the visible part in s, INF if not truncated})."""
        lens, cuts = {}, {}
        for k, tok in self.toks.items():
            enc = tok(s, add_special_tokens=True, return_offsets_mapping=True)
            lens[k] = len(enc['input_ids'])
            cuts[k] = INF if lens[k] <= self.max_len else enc['offset_mapping'][self.max_len - 2][1]
        return lens, cuts


def n_whole(spans, cut):
    """Number of leading spans that end before cut."""
    return next((i for i, (_, e) in enumerate(spans) if e > cut), len(spans))


def bounded_order(spans, cut, rng):
    """Shuffle the spans that end before cut; the rest keep their place. Return (new order, index of the first fixed span)."""
    k = n_whole(spans, cut)
    head = list(range(k))
    rng.shuffle(head)
    return head + list(range(k, len(spans))), k


def same_view(units, orig, var, cuts0, cuts, pre=0):
    """For both tokenizers: original and variant are both untruncated, or both truncated with the same visible units.
    cuts are positions in the model text; pre is the length of the "ion: ... | " prefix. Return the reason on failure."""
    for k in cuts0:
        if (cuts0[k] == INF) != (cuts[k] == INF):
            return 'too_long'
        if cuts0[k] < INF and units(var[:cuts[k] - pre]) != units(orig[:cuts0[k] - pre]):
            return 'visible'
    return None


def half_up(v, d):
    """Round the exact value of v half up to d decimals."""
    return str(Decimal(v).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def n_dec(s):
    return len(s.split('.')[1]) if '.' in s else 0


# ---------- structure description card ----------
def true_numbers():
    """Recompute the unrounded card numbers from the structures, in the same way as the card builder.
    Return {id: {'lat': [a, b, c, alpha, beta, gamma], 'vpa': volume per atom, 'density': density,
    'bonds': [mean bond length per card site, or None]}}."""
    from pymatgen.core import Structure
    tasks = mt.tasks()
    out = {}
    for g in GROUPS:
        for gid, _, src in tasks[g]:
            s = Structure.from_dict(src)
            lat = s.lattice
            out[gid] = {'lat': [lat.a, lat.b, lat.c, lat.alpha, lat.beta, lat.gamma], 'vpa': lat.volume / len(s), 'density': s.density, 'bonds': []}
        for line in open(mt.COND / f'{g}.jsonl', encoding='utf-8'):
            d = json.loads(line)
            c = d['condensed']
            if d['id'] in out and c:
                for idx in c['sites']:
                    dd = c.get('distances', {}).get(idx) or {}
                    dl = [x for v in dd.values() for x in v]
                    out[d['id']]['bonds'].append(sum(dl) / len(dl) if dl else None)
    return out


def parse_card(card):
    """Split into [[field, value], ...] with sites as a list; None if the format is not recognised."""
    fields = []
    for p in card.split(' | '):
        name, sep, val = p.partition(': ')
        if not sep or name not in CARD_FIELDS:
            return None
        if name == 'sites':
            val = val.split('; ')
            if not all(CSITE_RE.match(x) for x in val):
                return None
        fields.append([name, val])
    names = [f[0] for f in fields]
    if names[:2] != ['ion', 'formula'] or len(set(names)) != len(names) or ('lattice' in names and not LAT_RE.match(dict(fields)['lattice'])):
        return None
    return fields


def field_text(name, val):
    return f'{name}: ' + ('; '.join(val) if name == 'sites' else val)


def card_numbers(fields):
    """Card numbers by group: {group: [text or None]} (bond lengths in site order, None for CN0 sites)."""
    f = dict((n, v) for n, v in fields)
    out = {}
    if 'lattice' in f:
        m = LAT_RE.match(f['lattice']).groups()
        out['lat_len'], out['lat_ang'] = list(m[:3]), list(m[3:])
    for g, name in (('vpa', 'volume per atom'), ('density', 'density')):
        if name in f and re.fullmatch(NUM, f[name]):
            out[g] = [f[name]]
    if 'sites' in f:
        out['bonds'] = [CSITE_RE.match(x).group(3) for x in f['sites']]
    return out


def card_info(card, tv):
    """Parse a card and pair its numbers with the recomputed values; groups that do not reproduce the card go to mismatch."""
    fields = parse_card(card)
    if fields is None or ' | '.join(field_text(n, v) for n, v in fields) != card:
        return None
    nums = card_numbers(fields)
    true = {'lat_len': tv['lat'][:3], 'lat_ang': tv['lat'][3:], 'vpa': [tv['vpa']], 'density': [tv['density']], 'bonds': tv['bonds']}
    ok, mismatch = {}, []
    for g, txts in nums.items():
        tr = true[g]
        good = len(tr) == len(txts) and all((t is None) == (v is None) and (t is None or f'{v:.{n_dec(t)}f}' == t) for t, v in zip(txts, tr))
        if good and any(t is not None for t in txts):
            ok[g] = list(zip(txts, tr))
        elif not good:
            mismatch.append(g)
    pos, fsp, ssp = 0, [], []  # (start, end) of each field and site
    for name, val in fields:
        t = field_text(name, val)
        fsp.append((pos, pos + len(t)))
        if name == 'sites':
            p = pos + len('sites: ')
            for x in val:
                ssp.append((p, p + len(x)))
                p += len(x) + 2
        pos += len(t) + 3
    return {'fields': fields, 'num': ok, 'mismatch': mismatch, 'fsp': fsp, 'ssp': ssp}


def render_card(ci, forder, sorder, deltas):
    """Write a card with field order forder, site order sorder and decimal changes deltas per group."""
    new = {g: [t if t is None or deltas.get(g, 0) == 0 else half_up(v, n_dec(t) + deltas[g]) for t, v in pairs] for g, pairs in ci['num'].items()}
    out = []
    for i in forder:
        name, val = ci['fields'][i]
        if name == 'lattice' and 'lat_len' in new:
            a = new['lat_len'] + new['lat_ang']
            val = f'a {a[0]} b {a[1]} c {a[2]} alpha {a[3]} beta {a[4]} gamma {a[5]}'
        elif name == 'volume per atom' and 'vpa' in new:
            val = new['vpa'][0]
        elif name == 'density' and 'density' in new:
            val = new['density'][0]
        elif name == 'sites':
            if 'bonds' in new:
                val = [x if b is None else f'{x[:-len(old)]}{b}' for x, b, old in zip(val, new['bonds'], (t for t, _ in ci['num']['bonds']))]
            val = [val[j] for j in sorder]
        out.append(field_text(name, val))
    return ' | '.join(out)


def card_masked(fields):
    """Multiset of fields and sites with changeable numbers replaced by #."""
    out = collections.Counter()
    for name, val in fields:
        if name == 'sites':
            out.update('[site] ' + re.sub(r' \d+\.\d+$', ' #', x) if CSITE_RE.match(x).group(3) else '[site] ' + x for x in val)
        elif name == 'lattice':
            out[re.sub(r'\d+(\.\d+)?', '#', field_text(name, val))] += 1
        elif name in ('volume per atom', 'density'):
            out[f'{name}: #'] += 1
        else:
            out[field_text(name, val)] += 1
    return out


def card_units(text):
    """Card -> multiset of fields and sites, for comparing visible parts (trailing separators ignored)."""
    out = collections.Counter()
    for f in text.rstrip(' ;|').split(' | '):
        if f.startswith('sites: '):
            out.update('[site] ' + x for x in f[len('sites: '):].split('; '))
        else:
            out[f] += 1
    return out


def check_card(ci, text):
    """Check a card variant: ion and formula first; same fields and sites; each changed number differs from the
    original by at most half a unit of the coarser decimal and from the true value by half a unit of the new one.
    Return (passed, [difference / allowed difference], {group: 'more' (more decimals) / 'fewer' (fewer)})."""
    f2 = parse_card(text)
    if f2 is None or f2[:2] != ci['fields'][:2] or card_masked(f2) != card_masked(ci['fields']):
        return False, [], {}
    n2 = card_numbers(f2)
    ratios, how = [], {}
    for g, pairs in ci['num'].items():
        old = [(t, v) for t, v in pairs if t is not None]
        new = [t for t in n2.get(g, []) if t is not None]
        if len(new) != len(old):
            return False, [], {}
        if g == 'bonds':  # sites may be reordered: pair by size within the same site type (rounding keeps the order)
            key = lambda x: re.sub(r' \d+\.\d+$', '', x)
            o_by, n_by = collections.defaultdict(list), collections.defaultdict(list)
            for x, (t, v) in zip([x for x in dict(ci['fields'])['sites'] if CSITE_RE.match(x).group(3)], old):
                o_by[key(x)].append((v, t))
            for x in [x for x in dict(f2)['sites'] if CSITE_RE.match(x).group(3)]:
                n_by[key(x)].append(CSITE_RE.match(x).group(3))
            if set(o_by) != set(n_by):
                return False, [], {}
            pairs2 = [(t, nt, v) for k in o_by for (v, t), nt in zip(sorted(o_by[k]), sorted(n_by[k], key=float))]
        else:
            pairs2 = [(t, nt, v) for (t, v), nt in zip(old, new)]
        for t, nt, v in pairs2:
            if nt == t:
                continue
            dn, do = n_dec(nt), n_dec(t)
            if abs(dn - do) != 1:
                return False, [], {}
            lim = 0.5 * 10 ** -min(dn, do)
            if abs(float(nt) - float(t)) > lim + 1e-9 or abs(float(nt) - v) > 0.5 * 10 ** -dn + 1e-9:
                return False, [], {}
            ratios.append(abs(float(nt) - float(t)) / lim)
            how[g] = 'more' if dn > do else 'fewer'
    return True, ratios, how


def card_variants(ci, n, rng, reader, lens0, cuts0, st):
    """Up to n variants of a card (original excluded); cut is the earlier of the two tokenizers; st collects statistics."""
    cut = min(cuts0.values())
    can = {'sites': n_whole(ci['ssp'], cut) >= 2, 'fields': n_whole(ci['fsp'][2:], cut) >= 2, 'decimals': cut == INF and bool(ci['num'])}
    choices = [k for k, v in can.items() if v]
    original = render_card(ci, range(len(ci['fields'])), range(len(ci['ssp'])), {})
    out, seen = [], {original}
    for _ in range(TRIES * n):
        if len(out) >= n or not choices:
            break
        use = {k: rng.random() < P_USE for k in choices}
        if not any(use.values()):
            continue
        forder = [0, 1] + [2 + i for i in bounded_order(ci['fsp'][2:], cut, rng)[0]] if use.get('fields') else list(range(len(ci['fields'])))
        sorder = bounded_order(ci['ssp'], cut, rng)[0] if use.get('sites') else list(range(len(ci['ssp'])))
        deltas = {}
        while use.get('decimals') and not any(deltas.values()):
            deltas = {g: rng.choice((-1, 0, 1)) for g in ci['num']}
        text = render_card(ci, forder, sorder, deltas)
        if text in seen:
            continue
        seen.add(text)
        ok, ratios, how = check_card(ci, text)
        if not ok:
            st['rejected_info'] += 1
            continue
        lens, cuts = reader.read(text)
        bad = same_view(card_units, original, text, cuts0, cuts)  # an untruncated card must stay untruncated
        if bad:
            st[f'rejected_{bad}'] += 1
            continue
        out.append(text)
        st['len_var'].append(lens['BatteryBERT'])
        st['len_var_msb'].append(lens['MatSciBERT'])
        st['len_diff'].append(lens['BatteryBERT'] - lens0['BatteryBERT'])
        st['ratios'] += ratios
        st['use_fields'] += forder != sorted(forder)
        st['use_sites'] += sorder != sorted(sorder)
        st['use_decimals'] += bool(how)
        for g, h in how.items():
            st[f'dec_{g}_{h}'] += 1
        if cut < INF:
            st['visible_checked'] += 1
    return out


# ---------- English description ----------
def parse_short(text):
    """Parse into overview + components -> element groups -> sites (lists of sentences).
    Return None unless it renders back to the exact text."""
    sents = SENT_RE.split(text)
    if 'crystallizes in the' not in sents[0]:
        return None
    ov, i = [sents[0]], 1
    if i < len(sents) and MAKEUP_RE.match(sents[i]):
        ov.append(sents[i])
        i += 1
    comps, comp, grp, site = [], None, None, None
    for s in sents[i:]:
        m = COMP_RE.match(s)
        if m:
            comp, grp, site = {'prefix': m.group(1), 'groups': []}, None, None
            comps.append(comp)
            s = m.group(2)
        elif comp is None:
            comp = {'prefix': None, 'groups': []}
            comps.append(comp)
        mh, mo, ms = HEAD_RE.match(s), ORD_RE.match(s), SITE_RE.match(s)
        if mh:  # "There are N inequivalent X sites." (lower case right after a component name)
            if (mh.group(1) == 't') != (comp['prefix'] is not None and not comp['groups']) or mh.group(2) not in WORD2INT:
                return None
            grp, site = {'el': mh.group(3), 'n': WORD2INT[mh.group(2)], 'sites': []}, None
            comp['groups'].append(grp)
        elif mo:  # "In the first X site, X is bonded ..." (ordinals must be consecutive)
            if grp is None or grp['n'] is None or mo.group(2) != grp['el'] or len(grp['sites']) >= len(ORDINALS) \
                    or mo.group(1) != ORDINALS[len(grp['sites'])] or not SITE_RE.match(mo.group(3)) or SITE_RE.match(mo.group(3)).group(1) != grp['el']:
                return None
            site = [mo.group(3)]
            grp['sites'].append(site)
        elif ms:  # element with a single site
            site = [s]
            grp = {'el': ms.group(1), 'n': None, 'sites': [site]}
            comp['groups'].append(grp)
        elif TILT_RE.match(s) and site is not None:
            site.append(s)
        else:
            return None
    for c in comps:
        if not c['groups'] or any(g['n'] is not None and (g['n'] < 2 or len(g['sites']) != g['n']) for g in c['groups']):
            return None
    tree = {'ov': ov, 'comps': comps}
    return tree if render_short(tree) == text else None


def short_leaves(tree):
    """List sentences with tags (component, group, site); None for overview sentences, site None for group heads."""
    out = [(s, None) for s in tree['ov']]
    for ci, c in enumerate(tree['comps']):
        for gi, g in enumerate(c['groups']):
            if g['n'] is None:
                lv = [(s, (ci, gi, 0)) for s in g['sites'][0]]
            else:
                lv = [(f"There are {INT2WORD[len(g['sites'])]} inequivalent {g['el']} sites.", (ci, gi, None))]
                for si, st in enumerate(g['sites']):
                    lv.append((f"In the {ORDINALS[si]} {g['el']} site, {st[0]}", (ci, gi, si)))
                    lv += [(s, (ci, gi, si)) for s in st[1:]]
            if gi == 0 and c['prefix']:  # component name precedes its first sentence
                s, tag = lv[0]
                lv[0] = (f"{c['prefix']}, " + ('t' + s[1:] if s.startswith('There are') else s), tag)
            out += lv
    return out


def render_short(tree):
    return ' '.join(s for s, _ in short_leaves(tree))


def short_spans(tree):
    """(start, end) of each component, group and site in the text."""
    sp, pos = {}, 0
    for s, tag in short_leaves(tree):
        if tag is not None:
            ci, gi, si = tag
            for key in (('c', ci), ('g', ci, gi)) + ((('s', ci, gi, si),) if si is not None else ()):
                sp[key] = (sp.get(key, (pos, 0))[0], pos + len(s))
        pos += len(s) + 1
    return sp


def vary_short(tree, sp, cut, rng, flags):
    """Shuffle components, groups within a component and sites within a group; text after cut is unchanged."""
    comps = tree['comps']
    corder, ck = bounded_order([sp[('c', ci)] for ci in range(len(comps))], cut, rng)
    flags['comp'] = corder[:ck] != list(range(ck))
    new = []
    for ci in corder:
        c = comps[ci]
        ccut = INF if ci < ck else (cut if ci == ck else -1)
        gorder, gk = bounded_order([sp[('g', ci, gi)] for gi in range(len(c['groups']))], ccut, rng)
        flags['group'] = flags.get('group', False) or gorder[:gk] != list(range(gk))
        groups = []
        for gi in gorder:
            g = c['groups'][gi]
            if g['n'] is None:
                groups.append(g)
                continue
            gcut = INF if gi < gk else (ccut if gi == gk else -1)
            sorder, sk = bounded_order([sp[('s', ci, gi, si)] for si in range(len(g['sites']))], gcut, rng)
            flags['site'] = flags.get('site', False) or sorder[:sk] != list(range(sk))
            groups.append({**g, 'sites': [g['sites'][si] for si in sorder]})
        new.append({'prefix': c['prefix'], 'groups': groups})
    return {'ov': tree['ov'], 'comps': new}


def short_canon(tree):
    """Order-independent form of the tree (overview + sorted components, groups and sites)."""
    return (tuple(tree['ov']), sorted((c['prefix'] or '', sorted((g['el'], g['n'] is None, sorted(tuple(s) for s in g['sites'])) for g in c['groups']))
                                      for c in tree['comps']))


def sentence_units(text):
    """Description -> multiset of sentences (component names separate, site ordinals removed, there/There equal)."""
    out = collections.Counter()
    for s in SENT_RE.split(text):
        m = COMP_RE.match(s)
        if m:
            out['[part] ' + m.group(1)] += 1
            s = m.group(2)
        m = ORD_RE.match(s)
        if m:
            s = f'[{m.group(2)} site] ' + m.group(3)
        out['T' + s[1:] if s.startswith('there are ') else s] += 1
    return out


def short_variants(tree, text, ion, n, rng, reader, lens0, cuts0, st):
    """Up to n variants of a description (original excluded); cut is the earlier of the two tokenizers."""
    sp = short_spans(tree)
    pre = len(model_text('robocrys_short', ion, ''))
    cut = min(cuts0.values())
    out, seen = [], {text}
    units0, canon0 = sentence_units(text), short_canon(tree)
    for _ in range(TRIES * n):
        if len(out) >= n:
            break
        flags = {}
        v = render_short(vary_short(tree, sp, cut - pre, rng, flags))
        if v in seen:
            continue
        seen.add(v)
        t2 = parse_short(v)
        if t2 is None or short_canon(t2) != canon0 or sentence_units(v) != units0 or SENT_RE.split(v)[:len(tree['ov'])] != tree['ov']:
            st['rejected_info'] += 1
            continue
        lens, cuts = reader.read(model_text('robocrys_short', ion, v))
        bad = same_view(sentence_units, text, v, cuts0, cuts, pre)
        if bad:
            st[f'rejected_{bad}'] += 1
            continue
        out.append(v)
        st['len_var'].append(lens['BatteryBERT'])
        st['len_var_msb'].append(lens['MatSciBERT'])
        st['len_diff'].append(lens['BatteryBERT'] - lens0['BatteryBERT'])
        for k in ('comp', 'group', 'site'):
            st[f'use_{k}'] += bool(flags.get(k))
        if cut < INF:
            st['visible_checked'] += 1
    return out


# ---------- statistics and README ----------
def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def len_row(name, lens, lim):
    o = sum(1 for x in lens if x > lim)
    return f'| {name} | {len(lens):,} | {statistics.median(lens):g} | {q(lens, 0.95):,} | {max(lens):,} | {o:,} ({o / len(lens):.1%}) |'


def md_cell(s):
    return s.replace('|', '\\|')


def sample_table(parts0, parts):
    rows = ['| Position | Original | ' + ' | '.join(f'Variant {i + 1}' for i in range(len(parts))) + ' |', '|---|---|' + '---|' * len(parts)]
    for i in range(len(parts0)):
        rows.append(f'| {i + 1} | {md_cell(parts0[i])} | ' + ' | '.join(md_cell(p[i]) if i < len(p) else '' for p in parts) + ' |')
    return rows


def write_readme(path, args, stats, samples, seconds):
    S, L = stats, args.max_len
    c, s = S['card'], S['robocrys_short']
    md = ['# Text augmentation: equivalent rewrites for training', '',
          f'> Generated by `cathodebert/text_gen/augment_texts.py` (up to {args.n} variants per material, random seed {args.seed}, truncation by the BatteryBERT and MatSciBERT tokenizers at {L} tokens; run time {seconds:.0f} s). '
          'Original texts are in `data/texts/positives.jsonl` and `negatives.jsonl`; this folder does not change them.', '',
          '## 1. Purpose', '',
          f'Only {c["n"]:,} materials are used for training (half positives, half negatives). Each material gets a few extra texts with exactly the same meaning but different wording, mixed with the originals during training, '
          'to enlarge the data and teach the model that field order, sentence order and one more or one fewer decimal do not change the result.',
          '', '**Training set only**: validation (including the 10% that finetune.py splits off the training set), test and candidates always use the original texts.', '',
          '## 2. File format', '',
          f'- `card_aug.jsonl` (structure description card) and `robocrys_short_aug.jsonl` (English description without bond lengths and symmetry labels): {c["n"]:,} lines each, positives first, then negatives, in the same order as the original files.',
          '- Each line: `{"id": "<same id as in positives.jsonl / negatives.jsonl>", "variants": ["variant 1", "variant 2", …]}`.',
          '- `variants` excludes the original text and the prefix `ion: Na | ` that finetune.py adds to English descriptions; the prefix is added on reading, as for the original.',
          f'- {args.n} variants per material by default (`--n`); materials with few possible rearrangements get fewer than {args.n}, a few get 0 (empty list); see Section 4.', '',
          '## 3. Changes', '',
          '### 3.1 Structure description card (card)', '',
          'A card is one line of "field: value" pairs separated by ` | `; the sites in `sites:` are separated by `; `. The card text is parsed directly and changed by:',
          '- (1) reordering the sites in `sites:`;',
          '- (2) reordering all fields except `ion` and `formula` (these two always stay first);',
          '- (3) writing one more or one fewer decimal for lattice lengths a b c (originally 2), lattice angles (1), volume per atom (2), density (2) and bond lengths (2). '
          'Each group independently picks "one more / unchanged / one fewer"; all numbers in a group change together.',
          '',
          'Each of (1), (2) and (3) is used with probability one half in each variant (at least one is used), so some variants only reorder, some only change decimals, and some do both.',
          '',
          '**Changing decimals**: the unrounded values are recomputed from the original structures (`data/dataset/*.jsonl.gz`) and the intermediate Robocrystallographer results, '
          'and each is first checked to reproduce the card text exactly at the original number of decimals ('
          + (f'all numbers on all {c["n"]:,} cards match' if not c['num_mismatch_groups'] else f'no match in {c["num_mismatch_groups"]} groups, which keep their decimals')
          + '); the values are then rounded to the new number of decimals. '
          'So "one fewer" is rounded from the true value, which avoids double rounding (example: lattice length b of pos:Na:mp-1101673 is 5.948…, written 5.95 on the card; '
          'one fewer should be 5.9, while rounding 5.95 again gives 6.0. Rounding the card text again would round up about 5% of the lengths, volumes and densities in this way); '
          '"one more" writes the true next digit, not a padded 0 (padding would write 6.79 as 6.790 and claim more precision than there is).',
          '',
          '**Numbers not changed**: ion fraction, oxidation states (such as +3.29), charge compensation ratio x_max and electrons needed / available, space group number, coordination numbers. '
          'These are ratios, valences or integers, not measured lengths, volumes or densities, so a different number of decimals is not an equivalent way to write them; x_max is also a key quantity and stays unchanged.', '',
          '### 3.2 English description (robocrys_short)', '',
          'Sentence structure, checked against the original texts and the Robocrystallographer source code (one paragraph, one space between sentences):',
          '- **Summary**: sentence 1 gives "formula + mineral prototype + crystal system + space group"; layered, chain or cluster structures add sentence 2 "The structure is two-dimensional and consists of …". **Not changed.**',
          '- **Element groups**: the rest is grouped by element, which Robocrystallographer orders by increasing electronegativity: first ions such as Na and K, then transition metals, then anions such as O and F. '
          'An element with a single inequivalent site has one sentence "Na is bonded to …"; with several sites, the sentence "There are three inequivalent O sites." comes first, '
          'followed by "In the first O site, O is bonded …", "In the second O site, …".',
          '- **Sites**: one sentence "X is bonded …" per site; a site that shares corners with octahedra is followed by "The corner-sharing octahedral tilt angles are 10°." (part of the same site).',
          f'- **Components**: a few structures ({s["multi_comp"]}) consist of several components (sheets, chains, clusters, frameworks); each starts with "In the NaVS2 sheet, …" followed by its element groups.', '',
          'Changes: reorder **components, element groups within a component, and sites within an element group**. The sentences of one site always stay together; "There are N inequivalent X sites." always leads its group; '
          '"In the first / second … site" is renumbered in the new order (the numbers only give order and are not referenced elsewhere); a component name always precedes the first sentence of its component. No words are changed.', '',
          '### 3.3 Truncated texts', '',
          f'finetune.py reads only the first {L} tokens and cuts the rest. With the BatteryBERT or MatSciBERT tokenizer (cards are read by MatSciBERT, English descriptions by BatteryBERT), '
          f'{c["truncated"]:,} cards ({c["truncated"] / c["n"]:.1%}) and {s["truncated"]:,} English descriptions ({s["truncated"] / s["n_text"]:.1%}) exceed {L} tokens. '
          'The original texts put ion and transition-metal sites first and the many O sites last; shuffling the whole text could cut off ion sites or card fields such as space group and lattice, '
          'so the model would read different content. For these texts:',
          '- reorder only within the part the model reads: units (fields, components, element groups, sites) that lie fully before the cut are swapped; the first incomplete unit and everything after it stay in place. '
          'Units only change position and the total length is unchanged, so the cut falls at the same place and the visible units are the same;',
          '- cards keep their decimals (one more decimal would move the cut earlier, one fewer later);',
          f'- cards that are not truncated must still fit in {L} tokens after changing decimals (variants that exceed it are dropped).', '',
          'The cut is the earlier one of BatteryBERT (same as general BERT) and MatSciBERT, and is checked with both tokenizers (Section 5). '
          'T5 tokenizes similarly to BatteryBERT; LLM-Prop and Qwen split text into more tokens (median card length about 14% longer with LLM-Prop), '
          f'so when read at {L} tokens they see less text, and "the visible content is unchanged" holds only approximately for them.', '',
          '## 4. Counts', '',
          '| Text | Materials | Materials with variants | Total variants | ' + ' | '.join(f'{k} variants' for k in range(args.n, -1, -1)) + ' | Truncated materials |',
          '|---|---|---|---|' + '---|' * (args.n + 1) + '---|']
    for k in KINDS:
        t = S[k]
        dist = collections.Counter(t['n_variants'])
        md.append(f'| {KIND_CN[k]} | {t["n"]:,} | {sum(1 for x in t["n_variants"] if x):,} | {sum(t["n_variants"]):,} | '
                  + ' | '.join(f'{dist.get(j, 0):,}' for j in range(args.n, -1, -1)) + f' | {t["truncated"]:,} |')
    md += ['', f'Reasons for fewer than {args.n} variants:']
    for k in KINDS:
        t = S[k]
        few = [tr for x, tr in zip(t['n_variants'], t['trunc_flags']) if x < args.n]
        if not few and not t['parse_fail'] and not t['empty']:
            md.append(f'- {KIND_CN[k]}: all have {args.n} variants.')
            continue
        why = ('only fields and sites in the visible part can be reordered, and decimals are not changed' if k == 'card' else
               'only the visible part is reordered; some visible parts contain only 1 complete unit, which gives 0 variants')
        line = f'- {KIND_CN[k]}: {len(few):,} have fewer than {args.n} variants, of which {sum(few):,} are truncated texts ({why})'
        if k == 'robocrys_short':
            line += '; the rest are structures with few units and few possible orders (example: two elements with one site each give only 1 new order)'
            line += f'; {t["empty"]} have an empty original text'
        line += f'; {t["parse_fail"]} could not be parsed into sentences or fields.'
        md.append(line)
    md += ['', 'Changes actually used (share of all variants):', '',
           f'- Cards: (1) site reordering {c["use_sites"] / max(1, len(c["len_var"])):.0%}, (2) field reordering {c["use_fields"] / max(1, len(c["len_var"])):.0%}, '
           f'(3) decimal changes {c["use_decimals"] / max(1, len(c["len_var"])):.0%}. Among variants with decimal changes, counts of "one more / one fewer" per group: '
           + '; '.join(f'{NUM_CN[g]} {c[f"dec_{g}_more"]} / {c[f"dec_{g}_fewer"]}' for g in NUM_GROUPS) + '.',
           f'- English descriptions: component reordering {s["use_comp"] / max(1, len(s["len_var"])):.0%} (only {s["multi_comp"]} structures have several components), '
           f'element groups {s["use_group"] / max(1, len(s["len_var"])):.0%}, sites within element groups {s["use_site"] / max(1, len(s["len_var"])):.0%}.', '',
           '## 5. Checks', '',
           'Each variant is checked right after it is generated; variants that fail any check are dropped (counted as "dropped" below).', '',
           '**(1) Information unchanged**', '',
           f'- Cards: fields and sites are sorted and compared with the original card (numbers whose decimals may change are replaced by # and compared separately); `ion` and `formula` are still first. '
           f'All {len(c["len_var"]):,} variants pass; {c["rejected_info"]} dropped.',
           f'- Numbers with changed decimals ({len(c["ratios"]):,} in total): each differs from the card value by at most half a unit of the coarser of the two last digits '
           f'(difference / allowed difference: maximum {max(c["ratios"], default=0):.3f}, mean {statistics.mean(c["ratios"]) if c["ratios"] else 0:.3f}); '
           'each differs from the recomputed true value by at most half a unit of its last digit; the number of decimals differs by exactly one.',
           f'- English descriptions: compared as multisets of sentences (numbering such as "In the first X site," removed, component names listed separately, leading there/There treated the same) and as the whole structure "component → element group → site → sentence"; '
           f'the summary stays first; each "There are N …" is followed by exactly N sites numbered consecutively from first. All {len(s["len_var"]):,} variants pass; {s["rejected_info"]} dropped.', '',
           '**(2) Visible part after truncation unchanged**', '',
           f'- For truncated texts, after cutting to {L} tokens with the BatteryBERT and with the MatSciBERT tokenizer, the visible part is compared (multisets of fields, sites or sentences, the last partial one included): '
           f'{c["visible_checked"]:,} card variants and {s["visible_checked"]:,} English description variants match the original; {c["rejected_visible"] + s["rejected_visible"]} dropped.',
           f'- Texts that are not truncated stay untruncated (both tokenizers): {c["rejected_too_long"]} card variants dropped for becoming too long after decimal changes; English descriptions are only reordered and keep their length ({s["rejected_too_long"]} dropped).', '',
           f'**(3) Similar length** (BatteryBERT tokenizer, special tokens included; English descriptions include the `ion: Na | ` prefix added by finetune.py, as read by the model)', '',
           '| Text | Count | Median | 95th percentile | Maximum | Over 512 |', '|---|---|---|---|---|---|']
    for k in KINDS:
        t = S[k]
        md.append(len_row(f'{KIND_CN[k]} · original', t['len_orig'], L))
        md.append(len_row(f'{KIND_CN[k]} · variants', t['len_var'], L))
    diff_s = ('all identical to the original (reordering only, length unchanged)' if set(s['len_diff']) <= {0} else
              f'{min(s["len_diff"])} to {max(s["len_diff"]):+d} (mean {statistics.mean(s["len_diff"]):+.2f})')
    md += ['', f'Token count difference between each variant and its original: cards {min(c["len_diff"], default=0)} to {max(c["len_diff"], default=0):+d}'
           f' (mean {statistics.mean(c["len_diff"]) if c["len_diff"] else 0:+.2f}, {sum(1 for x in c["len_diff"] if x == 0) / max(1, len(c["len_diff"])):.0%} identical; '
           'only decimal changes alter the length); English descriptions: ' + diff_s + '.']
    md.append('Over 512 tokens with the MatSciBERT tokenizer: ' + '; '.join(
        f'{KIND_CN[k]} original {sum(1 for x in S[k]["len_orig_msb"] if x > L):,} ({sum(1 for x in S[k]["len_orig_msb"] if x > L) / max(1, len(S[k]["len_orig_msb"])):.1%}), '
        f'variants {sum(1 for x in S[k]["len_var_msb"] if x > L):,} ({sum(1 for x in S[k]["len_var_msb"] if x > L) / max(1, len(S[k]["len_var_msb"])):.1%})' for k in KINDS) + '.')
    for k in KINDS:
        t = S[k]
        r0 = sum(1 for x in t['len_orig'] if x > L) / max(1, len(t['len_orig']))
        r1 = sum(1 for x in t['len_var'] if x > L) / max(1, len(t['len_var']))
        if r1 < r0 - 0.001:
            md.append(f'{KIND_CN[k]}: the share of variants over {L} tokens ({r1:.1%}) is slightly lower than for the originals ({r0:.1%}) because truncated materials get fewer variants, not because variants are shorter.')
    md += ['',
           '## 6. Changes not used and why', '',
           '- **Shuffling whole truncated texts**: would change what the model reads (see 3.3); only the visible part is reordered.',
           '- **Changing decimals on truncated cards**: would move the cut; not used.',
           '- **Padding with 0 for one more decimal**: claims more precision than there is; the recomputed true value is used instead.',
           '- **Changing decimals of ion fraction, oxidation states, x_max, electrons**: not measured lengths, volumes or densities; not changed (see 3.1).',
           '- **Splitting the sentences of one site in English descriptions** (such as moving the tilt-angle sentence): the tilt-angle sentence refers to the site right before it, so moving it would point to the wrong site.',
           '- **Moving sites of one element into another element group in English descriptions**: "There are N inequivalent X sites." would then lead the wrong sites.',
           '- **Changing words, using synonyms, changing the summary**: outside the scope of this augmentation, and the meaning is hard to keep exactly the same.', '',
           '## 7. Examples (random, limited to short texts that are not truncated, for side-by-side viewing)', '']
    for k in KINDS:
        for sid, orig, vs in samples[k]:
            md.append(f'**{KIND_CN[k]} · `{sid}`** ({len(vs)} variants, first 2 shown; one {"field" if k == "card" else "sentence"} per row)')
            md.append('')
            split = (lambda x: x.split(' | ')) if k == 'card' else (lambda x: SENT_RE.split(x))
            md += sample_table(split(orig), [split(v) for v in vs[:2]])
            md.append('')
    md += ['## 8. Usage', '', '```', f'python -I -X utf8 cathodebert/text_gen/augment_texts.py --n {args.n} --seed {args.seed} --max-len {L}', '```', '',
           '- Each material uses its own random generator (seed = `{seed}:{text type}:{id}`), independent of processing order; rerunning the same command gives identical output.',
           f'- CPU only, single process; run time {seconds:.0f} s.', '']
    path.write_text('\n'.join(md), encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=4, help='maximum variants per material (original excluded)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--max-len', type=int, default=512, help='maximum tokens the model reads (including special tokens), same as finetune.py --max-len')
    ap.add_argument('--limit', type=int, default=0, help='use only the first N per group (for testing)')
    ap.add_argument('--out', default=str(TEXTS / 'aug'))
    args = ap.parse_args()
    t0 = time.time()
    init_words()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for g in GROUPS:
        for i, line in enumerate(open(TEXTS / f'{g}.jsonl', encoding='utf-8')):
            if args.limit and i >= args.limit:
                break
            d = json.loads(line)
            recs.append({'id': d['id'], 'ion': d['ion'], 'card': d.get('card') or '', 'robocrys_short': d.get('robocrys_short') or ''})
    print('materials', len(recs), flush=True)
    tv = true_numbers()
    print('numbers recomputed', round(time.time() - t0), 's', flush=True)
    reader = Reader(args.max_len)
    stats = {k: collections.defaultdict(int) for k in KINDS}
    for k in KINDS:
        for key in ('len_orig', 'len_var', 'len_orig_msb', 'len_var_msb', 'len_diff', 'ratios', 'n_variants', 'trunc_flags'):
            stats[k][key] = []
    samples = {k: [] for k in KINDS}
    pool = {k: [] for k in KINDS}
    for k in KINDS:
        st = stats[k]
        st['n'] = len(recs)
        with open(out_dir / f'{k}_aug.jsonl', 'w', encoding='utf-8') as fo:
            for j, r in enumerate(recs):
                rng = random.Random(f'{args.seed}:{k}:{r["id"]}')
                text, vs = r[k], []
                if text:
                    lens0, cuts0 = reader.read(model_text(k, r['ion'], text))
                    cut = min(cuts0.values())
                    st['n_text'] += 1
                    st['len_orig'].append(lens0['BatteryBERT'])
                    st['len_orig_msb'].append(lens0['MatSciBERT'])
                    st['truncated'] += cut < INF
                    st['trunc_flags'].append(cut < INF)
                    if k == 'card':
                        ci = card_info(text, tv[r['id']])
                        if ci is None:
                            st['parse_fail'] += 1
                        else:
                            st['num_mismatch_groups'] += len(ci['mismatch'])
                            vs = card_variants(ci, args.n, rng, reader, lens0, cuts0, st)
                    else:
                        tree = parse_short(text)
                        if tree is None:
                            st['parse_fail'] += 1
                        else:
                            st['multi_comp'] += len(tree['comps']) > 1
                            vs = short_variants(tree, text, r['ion'], args.n, rng, reader, lens0, cuts0, st)
                    if cut == INF and len(vs) >= 2 and len(text) <= (700 if k == 'card' else 900):
                        pool[k].append((r['id'], text, vs))
                else:
                    st['empty'] += 1
                    st['trunc_flags'].append(False)
                st['n_variants'].append(len(vs))
                st['n_full'] += len(vs) == args.n
                fo.write(json.dumps({'id': r['id'], 'variants': vs}, ensure_ascii=False) + '\n')
                if (j + 1) % 500 == 0:
                    print(k, j + 1, '/', len(recs), round(time.time() - t0), 's', flush=True)
        samples[k] = random.Random(args.seed).sample(pool[k], min(2, len(pool[k])))
        print(k, 'done: variants', sum(st['n_variants']), '; not parsed', st['parse_fail'], '; dropped', st['rejected_info'], st['rejected_visible'], st['rejected_too_long'],
              '; mismatched number groups', st['num_mismatch_groups'], flush=True)
    write_readme(out_dir / 'README.md', args, stats, samples, time.time() - t0)
    print('done', round(time.time() - t0), 's ->', out_dir, flush=True)


if __name__ == '__main__':
    main()
