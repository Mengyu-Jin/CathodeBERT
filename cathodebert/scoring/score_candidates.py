"""Score materials with trained CathodeBERT weights: CathodeBERT-Cls, CathodeBERT-Prop and CathodeBERT-Synth.

Same averaging as for the candidate scores of the paper:
  - CathodeBERT-Cls: mean of the cathode probabilities of the 5 split models; SD over the 5 (ddof = 1).
  - CathodeBERT-Prop: mean of 5 models x 5 splits = 25 predictions (original units), then the negative-value rule of
    training/postprocess.py (max volume expansion and both stabilities below 0 are set to 0; average voltage unchanged);
    SD over the 25 raw predictions (ddof = 1, before the rule).
  - CathodeBERT-Synth: mean of 6 models (positives from MP experimental structures / COD, three runs each); SD ddof = 1.
Input text: Cls and Prop read the structure description card (field ``card``); Synth reads ``material_string`` with fractional
coordinates rounded to 4 decimals (as in training, training/cathodesynth_train.round_coords). Texts longer than 512 tokens are truncated.
Precision: bf16 autocast on GPU, fp32 on CPU.

Weights root CATHODEBERT_WEIGHTS (default <repository>/weights), as written by the training commands in README.md:
  CathodeBERT-Cls/split1..split5/{encoder/, head.pt, meta.json}
  CathodeBERT-Prop/model1..model5/split1..split5/{encoder/, head.pt, meta.json}
  CathodeBERT-Synth/model1..model6/matscibert_<tag>.pt
The Synth checkpoints hold the whole network; the encoder configuration and tokenizer are taken from the base model
MatSciBERT (--synth-base; default <CATHODEBERT_MODELS>/matscibert).

Usage:
  python -I -X utf8 cathodebert/scoring/score_candidates.py --texts data/texts/candidates.jsonl --out scores.csv
         [--limit 50] [--device cpu|cuda] [--models cls prop synth] [--weights DIR] [--compare ROOT]
  --compare ROOT: compare with the candidate scores stored under ROOT/results and print the largest differences.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402
import postprocess as pp  # noqa: E402

SPLITS = [f'split{k}' for k in range(1, 6)]                     # split k = data/splits/split{k}.json
PROP_MODELS = [f'model{k}' for k in range(1, 6)]
SYNTH_MODELS = {'model1': 'mp_exp_r4', 'model2': 'mp_exp_r4_s43', 'model3': 'mp_exp_r4_s44',
                'model4': 'cod_r4', 'model5': 'cod_r4_s43', 'model6': 'cod_r4_s44'}


def split_dir(d, split):
    """d/splitK as written by finetune.py --save-model"""
    p = d / split
    if p.exists():
        return p
    raise FileNotFoundError(f'{p} not found')


def weights(root, models=('cls', 'prop', 'synth')):
    """model paths under the weights root"""
    root = Path(root)
    w = {}
    if 'cls' in models:
        w['cls'] = {s: split_dir(root / 'CathodeBERT-Cls', s) for s in SPLITS}
    if 'prop' in models:
        w['prop'] = {(m, s): split_dir(root / 'CathodeBERT-Prop' / m, s) for m in PROP_MODELS for s in SPLITS}
    if 'synth' in models:
        w['synth'] = {m: root / 'CathodeBERT-Synth' / m / f'matscibert_{tag}.pt' for m, tag in SYNTH_MODELS.items()}
        missing = [str(p) for p in w['synth'].values() if not p.exists()]
        assert not missing, f'missing Synth checkpoints: {missing}'
    return w


WEIGHTS = None            # filled in main()
SYNTH_BASE = None
# candidate scores stored under results/ (for --compare); {split} = split1..5
STORED = {
    'cls': 'results/phase4x/SAVE_V2_E_ms_card_cls_aug/candidates/matscibert__card__cls__{split}.csv',
    'prop': 'results/ensemble/FIVE_V2_BF_card_reg_pat8/candidates.csv',
    'synth': 'results/cathodesynth/candidates_ensemble.csv',
}
TARGETS = ['average_voltage', 'max_delta_volume', 'stability_charge', 'stability_discharge']
MAX_LEN = 512


class Net(torch.nn.Module):
    """Encoder -> mean pooling -> Dropout + Linear (same as Net in training/finetune.py)."""

    def __init__(self, enc, n_out, dropout=0.1):
        super().__init__()
        self.enc = enc
        self.head = torch.nn.Sequential(torch.nn.Dropout(dropout), torch.nn.Linear(enc.config.hidden_size, n_out))

    def forward(self, ids, mask):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        m = mask.unsqueeze(-1).to(h.dtype)
        return self.head(((h * m).sum(1) / m.sum(1).clamp(min=1)).float())


def load_saved(d, dev):
    from transformers import AutoModel, AutoTokenizer
    meta = json.load(open(d / 'meta.json', encoding='utf-8'))
    assert meta['arch'] == 'bert' and meta['pool'] == 'mean' and meta['max_len'] == MAX_LEN and meta['target_transform'] == 'none', d
    tok = AutoTokenizer.from_pretrained(str(d / 'encoder'))
    net = Net(AutoModel.from_pretrained(str(d / 'encoder'), add_pooling_layer=False), meta['n_out'], meta['head_dropout'])
    net.head.load_state_dict(torch.load(d / 'head.pt', map_location='cpu', weights_only=True))
    return meta, tok, net.to(dev).eval()


def load_synth(pt, dev):
    from transformers import AutoModel, AutoTokenizer
    base = SYNTH_BASE
    tok = AutoTokenizer.from_pretrained(str(base))
    net = Net(AutoModel.from_pretrained(str(base), add_pooling_layer=False), 1)
    net.load_state_dict(torch.load(pt, map_location='cpu', weights_only=True))
    return tok, net.to(dev).eval()


def raw_outputs(tok, net, texts, dev, batch=32):
    ids = tok(texts, truncation=True, max_length=MAX_LEN)['input_ids']
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    order = sorted(range(len(ids)), key=lambda j: len(ids[j]))
    out = [None] * len(ids)
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
        for k in range(0, len(order), batch):
            b = order[k:k + batch]
            L = max(len(ids[j]) for j in b)
            x = torch.tensor([ids[j] + [pad] * (L - len(ids[j])) for j in b], device=dev)
            m = torch.tensor([[1] * len(ids[j]) + [0] * (L - len(ids[j])) for j in b], device=dev)
            for j, v in zip(b, net(x, m).float().cpu().numpy()):
                out[j] = v
    return np.array(out, dtype=float)


def round_coords(ms, nd=4):
    """Round fractional coordinates to nd decimals (trailing zeros removed); lattice parameters unchanged."""
    def fix(m):
        vals = [round(float(v), nd) + 0.0 for v in m.group(1).split()]
        return '[' + ' '.join(f'{v:.{nd}f}'.rstrip('0').rstrip('.') or '0' for v in vals) + ']'
    head, lat, body = ms.split('|', 2)
    return head + '|' + lat + '|' + re.sub(r'\[([^\]]*)\]', fix, body)


def sd1(a, axis=0):
    return np.std(a, axis=axis, ddof=1)


def score(rows, models, dev, log=print):
    res = {}
    t0 = time.time()
    if 'cls' in models:
        texts = [r['card'] for r in rows]
        P = []
        for s, d in WEIGHTS['cls'].items():
            meta, tok, net = load_saved(d, dev)
            assert meta['task'] == 'cls'
            P.append(1 / (1 + np.exp(-raw_outputs(tok, net, texts, dev)[:, 0])))
            log(f'Cls {s} done ({time.time() - t0:.0f} s)')
            del net
        P = np.stack(P)
        res['cls'] = dict(per_model=P, mean=P.mean(0), sd=sd1(P))
    if 'prop' in models:
        texts = [r['card'] for r in rows]
        V = []
        for (m, s), d in WEIGHTS['prop'].items():
            meta, tok, net = load_saved(d, dev)
            assert meta['task'] == 'reg' and meta['targets'] == TARGETS
            raw = raw_outputs(tok, net, texts, dev)
            V.append(raw * np.array(meta['sd']) + np.array(meta['mu']))
            log(f'Prop {m}/{s} done ({time.time() - t0:.0f} s)')
            del net
        V = np.stack(V)                     # 25 x materials x 4
        mean = V.mean(0)
        tidy = np.array([[pp.tidy(t, float(x)) for t, x in zip(TARGETS, row)] for row in mean])
        res['prop'] = dict(per_model=V, mean_raw=mean, mean=tidy, sd=sd1(V))
    if 'synth' in models:
        texts = [round_coords(r['material_string'], 4) for r in rows]
        P = []
        for n, pt in WEIGHTS['synth'].items():
            tok, net = load_synth(pt, dev)
            P.append(1 / (1 + np.exp(-raw_outputs(tok, net, texts, dev)[:, 0])))
            log(f'Synth {n} done ({time.time() - t0:.0f} s)')
            del net
        P = np.stack(P)
        res['synth'] = dict(per_model=P, mean=P.mean(0), sd=sd1(P))
    return res


def write(out, rows, res):
    head = ['id', 'ion']
    if 'cls' in res:
        head += ['p_cathode_CathodeBERT-Cls', 'p_cathode_sd']
    if 'prop' in res:
        head += TARGETS + [t + '_sd' for t in TARGETS]
    if 'synth' in res:
        head += ['p_synth_CathodeBERT-Synth', 'p_synth_sd']
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(head)
        for i, r in enumerate(rows):
            x = [r['id'], r['ion']]
            if 'cls' in res:
                x += [round(float(res['cls']['mean'][i]), 5), round(float(res['cls']['sd'][i]), 5)]
            if 'prop' in res:
                x += [round(float(v), 5) for v in res['prop']['mean'][i]] + [round(float(v), 5) for v in res['prop']['sd'][i]]
            if 'synth' in res:
                x += [round(float(res['synth']['mean'][i]), 4), round(float(res['synth']['sd'][i]), 4)]
            w.writerow(x)


def compare(project, rows, res):
    rd = lambda p: list(csv.DictReader(open(project / p, encoding='utf-8-sig')))
    ids = [r['id'] for r in rows]
    rep = {}
    if 'cls' in res:
        per = []
        for k, s in enumerate(SPLITS):
            st = {r['id']: float(r['p_cathode']) for r in rd(STORED['cls'].format(split=s))}
            d = np.abs(res['cls']['per_model'][k] - np.array([st[i] for i in ids]))
            per.append(np.array([st[i] for i in ids]))
            rep[f'cls {s} single model |difference| max / mean'] = (float(d.max()), float(d.mean()))
        sm = np.mean(per, 0)
        d = np.abs(res['cls']['mean'] - sm)
        rep['cls mean of 5 splits |difference| max / mean'] = (float(d.max()), float(d.mean()))
        rep['cls number with different > 0.5 decision'] = int(np.sum((res['cls']['mean'] > 0.5) != (sm > 0.5)))
    if 'prop' in res:
        st = {r['id']: r for r in rd(STORED['prop'])}
        for j, t in enumerate(TARGETS):
            d = np.abs(res['prop']['mean'][:, j] - np.array([float(st[i][t]) for i in ids]))
            rep[f'prop {t} |difference| max / mean'] = (float(d.max()), float(d.mean()))
    if 'synth' in res:
        st = {r['id']: r for r in rd(STORED['synth'])}
        d = np.abs(res['synth']['mean'] - np.array([float(st[i]['p_synth_cathodesynth']) for i in ids]))
        rep['synth mean of 6 models |difference| max / mean'] = (float(d.max()), float(d.mean()))
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--texts', type=config.path_arg, required=True, help='jsonl with id, ion, card, material_string per line (e.g. data/texts/candidates.jsonl from make_texts.py)')
    ap.add_argument('--out', type=config.path_arg, required=True)
    ap.add_argument('--limit', type=int, default=0, help='only the first N lines (for a quick check)')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--models', nargs='*', default=['cls', 'prop', 'synth'], choices=['cls', 'prop', 'synth'])
    ap.add_argument('--weights', default=str(config.WEIGHTS), help='weights root (default: CATHODEBERT_WEIGHTS)')
    ap.add_argument('--synth-base', default=str(config.MODELS / 'matscibert'),
                    help='MatSciBERT folder (or Hugging Face id m3rg-iitd/matscibert) for the Synth encoder configuration and tokenizer')
    ap.add_argument('--compare', default=None, help='root folder with results/: compare with the stored candidate scores')
    ap.add_argument('--threads', type=int, default=0)
    a = ap.parse_args()
    global WEIGHTS, SYNTH_BASE
    WEIGHTS, SYNTH_BASE = weights(a.weights, a.models), a.synth_base
    if a.threads:
        torch.set_num_threads(a.threads)
    rows = [json.loads(l) for l in open(a.texts, encoding='utf-8') if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    for m in a.models:
        k = 'material_string' if m == 'synth' else 'card'
        miss = [r['id'] for r in rows if not (r.get(k) or '').strip()]
        assert not miss, f'{len(miss)} records without {k}: {miss[:3]}'
    t = time.time()
    res = score(rows, a.models, a.device)
    sec = time.time() - t
    write(a.out, rows, res)
    info = {'n': len(rows), 'device': a.device, 'seconds': round(sec, 1), 'seconds_per_1000_materials': round(sec / len(rows) * 1000, 1)}
    if a.compare:
        info['compare_with_stored'] = compare(Path(a.compare), rows, res)
    print(json.dumps(info, ensure_ascii=False, indent=1))
    json.dump(info, open(Path(a.out).with_suffix('.check.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
