"""Fine-tune a language model on structure texts (encoder and output layer trained together).

The five ions are trained together; each text starts with "ion: ...", and scores are reported per ion.
  - cls: positives = discharged battery materials, negatives = sampled materials; output = cathode probability.
  - reg: one output layer for the four properties (average voltage, max volume change, charge / discharge stability),
    each standardized; interquartile-range outliers are masked out of the loss and the test scores.
Splits are split1-5; 10% of the training set is held out for validation and the epoch with the lowest validation
loss is kept (early stopping). After each split the 8,991 candidates are scored.
Pooling: mean over positions for BERT-type models and T5; the [CLS] position for LLM-Prop (with its preprocessing).

Usage:  python -I -X utf8 cathodebert/training/finetune.py --model bert-base-cased --kind card --task cls [options]
Options:
  --task cls|reg           classification or regression
  --kind NAME              text field to read (card, card_kb, ...)
  --splits S ...           splits to train (default split1-5)
  --epochs N               maximum epochs (default 12 for cls, 30 for reg)
  --patience N             early-stopping patience (default 4)
  --lr X                   learning rate (default depends on the architecture)
  --batch N                batch size (default 16)
  --max-len N              maximum tokens per text (default 512)
  --limit N                use only the first N samples, for a quick test
  --device cuda|cpu        device
  --no-candidates          do not score the candidates
  --save-model DIR         save the kept weights to DIR/{split}/: encoder/, head.pt, meta.json
  --gpu-mem-gb X           GPU memory limit for this process (default 6.2 for qwen)
  --out-tag NAME           write results to results/phase4x/NAME/; required with any non-default option below
  --chunks N               read long texts in up to N segments of max-len tokens (BERT-type and T5 only)
  --grad-accum K           gradient accumulation over K mini-batches
  --aug KIND               training-time text augmentation from data/texts/aug/{KIND}_aug.jsonl (must equal --kind)
  --aug-file FILE          other augmentation file
  --loss mse|huber         regression training loss; validation loss is always MSE
  --llrd X                 layer-wise learning-rate decay (default 1 = none)
  --head-dropout X         dropout before the output layer (default 0.1)
  --warmup X               warm-up fraction of the update steps (default 0.06), then linear decay to 0
  --extra-texts FILE       also score the materials in FILE (jsonl with id, ion and the --kind field)
  --targets A,B            train only these regression targets
  --target-transform none|log_stab   log_stab: stabilities mapped to ln(1 + y / 0.05) before standardization
  --val-per-target         record the validation error of each target at the best epoch
  --run-seed N             other training seed (initialization, shuffling, dropout); validation split unchanged

Output: results/phase4/{model}__{kind}__{task}__{split}.json (per-ion metrics, training history),
        results/phase4/candidates/{same}.csv (candidate predictions), results/phase4/predictions/{same}.csv (test set)
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, copy, csv, gc, hashlib, json, math, os, random, re, sys, time, warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TRANSFORMERS_NO_TF', '1')
NEW = config.ROOT
config.setup_path()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import train_gbdt as tg  # noqa: E402
import embed as E  # noqa: E402

OUT = NEW / 'results/phase4'
OUTX = NEW / 'results/phase4x'  # results of runs with --out-tag, one folder per name
TARGETS = tg.TARGETS
DEFAULT_LR = {'bert': 3e-5, 't5': 1e-4, 'llmprop': 1e-4, 'qwen': 2e-4}
CHUNK_ARCHS = ('bert', 't5')  # --chunks needs mean pooling and a tokenizer that adds special tokens
TEXT_FILES = {'card_kb': 'data/texts/kb/{group}.jsonl',
              'card_noxm': 'data/texts/noxm/{group}.jsonl',
              'card_phys': 'data/texts/phys/{group}.jsonl',
              'card_phys2': 'data/texts/phys2/{group}.jsonl',
              'card_2state': 'data/texts/twostate/{group}.jsonl'}  # other kinds are read from data/texts/{group}.jsonl
ION_IN_TEXT = ('card', 'card_kb', 'card_noxm', 'card_phys', 'card_phys2', 'card_2state')  # kinds whose text already starts with "ion: ..."
LOG_STAB = ('stability_charge', 'stability_discharge')  # targets transformed by log_stab (energy above hull, eV/atom)
EHULL_SCALE = 0.05  # y' = ln(1 + y / 0.05)


def read_texts(group, kind):
    out = {}
    for line in open(NEW / TEXT_FILES.get(kind, 'data/texts/{group}.jsonl').format(group=group), encoding='utf-8'):
        d = json.loads(line)
        t = d.get(kind) or ''
        if t.strip():
            if kind not in ION_IN_TEXT:
                t = f'ion: {d["ion"]} | ' + t  # name the ion for joint training
            out[d['id']] = (d['ion'], t)
    return out


def read_extra(path, kind):
    """--extra-texts file -> {id: (ion, text)}, read as in read_texts; empty texts are skipped."""
    out = {}
    for line in open(path, encoding='utf-8'):
        if not line.strip():
            continue
        d = json.loads(line)
        t = d.get(kind) or ''
        if t.strip():
            if kind not in ION_IN_TEXT:
                t = f'ion: {d["ion"]} | ' + t
            out[d['id']] = (d['ion'], t)
    return out


def build_model(name, n_out, dev, head_dropout=0.1):
    from transformers import AutoModel, AutoTokenizer, T5Config, T5EncoderModel
    sp = E.SPECS[name]
    p = E.MODELS / sp['path']
    if sp['arch'] == 'bert':
        tok = AutoTokenizer.from_pretrained(str(p))
        enc = AutoModel.from_pretrained(str(p), add_pooling_layer=False)
        dim, pool = enc.config.hidden_size, 'mean'
    elif sp['arch'] == 't5':
        tok = AutoTokenizer.from_pretrained(str(p))
        enc = T5EncoderModel.from_pretrained(str(p))
        dim, pool = enc.config.d_model, 'mean'
    elif sp['arch'] == 'llmprop':
        tok = AutoTokenizer.from_pretrained(str(p / 'tokenizer'))
        tok.add_tokens(['[CLS]', '[NUM]', '[ANG]'])
        sd = torch.load(p / 'checkpoints' / sp['ckpt'], map_location='cpu', weights_only=True)
        cfg = T5Config(vocab_size=sd['model.shared.weight'].shape[0], d_model=512, d_kv=64, d_ff=1024, num_layers=8, num_heads=6,
                       feed_forward_proj='gated-gelu')
        enc = T5EncoderModel(cfg)
        enc.load_state_dict({k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')}, strict=False)
        dim, pool = 512, 'cls'
    elif sp['arch'] == 'qwen':  # 1.5B decoder: frozen, only LoRA adapters trained; gradient checkpointing saves memory
        from transformers import AutoModel
        from peft import LoraConfig, get_peft_model
        tok = AutoTokenizer.from_pretrained(str(p))
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        base = AutoModel.from_pretrained(str(p), torch_dtype=torch.bfloat16)
        base.config.use_cache = False  # no generation, so no key-value cache
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'])
        enc = get_peft_model(base, cfg)
        dim, pool = base.config.hidden_size, 'mean'
    else:
        raise ValueError(f'{name} cannot be fine-tuned')
    f32 = sp['arch'] == 'qwen'  # Qwen outputs bf16

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc
            self.head = torch.nn.Sequential(torch.nn.Dropout(head_dropout), torch.nn.Linear(dim, n_out))

        def forward(self, ids, mask, seg_w=None):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
            if f32:
                h = h.float()  # average in fp32: bf16 is too coarse for long sums
            if pool == 'cls':
                v = h[:, 0]
            else:
                m = mask.unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            if seg_w is not None:  # seg_w[i, s] = token share of segment s in text i, so the result is the mean over all positions
                v = (seg_w.unsqueeze(-1) * v.float().unsqueeze(0)).sum(1)
            return self.head(v.float())

    prep = E.llmprop_preprocess if sp['arch'] == 'llmprop' else (lambda t: t)
    return tok, Net().to(dev), prep, sp['arch']


def encode(tok, prep, texts, max_len):
    return tok([prep(t) for t in texts], truncation=True, max_length=max_len)['input_ids']


def encode_chunks(tok, prep, texts, max_len, n):
    """Tokenize without truncation and cut into at most n segments of max_len tokens, each with the special tokens.
    Returns (segments per text as int32 arrays, number of texts still truncated)."""
    pre, suf = E.special_layout(tok)
    cap = max_len - len(pre) - len(suf)
    out, n_cut = [], 0
    for i in range(0, len(texts), 256):  # tokenize in blocks to save memory
        for e in tok([prep(t) for t in texts[i:i + 256]], add_special_tokens=False, verbose=False)['input_ids']:
            n_cut += len(e) > cap * n
            out.append([np.array(pre + e[j:j + cap] + suf, dtype=np.int32) for j in range(0, min(len(e), cap * n), cap)]
                       or [np.array(pre + suf, dtype=np.int32)])
    return out, n_cut


def batches(idx, ids, bs, pad, dev, shuffle_seed=None):
    idx = list(idx)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        L = max(len(ids[j]) for j in b)
        x = torch.full((len(b), L), pad, dtype=torch.long)
        m = torch.zeros((len(b), L), dtype=torch.long)
        for r, j in enumerate(b):
            x[r, :len(ids[j])] = torch.tensor(ids[j])
            m[r, :len(ids[j])] = 1
        yield b, x.to(dev), m.to(dev)


def chunk_batches(idx, ids, bs, pad, dev, shuffle_seed=None):
    """Mini-batches of segmented texts (same sampling as batches): all segments padded together, plus weights
    for merging the segments by token count."""
    idx = list(idx)
    if shuffle_seed is not None:
        random.Random(shuffle_seed).shuffle(idx)
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        segs = [(r, s) for r, j in enumerate(b) for s in ids[j]]
        L = max(len(s) for _, s in segs)
        x = torch.full((len(segs), L), pad, dtype=torch.long)
        m = torch.zeros((len(segs), L), dtype=torch.long)
        w = torch.zeros((len(b), len(segs)))
        for k, (r, s) in enumerate(segs):
            x[k, :len(s)] = torch.from_numpy(s)
            m[k, :len(s)] = 1
            w[r, k] = len(s)
        yield b, x.to(dev), m.to(dev), (w / w.sum(1, keepdim=True)).to(dev)


def predict(net, idx, ids, bs, pad, dev, chunked=False):
    net.eval()
    out = {}
    with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
        if chunked:  # sort by segment count and length
            for b, x, m, w in chunk_batches(sorted(idx, key=lambda j: (len(ids[j]), sum(map(len, ids[j])))), ids, bs * 2, pad, dev):
                for j, v in zip(b, net(x, m, w).float().cpu().numpy()):
                    out[j] = v
            return out
        for b, x, m in batches(sorted(idx, key=lambda j: len(ids[j])), ids, bs * 2, pad, dev):
            for j, v in zip(b, net(x, m).float().cpu().numpy()):
                out[j] = v
    return out


def load_aug(path):
    """Augmentation file -> {id: [variants]}, one {"id": ..., "variants": [...]} per line; stops on an unreadable line."""
    aug = {}
    with open(path, encoding='utf-8') as f:
        for k, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                raise SystemExit(f'augmentation file {path}: line {k} cannot be read (maybe still being generated)')
            v = [t for t in d.get('variants') or [] if isinstance(t, str) and t.strip()]
            if v:
                aug.setdefault(d['id'], []).extend(v)
    return aug


def llrd_groups(net, lr, decay):
    """Parameter groups for layer-wise learning-rate decay: head lr; top encoder layer lr x decay, x decay per layer below;
    embeddings lr x decay^(layers + 1); parameters outside the layers count as the top layer."""
    rows = []
    for name, q in net.named_parameters():
        if q.requires_grad:
            mt = re.search(r'\.(?:layer|layers|block)\.(\d+)\.', name)
            rows.append((name, q, int(mt.group(1)) if mt else None))
    nl = 1 + max((k for _, _, k in rows if k is not None), default=-1)
    if nl == 0:
        raise SystemExit('--llrd: no encoder layers (layer.N / layers.N / block.N) found in the parameter names')
    groups = {}
    for name, q, k in rows:
        e = 0 if name.startswith('head.') else nl - k if k is not None else nl + 1 if ('embed' in name or 'shared' in name) else 1
        groups.setdefault(e, []).append(q)
    return [{'params': qs, 'lr': lr * decay ** e} for e, qs in sorted(groups.items())]


def accum_scales(task, mbs, mk, k):
    """Loss scale of each mini-batch so that the accumulated gradient equals that of the whole group
    (denominator: samples for cls, unmasked targets for reg)."""
    den = [len(b) if task == 'cls' else float(mk[b].sum()) for b in mbs]
    sc = []
    for g in range(0, len(mbs), k):
        tot = sum(den[g:g + k])
        sc += [d / tot if tot > 0 else 0.0 for d in den[g:g + k]]
    return sc


def to_train(Y, logk):
    """Original units -> training values: columns logk become ln(1 + y / 0.05) (negatives clipped to 0).
    Returned unchanged when logk is empty."""
    if not logk:
        return Y
    Y = np.array(Y, dtype=float)
    Y[:, logk] = np.log1p(np.clip(Y[:, logk], 0, None) / EHULL_SCALE)
    return Y


def to_orig(v, k, logk):
    """Training value (unstandardized) -> original units: y = 0.05 x (exp(y') - 1) if k is in logk."""
    return np.expm1(v) * EHULL_SCALE if k in logk else v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--kind', default='card')
    ap.add_argument('--task', choices=['cls', 'reg'], required=True)
    ap.add_argument('--splits', nargs='+', default=[f'split{k}' for k in range(1, 6)])
    ap.add_argument('--epochs', type=int, default=0, help='default 12 for cls, 30 for reg')
    ap.add_argument('--patience', type=int, default=4)
    ap.add_argument('--lr', type=float, default=0)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--no-candidates', action='store_true')
    ap.add_argument('--save-model', type=config.path_arg, default=None, help='save the kept weights of each split to DIR/{split}/')
    ap.add_argument('--gpu-mem-gb', type=float, default=None, help='GPU memory limit in GB (default 6.2 for qwen, none otherwise)')
    ap.add_argument('--out-tag', default='', help='write results to results/phase4x/{name}/ (default: results/phase4/)')
    ap.add_argument('--chunks', type=int, default=1, help='read long texts in up to N segments (default 1 = first max-len tokens); BERT-type and T5 only')
    ap.add_argument('--grad-accum', type=int, default=1, help='gradient accumulation: update every K mini-batches (default 1)')
    ap.add_argument('--aug', default=None, help='training-time text augmentation (must equal --kind); reads data/texts/aug/{kind}_aug.jsonl')
    ap.add_argument('--aug-file', default=None, help='other augmentation file')
    ap.add_argument('--loss', choices=['mse', 'huber'], default=None, help='regression training loss (default mse); validation loss is always mse')
    ap.add_argument('--llrd', type=float, default=1.0, help='layer-wise learning-rate decay (default 1 = none)')
    ap.add_argument('--head-dropout', type=float, default=0.1, help='dropout before the output layer (default 0.1)')
    ap.add_argument('--warmup', type=float, default=0.06, help='warm-up fraction of the update steps (default 0.06)')
    ap.add_argument('--extra-texts', default=None, help='also score these materials: jsonl with id, ion and the --kind field per line; '
                                                        'predicted after each split, written to extra/{name}.csv')
    ap.add_argument('--targets', default=None, help='train only these regression targets, comma-separated (default all four): ' + ','.join(TARGETS))
    ap.add_argument('--target-transform', choices=['none', 'log_stab'], default='none',
                    help="log_stab: stabilities mapped to ln(1 + y / 0.05) before standardization; predictions mapped back (default none)")
    ap.add_argument('--val-per-target', action='store_true', help='record the validation MSE of each target at the best epoch; '
                                                                   'automatic with --targets or log_stab')
    ap.add_argument('--run-seed', type=int, default=None, help='other training seed for ensembles (initialization, shuffling, dropout); validation split unchanged')
    args = ap.parse_args()
    arch0 = E.SPECS.get(args.model, {}).get('arch')
    if args.out_tag and (args.out_tag.startswith('.') or not re.fullmatch(r'[\w.\-]+', args.out_tag)):
        ap.error('--out-tag may contain only letters, digits, underscores, dots and hyphens, and must not start with a dot')
    if args.chunks < 1 or args.grad_accum < 1:
        ap.error('--chunks and --grad-accum must be at least 1')
    if args.chunks > 1 and arch0 not in CHUNK_ARCHS:
        ap.error(f'--chunks supports only BERT-type models and T5 (mean pooling); {args.model} is {arch0}, not supported')
    if args.loss and args.task != 'reg':
        ap.error('--loss is for regression only (--task reg)')
    if args.aug_file and not args.aug:
        ap.error('--aug-file needs --aug')
    if args.aug and args.aug != args.kind:
        ap.error(f'--aug {args.aug} differs from --kind {args.kind}, must be equal')
    aug_path = (Path(args.aug_file) if args.aug_file else NEW / f'data/texts/aug/{args.aug}_aug.jsonl') if args.aug else None
    if aug_path is not None and not aug_path.exists():
        ap.error(f'augmentation file {aug_path} not found')
    if not 0 < args.llrd <= 1 or not 0 <= args.head_dropout < 1 or not 0 <= args.warmup < 1:
        ap.error('--llrd must be in (0, 1]; --head-dropout and --warmup in [0, 1)')
    tnames = list(TARGETS)  # regression targets, in the original order
    if args.targets is not None:
        want = [t.strip() for t in args.targets.split(',') if t.strip()]
        bad = [t for t in want if t not in TARGETS]
        if bad or not want:
            ap.error(f'--targets must be chosen from {",".join(TARGETS)}, comma-separated; unknown: {",".join(bad) or "(empty)"}')
        tnames = [t for t in TARGETS if t in want]
    if (args.targets is not None or args.target_transform != 'none' or args.val_per_target) and args.task != 'reg':
        ap.error('--targets, --target-transform and --val-per-target are for regression only (--task reg)')
    if args.target_transform == 'log_stab' and not set(tnames) & set(LOG_STAB):
        ap.error('--target-transform log_stab transforms the stabilities; --targets must include at least one')
    logk = [k for k, t in enumerate(tnames) if t in LOG_STAB] if args.target_transform == 'log_stab' else []  # columns to transform
    vt_on = args.val_per_target or tnames != TARGETS or args.target_transform != 'none'
    changed = [k for k, v in (('chunks', args.chunks != 1), ('grad-accum', args.grad_accum != 1), ('aug', bool(args.aug)),
                              ('loss', args.loss == 'huber'), ('llrd', args.llrd != 1.0), ('head-dropout', args.head_dropout != 0.1),
                              ('warmup', args.warmup != 0.06), ('targets', tnames != TARGETS),
                              ('target-transform', args.target_transform != 'none'), ('val-per-target', args.val_per_target),
                              ('run-seed', args.run_seed is not None)) if v]
    if changed and not args.out_tag and not args.limit:
        ap.error('non-default --' + ', --'.join(changed) + ' needs --out-tag (results go to results/phase4x/{name}/)')
    if args.kind in TEXT_FILES:
        miss = [g for g in ('positives', 'negatives', 'candidates') if not (NEW / TEXT_FILES[args.kind].format(group=g)).exists()]
        if miss:
            ap.error(f'text files for --kind {args.kind} not found ({", ".join(miss)}); '
                     f'{ {"card_noxm": "prepare these text files first", "card_phys": "prepare these text files first", "card_phys2": "prepare these text files first", "card_2state": "prepare these text files first"}.get(args.kind, "prepare these text files first")}')
    extra_path = Path(args.extra_texts) if args.extra_texts else None
    if extra_path is not None and not extra_path.exists() and not extra_path.is_absolute():
        extra_path = NEW / extra_path  # relative path: try the project folder
    if extra_path is not None and not extra_path.exists():
        ap.error(f'--extra-texts file not found: {args.extra_texts}')
    extra = read_extra(extra_path, args.kind) if extra_path is not None else None
    if extra is not None and not extra:
        ap.error(f'--extra-texts file has no {args.kind} texts')
    extra_sha1 = hashlib.sha1(extra_path.read_bytes()).hexdigest()[:16] if extra_path is not None else None  # file version
    dev = args.device
    cap = args.gpu_mem_gb if args.gpu_mem_gb is not None else (6.2 if arch0 == 'qwen' else 0)
    if dev == 'cuda' and cap > 0:  # on Windows the driver silently falls back to system memory; fail instead
        torch.cuda.set_per_process_memory_fraction(min(1.0, cap * 1e9 / torch.cuda.get_device_properties(0).total_memory))
    epochs = args.epochs or (12 if args.task == 'cls' else 30)
    aug = load_aug(aug_path) if aug_path is not None else None
    aug_sha1 = hashlib.sha1(aug_path.read_bytes()).hexdigest()[:16] if aug_path is not None else None  # file version
    pos = tg.load_positives()
    T = {g: read_texts(g, args.kind) for g in ('positives', 'negatives', 'candidates')}
    out_dir = OUTX / args.out_tag if args.out_tag else OUT
    if not (args.out_tag and args.limit):  # a tagged test run writes nothing
        (out_dir / 'candidates').mkdir(parents=True, exist_ok=True)
        (out_dir / 'predictions').mkdir(parents=True, exist_ok=True)
    if extra is not None and not args.limit:
        (out_dir / 'extra').mkdir(parents=True, exist_ok=True)

    for sname in args.splits:
        tag = f'{args.model}__{args.kind}__{args.task}__{sname}'
        lab = f'{args.out_tag}/{tag}' if args.out_tag else tag  # name for printing
        if (out_dir / f'{tag}.json').exists() and not args.limit:
            print(lab, 'result exists, skipped', flush=True)
            continue
        seed = 41 + int(sname.replace('split', ''))
        tseed = seed if args.run_seed is None else seed * 1000 + args.run_seed  # training seed; the validation split still uses seed
        random.seed(tseed)
        np.random.seed(tseed)
        torch.manual_seed(tseed)
        sp = json.load(open(tg.SPLITS_DIR / f'{sname}.json', encoding='utf-8'))
        # samples: (text id, ion, labels, mask)
        def items(part):
            rows = []
            for ion in tg.IONS:
                s = sp[ion]
                for b in s['pos_' + part]:
                    tid = pos[b]['tid']
                    if tid not in T['positives']:
                        continue
                    if args.task == 'cls':
                        rows.append((tid, ion, np.array([1.0]), np.array([1.0])))
                    else:
                        y = np.array([pos[b][t] if pos[b][t] is not None else 0.0 for t in tnames], dtype=float)
                        mk = np.array([0.0 if (pos[b]['out_' + t] or pos[b][t] is None) else 1.0 for t in tnames])
                        rows.append((tid, ion, y, mk))
                if args.task == 'cls':
                    rows += [(k, ion, np.array([0.0]), np.array([1.0])) for k in s['neg_' + part] if k in T['negatives']]
            return rows
        tr_all, te = items('train'), items('test')
        if args.limit:
            tr_all, te = tr_all[:args.limit], te[:max(8, args.limit // 4)]
        rng = random.Random(seed)
        order = list(range(len(tr_all)))
        rng.shuffle(order)
        nv = max(1, len(order) // 10)
        va, tr = [tr_all[i] for i in order[:nv]], [tr_all[i] for i in order[nv:]]
        # regression: standardize on the training set without outliers (after log_stab if set); mu0 / sd0 in original units
        if args.task == 'reg':
            Y = np.array([r[2] for r in tr]); M = np.array([r[3] for r in tr])
            mu0 = np.array([Y[M[:, k] > 0, k].mean() for k in range(len(tnames))])
            sd0 = np.array([Y[M[:, k] > 0, k].std() for k in range(len(tnames))])
            Y = to_train(Y, logk)
            mu = np.array([Y[M[:, k] > 0, k].mean() for k in range(len(tnames))])
            sd = np.array([Y[M[:, k] > 0, k].std() for k in range(len(tnames))])
        n_out = 1 if args.task == 'cls' else len(tnames)
        bkw = {'head_dropout': args.head_dropout} if args.head_dropout != 0.1 else {}
        tok, net, prep, arch = build_model(args.model, n_out, dev, **bkw)
        pad = tok.pad_token_id if tok.pad_token_id is not None else 0
        txt = lambda r: (T['positives'].get(r[0]) or T['negatives'].get(r[0]))[1]
        chunked = args.chunks > 1
        pkw = {'chunked': True} if chunked else {}
        seg_info = {}

        def enc(texts, part=None):  # texts -> tokens (lists of segments with --chunks)
            if not chunked:
                return encode(tok, prep, texts, args.max_len)
            ids, cut = encode_chunks(tok, prep, texts, args.max_len, args.chunks)
            if part:
                ns = [len(s) for s in ids]
                seg_info[part] = {'n': len(ids), 'segments_mean': round(float(np.mean(ns)), 3) if ns else 0.0,
                                  'n_multi_segment': sum(c > 1 for c in ns), 'n_still_cut': cut}
            return ids

        ids_tr = enc([txt(r) for r in tr], 'train')
        ids_va = enc([txt(r) for r in va], 'val')
        ids_te = enc([txt(r) for r in te], 'test')
        if chunked:
            print(lab, f'segmented reading ({args.max_len} tokens per segment, at most {args.chunks}):', seg_info, flush=True)
        alt, aug_stat = None, None
        if aug is not None:  # variants of each training sample, with the ion prefix added where missing
            alt = []
            for r in tr:
                vs = aug.get(r[0], [])
                if args.kind not in ('card', 'card_noxm'):  # card variants already start with "ion: ..."
                    p0 = f'ion: {(T["positives"].get(r[0]) or T["negatives"].get(r[0]))[0]} | '
                    vs = [t if t.startswith(p0) else p0 + t for t in vs]
                alt.append(vs)
            aug_stat = {'n_train': len(tr), 'n_with_variants': sum(1 for a in alt if a),
                        'variants_mean': round(float(np.mean([len(a) for a in alt])), 3) if alt else 0.0, 'n_picked_variant': 0, 'n_picked': 0}
            print(lab, 'text augmentation:', {k: aug_stat[k] for k in ('n_train', 'n_with_variants', 'variants_mean')}, flush=True)
        ytr = torch.tensor(to_train(np.array([r[2] for r in tr]), logk), dtype=torch.float32)
        mtr = torch.tensor(np.array([r[3] for r in tr]), dtype=torch.float32)
        if args.task == 'reg':
            ytr = (ytr - torch.tensor(mu, dtype=torch.float32)) / torch.tensor(sd, dtype=torch.float32)
        lr = args.lr or DEFAULT_LR[arch]
        if args.llrd != 1.0:
            groups = llrd_groups(net, lr, args.llrd)
            opt = torch.optim.AdamW(groups, lr=lr, weight_decay=0.01)
            print(lab, f'layer-wise learning rate: {len(groups)} groups, from output layer {groups[0]["lr"]:.3g} to embeddings {groups[-1]["lr"]:.3g}', flush=True)
        else:
            opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
        K = args.grad_accum
        n_mb = math.ceil(len(tr) / args.batch)  # mini-batches per epoch
        steps = epochs * math.ceil(n_mb / K)
        warm = max(1, int(args.warmup * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))

        def loss_fn(out, y, m, huber=False):
            if args.task == 'cls':
                return torch.nn.functional.binary_cross_entropy_with_logits(out, y)
            if huber:  # Huber, delta = 1 standard deviation (targets are standardized)
                return (torch.nn.functional.huber_loss(out, y, reduction='none', delta=1.0) * m).sum() / m.sum().clamp(min=1)
            return (((out - y) ** 2) * m).sum() / m.sum().clamp(min=1)

        def val_by_target(o):  # per-target validation MSE, standardized with training statistics in original units
            Yv, Mv = np.array([r[2] for r in va]), np.array([r[3] for r in va])
            mse, nv_t = {}, {}
            for k, t in enumerate(tnames):
                s = Mv[:, k] > 0
                p = to_orig(o[s, k].astype(float) * sd[k] + mu[k], k, logk)
                d = (p - mu0[k]) / sd0[k] - (Yv[s, k] - mu0[k]) / sd0[k]
                mse[t], nv_t[t] = (round(float(np.mean(d ** 2)), 5) if s.any() else None), int(s.sum())
            return {'mse': mse, 'n': nv_t}

        vt_hist = []  # per-target validation errors per epoch (when vt_on)

        def val_loss():  # always the default loss (MSE for reg), independent of --loss
            pv = predict(net, range(len(va)), ids_va, args.batch, pad, dev, **pkw)
            o = torch.tensor(np.array([pv[j] for j in range(len(va))]), dtype=torch.float32)
            y = torch.tensor(to_train(np.array([r[2] for r in va]), logk), dtype=torch.float32)
            m = torch.tensor(np.array([r[3] for r in va]), dtype=torch.float32)
            if args.task == 'reg':
                y = (y - torch.tensor(mu, dtype=torch.float32)) / torch.tensor(sd, dtype=torch.float32)
            if vt_on:
                vt_hist.append(val_by_target(o.numpy()))
            return float(loss_fn(o, y, m))

        t0 = time.time()
        best, best_state, bad, hist = float('inf'), None, 0, []
        best_ep = 0  # epoch of the kept weights
        out = loss = None
        torch.cuda.reset_peak_memory_stats() if dev == 'cuda' else None
        for ep in range(epochs):
            net.train()
            tot, n = 0.0, 0
            ids_ep = ids_tr
            if alt is not None:  # pick one variant per training sample for this epoch (0 = original)
                rng_aug = random.Random(f'aug-{tseed}-{ep}')
                pick = [rng_aug.randrange(len(a) + 1) for a in alt]
                ch = [j for j, k in enumerate(pick) if k]
                ids_ep = list(ids_tr)
                for j, e in zip(ch, enc([alt[j][pick[j] - 1] for j in ch])):
                    ids_ep[j] = e
                aug_stat['n_picked_variant'] += len(ch)
                aug_stat['n_picked'] += len(pick)
            if K > 1:  # rebuild the same mini-batches to compute the loss scales
                order = list(range(len(tr)))
                random.Random(tseed * 100 + ep).shuffle(order)
                mbs = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
                scale = accum_scales(args.task, mbs, mtr, K)
            for i, (b, *xs) in enumerate((chunk_batches if chunked else batches)(range(len(tr)), ids_ep, args.batch, pad, dev,
                                                                                 shuffle_seed=tseed * 100 + ep)):
                with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                    out = net(*xs)
                loss = loss_fn(out.float(), ytr[b].to(dev), mtr[b].to(dev), huber=args.loss == 'huber')
                if i % K == 0:
                    opt.zero_grad()
                if K > 1:
                    assert b == mbs[i]
                    (loss * scale[i]).backward()
                else:
                    loss.backward()
                if (i + 1) % K == 0 or i == n_mb - 1:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
                tot += float(loss) * len(b)
                n += len(b)
            vl = val_loss()
            hist.append({'epoch': ep + 1, 'train_loss': round(tot / n, 5), 'val_loss': round(vl, 5), 'sec': round(time.time() - t0, 1)})
            print(lab, hist[-1], flush=True)
            if vl < best - 1e-5:
                best, bad, best_ep = vl, 0, ep + 1
                trainable = {n for n, q in net.named_parameters() if q.requires_grad}  # copy trainable parameters only (frozen base with LoRA)
                best_state = {k: v.detach().to('cpu', copy=True) for k, v in net.state_dict().items() if k in trainable}
            else:
                bad += 1
                if bad >= args.patience:
                    break
        net.load_state_dict(best_state, strict=False)
        pt = predict(net, range(len(te)), ids_te, args.batch, pad, dev, **pkw)
        res = {'model': args.model, 'kind': args.kind, 'task': args.task, 'split': sname, 'lr': lr, 'batch': args.batch, 'max_len': args.max_len,
               'epochs_max': epochs, 'patience': args.patience, 'n_train': len(tr), 'n_val': len(va), 'n_test': len(te),
               'best_epoch': min(range(len(hist)), key=lambda i: hist[i]['val_loss']) + 1, 'history': hist,
               'train_sec': round(time.time() - t0, 1), 'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == 'cuda' else None,
               'by_ion': {}}
        if args.out_tag:  # record the tag and all option values
            res.update({'out_tag': args.out_tag, 'chunks': args.chunks, 'grad_accum': args.grad_accum, 'batch_effective': args.batch * args.grad_accum,
                        'aug': args.aug, 'aug_file': str(aug_path) if aug_path is not None else None, 'aug_file_sha1': aug_sha1,
                        'loss': args.loss or ('mse' if args.task == 'reg' else 'bce'), 'val_loss_fn': 'mse' if args.task == 'reg' else 'bce',
                        'llrd': args.llrd, 'head_dropout': args.head_dropout, 'warmup': args.warmup})
            if args.run_seed is not None:
                res['run_seed'] = args.run_seed
            if chunked:
                res['chunk_stats'] = seg_info
            if aug_stat is not None:
                res['aug_stats'] = aug_stat
        if extra is not None:
            res['extra_texts'] = {'file': str(extra_path), 'sha1': extra_sha1, 'n': len(extra)}
        if tnames != TARGETS:
            res['targets'] = tnames
        if args.target_transform != 'none':
            res['target_transform'] = args.target_transform
        if vt_on:  # epoch = kept epoch; n = validation samples that are not outliers
            res['val_by_target'] = {'epoch': best_ep, **vt_hist[best_ep - 1]}
        pred_rows = []
        for ion in tg.IONS:
            jj = [j for j, r in enumerate(te) if r[1] == ion]
            if not jj:
                continue
            if args.task == 'cls':
                y = np.array([te[j][2][0] for j in jj])
                p = 1 / (1 + np.exp(-np.array([pt[j][0] for j in jj])))
                res['by_ion'][ion] = {'cls': tg.cls_metrics(y, p) if len(set(y)) > 1 else {}}
                pred_rows += [(ion, 'cls', te[j][0], te[j][2][0], float(pv)) for j, pv in zip(jj, p)]
            else:
                res['by_ion'][ion] = {}
                ytr_ion = {k: [r[2][k] for r in tr if r[1] == ion and r[3][k] > 0] for k in range(len(tnames))}
                for k, t in enumerate(tnames):
                    kk = [j for j in jj if te[j][3][k] > 0]
                    if len(kk) < 3:
                        continue
                    y = np.array([te[j][2][k] for j in kk])
                    p = np.array([to_orig(pt[j][k] * sd[k] + mu[k], k, logk) for j in kk])  # original units
                    res['by_ion'][ion][t] = tg.reg_metrics(y, p, np.array(ytr_ion[k]))
                    pred_rows += [(ion, t, te[j][0], float(yy), float(pp)) for j, yy, pp in zip(kk, y, p)]
        if args.save_model:  # save the best-epoch weights; meta.json holds what is needed to reproduce the predictions
            sdir = Path(args.save_model) / sname
            sdir.mkdir(parents=True, exist_ok=True)
            net.enc.save_pretrained(str(sdir / 'encoder'))
            tok.save_pretrained(str(sdir / 'encoder'))
            torch.save(net.head.state_dict(), sdir / 'head.pt')
            meta = {'model': args.model, 'arch': arch, 'kind': args.kind, 'task': args.task, 'split': sname, 'targets': tnames,
                    'n_out': n_out, 'pool': 'cls' if arch == 'llmprop' else 'mean', 'max_len': args.max_len,
                    'head_dropout': args.head_dropout, 'best_epoch': best_ep, 'target_transform': args.target_transform,
                    'mu': [float(x) for x in mu] if args.task == 'reg' else None,
                    'sd': [float(x) for x in sd] if args.task == 'reg' else None,
                    'output': ('probability of being a cathode = 1 / (1 + exp(-output))' if args.task == 'cls' else
                               'original units = output × sd + mu (with target_transform = log_stab, the two stability targets are then converted back with 0.05 × (exp(y) − 1))'),
                    'check': {'text_ids': [r[0] for r in te[:2]], 'raw_outputs': [[float(x) for x in pt[j]] for j in range(min(2, len(te)))],
                              'device': dev, 'note': 'raw outputs for the first two test records (computed on cuda with bf16 automatic mixed precision; another device or precision can differ by about 1e-2)'}}
            json.dump(meta, open(sdir / 'meta.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            res['saved_model'] = str(sdir)
            print(lab, 'weights saved to', sdir, flush=True)
        if not args.limit:
            json.dump(res, open(out_dir / f'{tag}.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
            with open(out_dir / 'predictions' / f'{tag}.csv', 'w', encoding='utf-8-sig', newline='') as fo:
                w = csv.writer(fo)
                w.writerow(['ion', 'task', 'id', 'y_true', 'y_pred'])
                w.writerows(pred_rows)
        if not args.no_candidates and not args.limit:
            cids = list(T['candidates'])
            ids_c = enc([T['candidates'][k][1] for k in cids])
            pc = predict(net, range(len(cids)), ids_c, args.batch, pad, dev, **pkw)
            with open(out_dir / 'candidates' / f'{tag}.csv', 'w', encoding='utf-8', newline='') as fo:
                w = csv.writer(fo)
                if args.task == 'cls':
                    w.writerow(['id', 'p_cathode'])
                    w.writerows((k, round(float(1 / (1 + np.exp(-pc[j][0]))), 5)) for j, k in enumerate(cids))
                else:
                    w.writerow(['id'] + tnames)
                    w.writerows([k] + [round(float(to_orig(pc[j][i] * sd[i] + mu[i], i, logk)), 5) for i in range(len(tnames))]
                                for j, k in enumerate(cids))
        if extra is not None:  # score the --extra-texts materials like the candidates
            xids = list(extra)
            px = predict(net, range(len(xids)), enc([extra[k][1] for k in xids]), args.batch, pad, dev, **pkw)
            if args.task == 'cls':
                xrows = [['id', 'p_cathode']] + [[k, round(float(1 / (1 + np.exp(-px[j][0]))), 5)] for j, k in enumerate(xids)]
            else:
                xrows = [['id'] + tnames] + [[k] + [round(float(to_orig(px[j][i] * sd[i] + mu[i], i, logk)), 5) for i in range(len(tnames))]
                                             for j, k in enumerate(xids)]
            if args.limit:
                print(lab, f'extra materials scored: {len(xids)} (test run, nothing written); first two:', xrows[1:3], flush=True)
            else:
                with open(out_dir / 'extra' / f'{tag}.csv', 'w', encoding='utf-8', newline='') as fo:
                    csv.writer(fo).writerows(xrows)
        summ = {ion: ({'auc': round(v['cls'].get('roc_auc', float('nan')), 3)} if args.task == 'cls' else {t: round(m['r2'], 3) for t, m in v.items()})
                for ion, v in res['by_ion'].items()}
        print(lab, 'done', res['train_sec'], 's; best epoch', res['best_epoch'], summ, flush=True)
        if vt_on:
            print(lab, f'validation MSE per target (standardized, epoch {best_ep}):', res['val_by_target']['mse'], flush=True)
        # free this split's model before the next one (scheduler, last out / loss and the Net class still refer to it)
        del net, opt, sched, out, loss, best_state
        gc.collect()
        if dev == 'cuda':
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
