"""Embed texts with frozen language models (no training); the vectors feed cathodebert/training/train_gbdt.py.

Models (in $CATHODEBERT_LARGE/models):
  bert-base-cased, matscibert, batterybert-cased and other BERT models: up to 512 tokens.
  t5-small (encoder only), llmprop (encoder of the LLM-Prop volume model): 1,024 tokens by default.
  llmprop-bandgap, llmprop-directgap: encoders of the LLM-Prop band-gap models (not in "all").
  csllm (LLaMA3-8B + LoRA, 4-bit): 1,024 tokens, about 6 GB GPU memory; not in "all", must be named.
Texts: fields of data/texts/{group}.jsonl: card, robocrys, material_string, robocrys_short (no bond lengths or
  symmetry labels), robocrys_numtok (bond lengths and angles replaced by [NUM], [ANG], as in LLM-Prop).
Pooling: mean of the last hidden layer over non-padding tokens.
  csllm: the text is wrapped in its training prompt; truncation cuts only the text; the mean covers only the text,
  and the vector at the last prompt position (where CSLLM reads True/False) is saved to {group}_cls.npy.
  With --kind all, csllm embeds only material_string.
  llmprop: LLM-Prop preprocessing ([NUM], [ANG], leading [CLS]); the [CLS] vector is saved to {group}_cls.npy.
Long texts: truncated to max_len by default (count stored as n_truncated in meta); --long chunk reads the whole text in
  max_len chunks and averages all tokens.
Resumable: ids already embedded with unchanged text are skipped; results are saved after every block.

Usage:  python -I -X utf8 cathodebert/training/embed.py --model bert-base-cased --kind card --group positives
        python -I -X utf8 cathodebert/training/embed.py --model all --kind all --group all
        python -I -X utf8 cathodebert/training/embed.py --model csllm --kind material_string --group all
        python -I -X utf8 cathodebert/training/embed.py --report      (summary of existing results only)
Options: --max-len N, --long truncate|chunk, --dtype fp32|bf16, --limit N (first N texts, for testing),
         --emb-root DIR, --texts-dir DIR, --redo (recompute everything)
Output: $CATHODEBERT_LARGE/embeddings/{model}/{text}/{group}.npy (float16, one row per structure), {group}_ids.json,
        {group}_meta.json (settings, truncation, token lengths, speed, memory, text checksums); {group}_cls.npy for
        llmprop and csllm. Non-default settings add a suffix to the text folder, e.g. robocrys__chunk512, card__bf16.
        Summary table: results/phase3/embedding_summary.csv (or in --emb-root if changed).
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, csv, gc, hashlib, json, os, re, statistics, sys, time, warnings

os.environ.setdefault('RAYON_NUM_THREADS', '4')  # tokenizer threads
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('USE_TF', '0')  # do not load TensorFlow
os.environ.setdefault('USE_FLAX', '0')
warnings.filterwarnings('ignore')
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

NEW = config.ROOT
TEXTS = NEW / 'data/texts'
MODELS = config.MODELS
EMB = (config.LARGE / 'embeddings')
GROUPS = ['positives', 'negatives', 'candidates']
KINDS = ['card', 'robocrys', 'robocrys_short', 'robocrys_numtok', 'material_string']
CSLLM_PRE, CSLLM_POST = 'Input: Can this material structure be synthesized "', '"? \n Output:'  # CSLLM prompt
# arch: loader; max_len: default input length; limit: model maximum; batch_tokens: tokens per batch (halved on out-of-memory);
# block: texts per save
SPECS = {
    'bert-base-cased': dict(arch='bert', path='bert-base-cased', max_len=512, limit=512),
    'matscibert': dict(arch='bert', path='matscibert', max_len=512, limit=512),
    'batterybert-cased': dict(arch='bert', path='batterybert-cased', max_len=512, limit=512),
    't5-small': dict(arch='t5', path='t5-small', max_len=1024),
    'scibert': dict(arch='bert', path='scibert', max_len=512, limit=512),  # base model of MatSciBERT
    't5-v1_1-small': dict(arch='t5', path='t5-v1_1-small', max_len=1024),  # base model of LLM-Prop
    'qwen2.5-1.5b': dict(arch='qwen', path='qwen2.5-1.5b', max_len=512),  # used only for LoRA fine-tuning in finetune.py
    'batterybert-cased-mp': dict(arch='bert', path='batterybert-cased-mp', max_len=512, limit=512),  # intermediate training on MP materials (pretrain_mp.py)
    'matscibert-mp': dict(arch='bert', path='matscibert-mp', max_len=512, limit=512),  # same, from MatSciBERT
    'matscibert-mpsynth': dict(arch='bert', path='matscibert-mpsynth', max_len=512, limit=512),  # same three targets, trained on material strings
    'batterybert-cased-mp35k': dict(arch='bert', path='batterybert-cased-mp35k', max_len=512, limit=512),  # same, all 34,539 MP materials
    'batterybert-cased-mp35k-elec': dict(arch='bert', path='batterybert-cased-mp35k-elec', max_len=512, limit=512),  # previous model plus electrode data of Li, Zn, Y, Rb, Cs
    'batterybert-cased-mpall': dict(arch='bert', path='batterybert-cased-mpall', max_len=512, limit=512),  # MP materials containing any of ten ions (about 56,000)
    # other materials and battery BERT models compared as base models
    'matbert-base-cased': dict(arch='bert', path='matbert-base-cased', max_len=512, limit=512),          # MatBERT (MIT license)
    'matbert-base-uncased': dict(arch='bert', path='matbert-base-uncased', max_len=512, limit=512),
    'batteryscibert-cased': dict(arch='bert', path='batteryscibert-cased', max_len=512, limit=512),      # BatteryBERT variants (Apache-2.0): SciBERT further trained on battery papers
    'batteryonlybert-cased': dict(arch='bert', path='batteryonlybert-cased', max_len=512, limit=512),    # trained from scratch on battery papers
    'batterybert-uncased': dict(arch='bert', path='batterybert-uncased', max_len=512, limit=512),
    'batteryscibert-uncased': dict(arch='bert', path='batteryscibert-uncased', max_len=512, limit=512),
    'batteryonlybert-uncased': dict(arch='bert', path='batteryonlybert-uncased', max_len=512, limit=512),
    'materialsbert': dict(arch='bert', path='materialsbert', max_len=512, limit=512),                    # MaterialsBERT (GTRC license)
    'llmprop': dict(arch='llmprop', path='llmprop', ckpt='llmprop_volume_prediction_best_checkpoint.pt', max_len=1024),
    'llmprop-bandgap': dict(arch='llmprop', path='llmprop', ckpt='llmprop_band_gap_prediction_best_checkpoint.pt', max_len=1024),
    'llmprop-directgap': dict(arch='llmprop', path='llmprop', ckpt='llmprop_is_gap_direct_prediction_best_checkpoint.pt', max_len=1024),
    'csllm': dict(arch='csllm', path='csllm', max_len=1024, dtype='nf4', batch_tokens=4096, block=64),
}
SMALL = ['bert-base-cased', 'matscibert', 'batterybert-cased', 't5-small', 'llmprop']  # --model all
MAX_BATCH = 64


def llmprop_preprocess(text):
    """LLM-Prop preprocessing: bond lengths -> [NUM], bond angles -> [ANG], prepend [CLS] (no stopword removal)."""
    text = re.sub(r'\d+(\.\d+)?\s*Å', '[NUM] Å', text)
    text = re.sub(r'\d+(\.\d+)?\s*°', '[ANG] °', text)
    return '[CLS] ' + text


def sha1(t):
    return hashlib.sha1(t.encode('utf-8')).hexdigest()[:16]


def load_texts(texts_dir, group, field):
    """Read {group}.jsonl -> ({id: text}, missing ids). Partial lines are skipped; empty texts count as missing."""
    texts, empty = {}, set()
    for line in open(texts_dir / f'{group}.jsonl', encoding='utf-8'):
        try:
            d = json.loads(line)
        except Exception:
            continue
        t = d.get(field) or ''
        if t.strip():
            texts[d['id']] = t
            empty.discard(d['id'])
        elif d['id'] not in texts:
            empty.add(d['id'])
    return texts, sorted(empty)


def special_layout(tok):
    """Special tokens the tokenizer adds before and after a text (BERT: [CLS] ... [SEP]; T5: ... </s>; LLaMA3: <|begin_of_text|> ...)."""
    probe = 'Na Fe P O'
    a, b = tok(probe)['input_ids'], tok(probe, add_special_tokens=False)['input_ids']
    for k in range(len(a) - len(b) + 1):
        if a[k:k + len(b)] == b:
            return a[:k], a[k + len(b):]
    raise RuntimeError('cannot locate the special tokens added by the tokenizer')


def load_model(name, dev):
    """Return (tokenizer, forward function f(input_ids, attention_mask) -> last hidden layer, model)."""
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()
    sp = SPECS[name]
    p = MODELS / sp['path']
    if sp['arch'] == 'bert':
        from transformers import AutoModel
        tok = AutoTokenizer.from_pretrained(str(p))
        model = AutoModel.from_pretrained(str(p), add_pooling_layer=False).to(dev).eval()
        return tok, lambda i, m: model(input_ids=i, attention_mask=m).last_hidden_state, model
    if sp['arch'] == 't5':
        from transformers import T5EncoderModel
        tok = AutoTokenizer.from_pretrained(str(p))
        model = T5EncoderModel.from_pretrained(str(p)).to(dev).eval()
        return tok, lambda i, m: model(input_ids=i, attention_mask=m).last_hidden_state, model
    if sp['arch'] == 'llmprop':
        from transformers import T5Config, T5EncoderModel
        tok = AutoTokenizer.from_pretrained(str(p / 'tokenizer'))
        tok.add_tokens(['[CLS]', '[NUM]', '[ANG]'])
        sd = torch.load(p / 'checkpoints' / sp['ckpt'], map_location='cpu', weights_only=True)
        cfg = T5Config(vocab_size=sd['model.shared.weight'].shape[0], d_model=512, d_kv=64, d_ff=1024, num_layers=8, num_heads=6,
                       feed_forward_proj='gated-gelu')
        model = T5EncoderModel(cfg)
        missing, unexpected = model.load_state_dict({k[len('model.'):]: v for k, v in sd.items() if k.startswith('model.')}, strict=False)
        if missing or unexpected or len(tok) != cfg.vocab_size:
            raise RuntimeError(f'LLM-Prop weights do not match: missing {missing[:3]} unexpected {unexpected[:3]} vocabulary {len(tok)} vs {cfg.vocab_size}')
        del sd
        model = model.to(dev).eval()
        return tok, lambda i, m: model(input_ids=i, attention_mask=m).last_hidden_state, model
    if sp['arch'] == 'csllm':  # run up to the last hidden layer only (skip the output head)
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from peft import PeftModel
        tok = AutoTokenizer.from_pretrained(str(p / 'synthesis_llm_llama3'))
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        base = AutoModelForCausalLM.from_pretrained(str(p / 'llama3-8bf-hf'), quantization_config=q, device_map={'': 0}, torch_dtype=torch.bfloat16)
        model = PeftModel.from_pretrained(base, str(p / 'synthesis_llm_llama3')).eval()
        body = model.get_base_model().model  # LlamaModel with LoRA; output after the final RMSNorm
        return tok, lambda i, m: body(input_ids=i, attention_mask=m, use_cache=False).last_hidden_state, model
    raise ValueError(name)


def run_block(texts, tok, fwd, layout, max_len, long_mode, state, want_cls, cls_id, excl_prefix, dev, amp):
    """Embed a block of texts. Return (mean vectors, [CLS] vectors or None, token counts without special tokens,
    number of texts whose [CLS] is misplaced). excl_prefix (csllm): exclude prefix/suffix tokens from the mean; the
    second vector is taken at the last position when cls_id is None."""
    prefix, suffix = layout
    cap = max_len - len(prefix) - len(suffix)
    enc = tok(texts, add_special_tokens=False)['input_ids']
    pieces = []  # (text index, tokens, is first chunk)
    for i, ids in enumerate(enc):
        chunks = [ids[:cap]] if long_mode == 'truncate' or len(ids) <= cap else [ids[j:j + cap] for j in range(0, len(ids), cap)]
        for c, ch in enumerate(chunks):
            pieces.append((i, prefix + ch + suffix, c == 0))
    order = sorted(range(len(pieces)), key=lambda k: -len(pieces[k][1]))  # longest first, so out-of-memory shows up early
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    sums, counts, cls, cls_bad = None, np.zeros(len(texts)), None, 0
    pos = 0
    while pos < len(order):
        L = len(pieces[order[pos]][1])
        bs = max(1, min(MAX_BATCH, state['batch_tokens'] // L))
        idx = order[pos:pos + bs]
        ids_t = torch.full((len(idx), L), pad, dtype=torch.long)
        mask = torch.zeros((len(idx), L), dtype=torch.long)
        for r, k in enumerate(idx):
            seq = pieces[k][1]
            ids_t[r, :len(seq)] = torch.tensor(seq)
            mask[r, :len(seq)] = 1
        try:
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
                h = fwd(ids_t.to(dev), mask.to(dev)).float()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if state['batch_tokens'] <= L:
                raise
            state['batch_tokens'] //= 2
            print('  out of GPU memory, tokens per batch halved to', state['batch_tokens'], flush=True)
            continue
        m = mask.to(dev).float()
        if excl_prefix:
            m[:, :len(prefix)] = 0
            for r, k in enumerate(idx):
                n_seq = len(pieces[k][1])
                m[r, n_seq - len(suffix):n_seq] = 0
        s = (h * m.unsqueeze(-1)).sum(1).double().cpu().numpy()
        n = m.sum(1).cpu().numpy()
        if sums is None:
            sums = np.zeros((len(texts), h.shape[-1]))
            cls = np.zeros((len(texts), h.shape[-1])) if want_cls else None
        for r, k in enumerate(idx):
            owner, seq, first = pieces[k]
            sums[owner] += s[r]
            counts[owner] += n[r]
            if want_cls and first:
                if cls_id is None:  # csllm: last prompt position
                    cls[owner] = h[r, len(seq) - 1].double().cpu().numpy()
                else:
                    cls[owner] = h[r, len(prefix)].double().cpu().numpy()
                    cls_bad += int(seq[len(prefix)] != cls_id)
        pos += len(idx)
    return sums / counts[:, None], cls, [len(e) for e in enc], cls_bad


def variant_name(kind, model, max_len, long_mode, dtype):
    sp = SPECS[model]
    parts = []
    if long_mode == 'chunk':
        parts.append(f'chunk{max_len}')
    elif max_len != sp['max_len']:
        parts.append(f'trunc{max_len}')
    if dtype != sp.get('dtype', 'fp32'):
        parts.append(dtype)
    return kind + ('__' + '_'.join(parts) if parts else '')


def _save_npy(path, arr):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.save(f, arr)
    os.replace(tmp, path)


def _save_json(path, obj, indent=None):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)
    os.replace(tmp, path)


def token_stats(lens, total_extra, cap):
    v = sorted(x + total_extra for x in lens)
    return {'median': statistics.median(v), 'p95': v[min(len(v) - 1, int(0.95 * len(v)))], 'max': v[-1],
            'n_truncated': sum(1 for x in lens if x > cap)} if v else {}


def embed_one(name, kind, group, args, tok, fwd, dev):
    sp = SPECS[name]
    max_len = args.max_len or sp['max_len']
    if max_len > sp.get('limit', 10 ** 9):
        raise SystemExit(f'{name} reads at most {sp["limit"]} tokens')
    dtype = sp.get('dtype', 'fp32') if sp['arch'] == 'csllm' else (args.dtype or 'fp32')
    var = variant_name(kind, name, max_len, args.long, dtype)
    out = args.emb_root / name / var
    f_x, f_cls, f_ids, f_meta = out / f'{group}.npy', out / f'{group}_cls.npy', out / f'{group}_ids.json', out / f'{group}_meta.json'
    want_cls = sp['arch'] in ('llmprop', 'csllm')
    texts, empty = load_texts(args.texts_dir, group, kind)
    layout = special_layout(tok)
    if sp['arch'] == 'csllm':  # prompt halves are fixed prefix/suffix; truncation cuts only the text
        layout = (layout[0] + tok(CSLLM_PRE, add_special_tokens=False)['input_ids'],
                  tok(CSLLM_POST, add_special_tokens=False)['input_ids'] + layout[1])
    settings = {'model': name, 'model_dir': str(MODELS / sp['path']), 'checkpoint': sp.get('ckpt'), 'text_field': kind, 'variant': var,
                'group': group, 'max_len': max_len, 'long': args.long, 'dtype': dtype,
                'preprocess': {'llmprop': 'LLM-Prop (t03): [NUM]/[ANG]/[CLS]', 'csllm': 'CSLLM prompt: ' + CSLLM_PRE + '<text>' + CSLLM_POST}.get(sp['arch'], 'none'),
                'pooling': 'mean of last hidden layer over non-padding tokens' + (' of the text only (excluding BOS and prompt words)' if sp['arch'] == 'csllm' else ''),
                'extra': {'llmprop': '[CLS]-position vector in *_cls.npy', 'csllm': 'last prompt position vector (where CSLLM reads True/False) in *_cls.npy'}.get(sp['arch'])}
    ids, X, C, shas, ntok, n_old, last_run, cls_bad0 = [], None, None, {}, {}, 0, {}, 0
    if f_meta.exists() and f_x.exists() and not args.redo:
        meta = json.load(open(f_meta, encoding='utf-8'))
        if meta['settings'] != settings:
            raise SystemExit(f'{out} has results with different settings; use --redo, or --emb-root to write elsewhere')
        ids0 = json.load(open(f_ids, encoding='utf-8'))
        X0 = np.load(f_x)
        C0 = np.load(f_cls) if want_cls else None
        if len(ids0) == len(X0) and (C0 is None or len(C0) == len(X0)):
            keep = [i for i, k in enumerate(ids0) if k in texts and meta['text_sha1'].get(k) == sha1(texts[k])]
            ids = [ids0[i] for i in keep]
            X = X0[keep]
            C = C0[keep] if want_cls else None
            shas = {k: meta['text_sha1'][k] for k in ids}
            ntok = {k: meta['n_tokens'][k] for k in ids}
            n_old, last_run, cls_bad0 = len(ids0), meta['last_run'], meta.get('cls_token_not_at_start', 0)
        else:
            print('  previous output incomplete, recomputing', flush=True)
    done = set(ids)
    todo = [k for k in texts if k not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f'{name} | {var} | {group}: texts {len(texts)}, missing {len(empty)}, done {len(done)}, to compute {len(todo)}', flush=True)
    cap = max_len - len(layout[0]) - len(layout[1])

    def write(cls_bad):  # save vectors, ids and meta (atomic write via temporary file)
        meta = {'settings': settings, 'n_rows': len(ids), 'dim': int(X.shape[1]), 'n_texts_in_file': len(texts) + len(empty),
                'n_missing_text': len(empty), 'missing_text_ids': empty,
                'tokens_with_special': token_stats([ntok[k] for k in ids], len(layout[0]) + len(layout[1]), cap),
                'n_nonfinite': int((~np.isfinite(X)).any(1).sum()), 'last_run': last_run}
        meta['frac_truncated'] = round(meta['tokens_with_special']['n_truncated'] / len(ids), 4)
        meta['n_truncated_meaning'] = ('number of segments longer than max_len: the rest is cut off' if args.long == 'truncate' else 'number of segments longer than max_len: read in several chunks (nothing cut off)')
        if want_cls and sp['arch'] == 'llmprop':
            meta['cls_token_not_at_start'] = cls_bad
        meta['text_sha1'], meta['n_tokens'] = shas, ntok
        _save_npy(f_x, X)
        if want_cls:
            _save_npy(f_cls, C)
        _save_json(f_ids, ids)
        _save_json(f_meta, meta, indent=1)
        return meta

    if not todo:
        if X is not None and len(ids) < n_old:  # some texts became empty or were removed: drop their rows
            write(cls_bad0)
        return
    out.mkdir(parents=True, exist_ok=True)
    prep = llmprop_preprocess if sp['arch'] == 'llmprop' else (lambda t: t)
    cls_id = tok.convert_tokens_to_ids('[CLS]') if sp['arch'] == 'llmprop' else None
    state = {'batch_tokens': args.batch_tokens or sp.get('batch_tokens', 16384)}
    block = sp.get('block', 512)
    torch.cuda.reset_peak_memory_stats()
    t0, cls_bad = time.time(), cls_bad0
    for b0 in range(0, len(todo), block):
        bid = todo[b0:b0 + block]
        mean, cls, lens, bad = run_block([prep(texts[k]) for k in bid], tok, fwd, layout, max_len, args.long, state, want_cls, cls_id,
                                         sp['arch'] == 'csllm', dev, dtype == 'bf16')
        cls_bad += bad
        mean = mean.astype(np.float16)
        X = mean if X is None else np.vstack([X, mean])
        if want_cls:
            cls = cls.astype(np.float16)
            C = cls if C is None else np.vstack([C, cls])
        for k, n in zip(bid, lens):
            ids.append(k)
            shas[k] = sha1(texts[k])
            ntok[k] = n
        sec = time.time() - t0
        last_run = {'n_new': b0 + len(bid), 'seconds': round(sec, 1), 'texts_per_sec': round((b0 + len(bid)) / sec, 2),
                    'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2), 'batch_tokens': state['batch_tokens'],
                    'gpu': torch.cuda.get_device_name(0), 'date': time.strftime('%Y-%m-%d %H:%M')}
        meta = write(cls_bad)
        print(f'  {len(ids)} rows; this run {b0 + len(bid)}/{len(todo)}, {sec:.0f} s, {(b0 + len(bid)) / sec:.1f} texts/s, '
              f'{"truncated" if args.long == "truncate" else "chunked"} {meta["tokens_with_special"]["n_truncated"]}, peak GPU memory {meta["last_run"]["peak_gpu_gb"]} GB', flush=True)


def report(emb_root):
    rows = []
    for f in sorted(emb_root.glob('*/*/*_meta.json')):
        m = json.load(open(f, encoding='utf-8'))
        if 'last_run' not in m or 'model' not in m['settings']:  # skip folders not written by this script
            continue
        s, t, r = m['settings'], m['tokens_with_special'], m['last_run']
        rows.append({'model': s['model'], 'variant': s['variant'], 'group': s['group'], 'n_rows': m['n_rows'], 'dim': m['dim'],
                     'n_missing_text': m['n_missing_text'], 'max_len': s['max_len'], 'long': s['long'], 'n_truncated': t['n_truncated'],
                     'frac_truncated': m['frac_truncated'], 'tokens_median': t['median'], 'tokens_p95': t['p95'], 'tokens_max': t['max'],
                     'last_texts_per_sec': r['texts_per_sec'], 'last_peak_gpu_gb': r['peak_gpu_gb']})
    if not rows:
        print('no results yet')
        return
    out = NEW / 'results/phase3/embedding_summary.csv' if emb_root == EMB else emb_root / 'embedding_summary.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8-sig', newline='') as fo:
        w = csv.DictWriter(fo, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print('written', out)


def main():
    ap = argparse.ArgumentParser(description='Embed texts with frozen language models')
    ap.add_argument('--model', default='all', help='model names, comma-separated; all = ' + ','.join(SMALL))
    ap.add_argument('--kind', default='all', help='card / robocrys / robocrys_short / robocrys_numtok / material_string, comma-separated; all = all five (csllm: material_string only)')
    ap.add_argument('--group', default='all', help='positives / negatives / candidates, comma-separated; all = groups that exist')
    ap.add_argument('--max-len', type=int, default=None, help='input length (default: 512 for BERT models, 1024 otherwise)')
    ap.add_argument('--long', choices=['truncate', 'chunk'], default='truncate', help='long texts: truncate (default) or read in chunks and average')
    ap.add_argument('--dtype', choices=['fp32', 'bf16'], default=None, help='precision for small models (default fp32)')
    ap.add_argument('--batch-tokens', type=int, default=None, help='tokens per batch (default 16384, csllm 4096)')
    ap.add_argument('--limit', type=int, default=0, help='only the first N texts per group (testing)')
    ap.add_argument('--emb-root', type=Path, default=EMB)
    ap.add_argument('--texts-dir', type=Path, default=TEXTS)
    ap.add_argument('--redo', action='store_true', help='recompute everything instead of resuming')
    ap.add_argument('--report', action='store_true', help='only summarise existing results')
    args = ap.parse_args()
    if args.report:
        report(args.emb_root)
        return
    torch.set_num_threads(4)
    models = SMALL if args.model == 'all' else args.model.split(',')
    kinds = KINDS if args.kind == 'all' else args.kind.split(',')
    groups = GROUPS if args.group == 'all' else args.group.split(',')
    for g in list(groups):
        if not (args.texts_dir / f'{g}.jsonl').exists():
            print(f'{g}.jsonl not found, skipped', flush=True)
            groups.remove(g)
    dev = 'cuda'
    for name in models:
        t = time.time()
        tok, fwd, model = load_model(name, dev)
        print(f'== {name} loaded in {time.time() - t:.0f} s, weights use {torch.cuda.memory_allocated() / 1e9:.2f} GB GPU memory', flush=True)
        w = torch.tensor([tok('Na Fe P O')['input_ids']], device=dev)
        with torch.no_grad():  # warm-up so timing excludes CUDA start-up
            fwd(w, torch.ones_like(w))
        for kind in (['material_string'] if name == 'csllm' and args.kind == 'all' else kinds):
            for g in groups:
                embed_one(name, kind, g, args, tok, fwd, dev)
        del model, fwd, tok
        gc.collect()
        torch.cuda.empty_cache()
    report(args.emb_root)


if __name__ == '__main__':
    main()
