"""Intermediate-task training: train a language model on many Materials Project materials before battery fine-tuning.

Data: $CATHODEBERT_LARGE/mp_pretrain/cards.jsonl (materials from data_prep/mp_pretrain_data.py, structure description
cards from text_gen/mp_pretrain_cards.py, written the same way as the battery cards).
Targets: energy above hull (eV/atom), formation energy (eV/atom) and band gap (eV), predicted together. Energy above
hull is strongly skewed and is transformed to ln(1 + E / 0.05); each target is then standardized with the training
mean and standard deviation; loss is Huber (delta = 1).
Split: grouped by reduced formula; 5% of formulas (seed 42) for validation.
Model: finetune.py build_model (language model + mean pooling + linear head); default batterybert-cased.
Training: AdamW (weight decay 0.01), 6% linear warm-up then linear decay, gradient clipping 1.0, bf16 on GPU.
The epoch with the lowest validation loss is saved in Hugging Face format to $CATHODEBERT_LARGE/models/{model}-mp/,
with pretrain_mp_info.json and pretrain_head.pt; finetune.py --model {model}-mp then starts from these weights.
Waits until card generation is finished (cards_progress.json), unless --no-wait, --limit or --max-steps is given.

Usage:  python -I -X utf8 cathodebert/training/pretrain_mp.py --model batterybert-cased [options]
  --epochs 2  --batch 16  --lr 5e-5  --max-len 512  --device cuda|cpu  --threads 4 (CPU threads)
  --limit N        use only the first N rows (test run)
  --max-steps N    stop after N training steps (test run)
  --out DIR        output folder (default models/{model}-mp)
  --data-dir DIR   folder with cards.jsonl and cards_progress.json (default $CATHODEBERT_LARGE/mp_pretrain)
  --no-wait        do not wait for card generation
Output: model folder as above; a copy of pretrain_mp_info.json in results/pretrain_mp/{model or --out name}.json
"""
import sys, pathlib  # noqa: E401
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))   # cathodebert/
import config  # noqa: E402  repository paths (CATHODEBERT_ROOT, ...) and the sibling folders on sys.path
import argparse, json, math, os, random, shutil, sys, time, warnings
from pathlib import Path

warnings.filterwarnings('ignore')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('TRANSFORMERS_NO_TF', '1')
NEW = config.ROOT
config.setup_path()
import numpy as np  # noqa: E402
import torch  # noqa: E402
import finetune as F  # noqa: E402
import embed as E  # noqa: E402
from transformers.utils import logging as hf_logging  # noqa: E402

hf_logging.set_verbosity_error()  # token counting below is deliberately untruncated

DATA = (config.LARGE / 'mp_pretrain/cards.jsonl')
RES = NEW / 'results/pretrain_mp'
TARGETS = ['energy_above_hull', 'formation_energy_per_atom', 'band_gap']
EHULL_SCALE = 0.05  # ln(1 + E / 0.05)


def to_train(v):
    """Original units -> training scale (only energy above hull is transformed)."""
    v = np.array(v, dtype=float)
    v[..., 0] = np.log1p(np.clip(v[..., 0], 0, None) / EHULL_SCALE)
    return v


def from_train(v):
    v = np.array(v, dtype=float)
    v[..., 0] = np.expm1(v[..., 0]) * EHULL_SCALE
    return v


def wait_cards(max_hours=8):
    """Wait until cards_progress.json reports finished; exit if it has not been updated for 15 minutes."""
    prog = DATA.parent / 'cards_progress.json'
    t0 = time.time()
    while prog.exists():
        try:
            p = json.load(open(prog, encoding='utf-8'))
        except Exception:
            time.sleep(5)
            continue
        if p.get('finished'):
            return
        if time.time() - prog.stat().st_mtime > 900:
            sys.exit(f'card generation not finished ({prog} not updated for 15 minutes); resume text_gen/mp_pretrain_cards.py or add --no-wait to use existing cards')
        if time.time() - t0 > max_hours * 3600:
            sys.exit('timed out waiting for card generation')
        print(time.strftime('%m-%d %H:%M'), f'cards still being generated ({p.get("done_before_this_run", 0) + p.get("done_this_run", 0)}/{p.get("total")}), '
              f'expected to finish {p.get("eta")}; waiting', flush=True)
        time.sleep(300)


def load_rows(limit):
    """cards.jsonl -> [(id, card, reduced formula, three values)]; skips partial lines, empty cards and missing values."""
    from pymatgen.core import Composition
    rows = []
    for line in open(DATA, encoding='utf-8'):
        try:
            d = json.loads(line)
        except Exception:
            continue
        if not (d.get('card') or '').strip() or any(d.get(t) is None for t in TARGETS):
            continue
        rows.append((d['id'], d['card'], Composition(d['formula']).reduced_formula, [float(d[t]) for t in TARGETS]))
        if limit and len(rows) >= limit:
            break
    return rows


def split(rows, frac=0.05, seed=42):
    """Group by reduced formula; a shuffled fraction frac of formulas goes to validation."""
    forms = sorted({r[2] for r in rows})
    random.Random(seed).shuffle(forms)
    nv = max(1, round(len(forms) * frac))
    val_forms = set(forms[:nv])
    tr = [r for r in rows if r[2] not in val_forms]
    va = [r for r in rows if r[2] in val_forms]
    return tr, va, len(forms), nv


def metrics(y, p):
    """MAE, RMSE and R² in original units."""
    out = {}
    for k, t in enumerate(TARGETS):
        e = p[:, k] - y[:, k]
        ss = ((y[:, k] - y[:, k].mean()) ** 2).sum()
        out[t] = {'mae': round(float(np.abs(e).mean()), 4), 'rmse': round(float(np.sqrt((e ** 2).mean())), 4),
                  'r2': round(float(1 - (e ** 2).sum() / ss), 4) if ss > 0 else None}
    return out


def save(net, tok, out, info, head_state):
    out.mkdir(parents=True, exist_ok=True)
    net.enc.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    torch.save(head_state, out / 'pretrain_head.pt')
    json.dump(info, open(out / 'pretrain_mp_info.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)


def main():
    global DATA  # used by wait_cards and load_rows; replaced by --data-dir
    if hasattr(sys.stdout, 'reconfigure'):  # avoid crashes on consoles that cannot print some characters
        sys.stdout.reconfigure(errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='batterybert-cased')
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-5)
    ap.add_argument('--max-len', type=int, default=512)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=200)
    ap.add_argument('--out', type=config.path_arg, default=None)
    ap.add_argument('--no-wait', action='store_true', help='do not wait for card generation; use the existing cards')
    ap.add_argument('--data-dir', type=config.path_arg, default=DATA.parent, help='folder with cards.jsonl and cards_progress.json (default mp_pretrain)')
    args = ap.parse_args()
    DATA = args.data_dir / 'cards.jsonl'
    if not DATA.exists():
        sys.exit(f'not found: {DATA}')
    dev = args.device
    arch = E.SPECS[args.model]['arch']
    if arch not in ('bert', 't5'):
        sys.exit(f'{args.model} ({arch}) is not supported: the saved model must load in finetune.py as bert or t5')
    if dev == 'cpu':
        torch.set_num_threads(args.threads)
    out = args.out or (E.MODELS / f'{args.model}-mp')
    trial = bool(args.limit or args.max_steps)
    if not (trial or args.no_wait):
        wait_cards()
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    rows = load_rows(args.limit)
    tr, va, n_forms, n_val_forms = split(rows)
    Ytr, Yva = to_train([r[3] for r in tr]), to_train([r[3] for r in va])
    mu, sd = Ytr.mean(0), Ytr.std(0)
    print(f'data {len(rows)} rows ({n_forms} formulas): train {len(tr)}, validation {len(va)} ({n_val_forms} formulas)', flush=True)

    tok, net, prep, _ = F.build_model(args.model, len(TARGETS), dev)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    t0 = time.time()
    ids_tr = F.encode(tok, prep, [r[1] for r in tr], args.max_len)
    ids_va = F.encode(tok, prep, [r[1] for r in va], args.max_len)
    full = tok([prep(r[1]) for r in tr[:2000]], truncation=False)['input_ids']  # first 2000 cards: how many get truncated
    lens = sorted(len(x) for x in full)
    tok_stats = {'sample': len(lens), 'median': lens[len(lens) // 2], 'p95': lens[int(0.95 * (len(lens) - 1))], 'max': lens[-1],
                 'frac_over_max_len': round(sum(x > args.max_len for x in lens) / len(lens), 4)}
    print('tokenized', round(time.time() - t0), 's; token counts', tok_stats, flush=True)

    ytr = torch.tensor((Ytr - mu) / sd, dtype=torch.float32)
    steps_ep = math.ceil(len(tr) / args.batch)
    steps = args.epochs * steps_ep
    if args.max_steps:
        steps = min(steps, args.max_steps)
    warm = max(1, int(0.06 * steps))
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    huber = torch.nn.HuberLoss(delta=1.0)

    def evaluate():
        pv = F.predict(net, range(len(va)), ids_va, args.batch, pad, dev)
        o = np.array([pv[j] for j in range(len(va))])
        vl = float(huber(torch.tensor(o), torch.tensor((Yva - mu) / sd, dtype=torch.float32)))
        p = from_train(o * sd + mu)
        return vl, metrics(np.array([r[3] for r in va]), p)

    base = metrics(np.array([r[3] for r in va]), np.tile(np.array([r[3] for r in tr]).mean(0), (len(va), 1)))  # baseline: always predict the training mean
    info = {'model': args.model, 'base_dir': str(E.MODELS / E.SPECS[args.model]['path']), 'saved_to': str(out), 'trial': trial,
            'data': str(DATA), 'n_rows': len(rows), 'n_train': len(tr), 'n_val': len(va), 'n_formulas': n_forms, 'n_val_formulas': n_val_forms,
            'split': 'grouped by reduced formula, random.Random(42) shuffle, 5% of formulas → validation',
            'targets': TARGETS, 'transform': f'energy_above_hull → ln(1 + E / {EHULL_SCALE}); others unchanged; then standardized with train mean / std',
            'mean': [round(float(x), 6) for x in mu], 'std': [round(float(x), 6) for x in sd], 'loss': 'Huber(delta=1) on standardized targets',
            'epochs': args.epochs, 'max_steps': args.max_steps, 'steps_planned': steps, 'batch': args.batch, 'lr': args.lr,
            'weight_decay': 0.01, 'warmup_frac': 0.06, 'max_len': args.max_len, 'device': dev, 'bf16_autocast': dev == 'cuda',
            'tokens': tok_stats, 'val_predict_train_mean': base, 'history': [], 'date': time.strftime('%Y-%m-%d %H:%M'),
            'status': 'training (until the first save, the weights in this folder are from the previous run)'}
    out.mkdir(parents=True, exist_ok=True)
    json.dump(info, open(out / 'pretrain_mp_info.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    best, step, t0 = float('inf'), 0, time.time()
    torch.cuda.reset_peak_memory_stats() if dev == 'cuda' else None
    for ep in range(args.epochs):
        net.train()
        tot, n = 0.0, 0
        for b, x, m in F.batches(range(len(tr)), ids_tr, args.batch, pad, dev, shuffle_seed=seed * 100 + ep):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == 'cuda'):
                o = net(x, m)
            loss = huber(o.float(), ytr[b].to(dev))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += float(loss) * len(b)
            n += len(b)
            step += 1
            if args.log_every and step % args.log_every == 0:
                el = time.time() - t0
                print(f'  epoch {ep + 1} step {step}/{steps}, training loss {tot / n:.4f}, {el:.0f} s, about {el / step * (steps - step) / 60:.1f} min left', flush=True)
            if step >= steps:
                break
        vl, vm = evaluate()
        rec = {'epoch': ep + 1, 'steps': step, 'train_loss': round(tot / max(n, 1), 5), 'val_loss': round(vl, 5), 'val': vm, 'sec': round(time.time() - t0, 1)}
        info['history'].append(rec)
        print(f'epoch {ep + 1}: training loss {rec["train_loss"]}, validation loss {rec["val_loss"]}, '
              + '; '.join(f'{t} MAE {v["mae"]} R2 {v["r2"]}' for t, v in vm.items()) + f', {rec["sec"]} s', flush=True)
        if vl < best:
            best = vl
            info.update({'best_epoch': ep + 1, 'best_val_loss': round(vl, 5), 'best_val': vm,
                         'peak_gpu_gb': round(torch.cuda.max_memory_allocated() / 1e9, 2) if dev == 'cuda' else None,
                         'train_sec': round(time.time() - t0, 1)})
            save(net, tok, out, info, {'head': {k: v.detach().cpu() for k, v in net.head.state_dict().items()}, 'mean': mu, 'std': sd,
                                       'targets': TARGETS, 'ehull_scale': EHULL_SCALE})
            print('  saved to', out, flush=True)
        else:  # not the best epoch: update the record only
            json.dump(info, open(out / 'pretrain_mp_info.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
        if step >= steps:
            break
    info['total_sec'] = round(time.time() - t0, 1)
    info['status'] = 'done (trial run)' if trial else 'done'
    json.dump(info, open(out / 'pretrain_mp_info.json', 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    if not trial:
        RES.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / 'pretrain_mp_info.json', RES / f'{out.name if args.out else args.model}.json')
    print('done: best epoch', info.get('best_epoch'), 'validation loss', info.get('best_val_loss'), 'time', info['total_sec'], 's', flush=True)


if __name__ == '__main__':
    main()
