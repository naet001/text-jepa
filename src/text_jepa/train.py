"""Training CLI (notebook §9–§12).

Examples::

    # fast end-to-end smoke run on the built-in sample text (CPU, ~seconds)
    python -m text_jepa.train --preset smoke

    # WikiText-103 (files in --data-dir, or the built-in fallback without)
    python -m text_jepa.train --preset wikitext --data-dir /path/to/wikitext-103

    # FineWeb-Edu snapshot (scripts/build_snapshot.py), resumable, 3h budget
    python -m text_jepa.train --preset fineweb --data-dir /path/to/fineweb_edu_snapshot

AdamW over context encoder + predictor only (target encoder is EMA-only),
linear warmup -> cosine decay, gradient clipping, fp16 autocast on CUDA.
"""

import argparse
import json
import math
import random
import time
from dataclasses import replace
from pathlib import Path

import torch

from .checkpoint import save_checkpoint, save_training_checkpoint, load_training_raw
from .config import PRESETS
from .data import (build_sequences, ensure_val_test, find_snapshot_dir,
                   load_documents, load_parquet_snapshot)
from .diagnostics import is_collapsed, representation_diagnostics
from .loss import compute_loss, ema_momentum_at
from .masking import batch_to_device, make_batch
from .model import TextJEPA
from .tokenizer import train_bpe_tokenizer, train_word_tokenizer


def resolve_device(req=None):
    if req:
        return torch.device(req)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def benchmark_and_set_steps(model, train_data, cfg, device, tokenizer):
    """Measure sec/step on real batches, then size max_steps to fill the
    time budget (FineWeb notebook). Mutates ``cfg``; returns sec/step."""
    model.context_encoder.train()
    model.predictor.train()
    rng_b = random.Random(0)
    g_b = torch.Generator(device="cpu").manual_seed(0)
    n_b = 3
    t0 = time.time()
    for _ in range(n_b):
        idx = torch.randint(0, len(train_data), (min(cfg.batch_size, len(train_data)),), generator=g_b)
        batch = batch_to_device(make_batch(torch.as_tensor(train_data[idx]), rng_b, cfg, tokenizer.pad_id), device)
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" \
            else torch.autocast(device_type="cpu", enabled=False)
        with ctx:
            loss_b, _ = compute_loss(model, batch, cfg)
        loss_b.backward()
        model.zero_grad(set_to_none=True)
    sec = (time.time() - t0) / n_b
    cfg.max_steps = max(200, min(40000, int(cfg.time_budget_seconds // max(sec, 1e-9))))
    cfg.warmup_steps = min(200, max(10, cfg.max_steps // 50))
    print(f"[benchmark] {sec:.2f}s/step -> max_steps={cfg.max_steps} "
          f"(~{cfg.max_steps * cfg.batch_size * cfg.seq_len / 1e6:.0f}M tokens seen) for a "
          f"{cfg.time_budget_seconds / 3600:.1f}h budget")
    return sec


def train_model(model, train_data, val_data, cfg, device, tokenizer, out_dir=None):
    """The training loop. Returns ``(model, history, diag_history)``."""
    out_dir = Path(out_dir) if out_dir else Path(".")
    params = [p for p in list(model.context_encoder.parameters()) + list(model.predictor.parameters())
              if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))

    def lr_at(step):
        if step < cfg.warmup_steps:
            return (step + 1) / max(1, cfg.warmup_steps)
        t = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * cos

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    start_step = 0
    resume_path = out_dir / "training_checkpoint_latest.pt"
    if cfg.resume_from_checkpoint and cfg.checkpoint_every and resume_path.exists():
        try:
            r = load_training_raw(resume_path, device=device)
            if int(r.get("step", -1)) < cfg.max_steps:
                model.context_encoder.load_state_dict(r["context_encoder"])
                model.target_encoder.load_state_dict(r["target_encoder"])
                model.predictor.load_state_dict(r["predictor"])
                opt.load_state_dict(r["optimizer"])
                sched.load_state_dict(r["scheduler"])
                start_step = int(r["step"]) + 1
                print(f"resumed from checkpoint step {r['step']} -> continuing at {start_step}")
            del r
        except Exception as e:
            print(f"resume failed ({e}); starting fresh")

    rng = random.Random(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    train_start = time.time()
    history, diag_history = [], []
    model.context_encoder.train()
    model.predictor.train()
    model.target_encoder.eval()
    for step in range(start_step, cfg.max_steps):
        idx = torch.randint(0, len(train_data), (cfg.batch_size,), generator=g)
        batch = batch_to_device(
            make_batch(torch.as_tensor(train_data[idx]), rng, cfg, tokenizer.pad_id), device)
        ctx = torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" \
            else torch.autocast(device_type="cpu", enabled=False)
        with ctx:
            loss, parts = compute_loss(model, batch, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()
        sched.step()
        model.ema_update(ema_momentum_at(step, cfg.max_steps, cfg))
        if cfg.checkpoint_every and (step + 1) % cfg.checkpoint_every == 0:
            save_training_checkpoint(resume_path, model, tokenizer, cfg, opt, sched, step)
        if cfg.time_budget_seconds and step % 20 == 0 and (time.time() - train_start) > cfg.time_budget_seconds:
            print(f"time budget ({cfg.time_budget_seconds}s) reached at step {step}; stopping "
                  "(resume from checkpoint to continue)")
            break
        if step % cfg.log_every == 0 or step == cfg.max_steps - 1:
            history.append({"step": step, **parts})
            print(f"step {step:4d}/{cfg.max_steps} lr={sched.get_last_lr()[0]:.2e} "
                  + " ".join(f"{k}={v:.4f}" for k, v in parts.items()))
        if (step + 1) % cfg.diag_every == 0 or step == cfg.max_steps - 1:
            d = representation_diagnostics(model, val_data, device=device)
            diag_history.append({"step": step, **d})
            warn = "  <-- COLLAPSE WARNING" if is_collapsed(d) else ""
            print(f"  [diag @{step}] " + " ".join(f"{k}={v:.3f}" for k, v in d.items()) + warn)
    return model, history, diag_history


def prepare_data(cfg, args, device):
    """Returns (tokenizer, train_data, val_data, test_data, source_name)."""
    snapshot = find_snapshot_dir(args.data_dir)
    if snapshot is not None:
        print(f"source: FineWeb-Edu snapshot at {snapshot}")
        tokenizer, train_data, val_data, test_data = load_parquet_snapshot(
            cfg, snapshot, args.tokenizer, args.out_dir)
        return tokenizer, train_data, val_data, test_data, f"FineWeb-Edu snapshot at {snapshot}"

    train_docs, val_docs, test_docs, source, _ = load_documents(cfg, args.data_dir)
    train_docs, val_docs, test_docs = ensure_val_test(train_docs, val_docs, test_docs)
    print(f"source: {source}")
    print(f"documents: train={len(train_docs)} val={len(val_docs)} test={len(test_docs)}")
    print(f"train chars (capped): {sum(len(d) for d in train_docs):,}")

    tokenizer = None
    if args.tokenizer == "bpe":
        try:
            tokenizer = train_bpe_tokenizer(iter(train_docs), cfg.vocab_size)
            print("tokenizer: ByteLevel BPE trained")
        except Exception as e:
            print(f"BPE training unavailable ({e}); falling back to word-level tokenizer")
    if tokenizer is None:
        tokenizer = train_word_tokenizer(train_docs, cfg.vocab_size, cfg.min_freq)

    train_data = build_sequences(train_docs, tokenizer, cfg.seq_len)
    val_data = build_sequences(val_docs, tokenizer, cfg.seq_len)
    test_data = build_sequences(test_docs, tokenizer, cfg.seq_len)
    return tokenizer, train_data, val_data, test_data, source


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train Text JEPA")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="wikitext")
    ap.add_argument("--data-dir", default=None,
                    help="WikiText-103 dir, text corpus dir, or FineWeb snapshot dir "
                         "(default: built-in sample text)")
    ap.add_argument("--tokenizer", choices=["word", "bpe"], default=None,
                    help="default: bpe for the fineweb preset, word otherwise")
    ap.add_argument("--out-dir", default="models", help="where checkpoints/tokenized data go")
    ap.add_argument("--checkpoint", default=None, help="final checkpoint path (default: <out-dir>/text_jepa_checkpoint.pt)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--time-budget-seconds", type=int, default=None)
    ap.add_argument("--fit-steps-to-budget", action="store_true",
                    help="(fineweb) time one step, then set max_steps to fill the time budget")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args(argv)

    cfg = PRESETS[args.preset]()
    if args.tokenizer is None:
        args.tokenizer = cfg.tokenizer
    overrides = {}
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.time_budget_seconds is not None:
        overrides["time_budget_seconds"] = args.time_budget_seconds
    if args.no_resume:
        overrides["resume_from_checkpoint"] = False
    if overrides:
        cfg = replace(cfg, **overrides)

    device = resolve_device(args.device)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    print(f"device={device}  torch={torch.__version__}  out_dir={out_dir}")
    print(f"preset={args.preset} tokenizer={args.tokenizer} seq_len={cfg.seq_len} "
          f"d_model={cfg.d_model} layers={cfg.n_layers} pred_width={cfg.predictor_width} "
          f"steps={cfg.max_steps}")

    tokenizer, train_data, val_data, test_data, data_source = prepare_data(cfg, args, device)
    print(f"tokenizer={tokenizer.tokenizer_type} vocab={len(tokenizer.vocab)} "
          f"PAD={tokenizer.pad_id} UNK={tokenizer.unk_id} MASK={tokenizer.mask_id} EOS={tokenizer.eos_id}")
    print(f"sequences: train={tuple(train_data.shape)} val={tuple(val_data.shape)} test={tuple(test_data.shape)}")
    if len(train_data):
        print("sample decode:", tokenizer.decode([int(x) for x in torch.as_tensor(train_data[0])[:20]])[:160])

    if len(train_data) == 0 or len(val_data) == 0:
        raise SystemExit("no train/val sequences — check --data-dir (or use --preset smoke for the sample fallback)")
    if cfg.min_train_sequences and len(train_data) < cfg.min_train_sequences:
        raise SystemExit(
            f"only {len(train_data)} train sequences (< min_train_sequences={cfg.min_train_sequences}); "
            "the FineWeb snapshot was probably not found (check --data-dir) and training would "
            "silently fall back to built-in sample text")

    model = TextJEPA(cfg, len(tokenizer.vocab), pad_id=tokenizer.pad_id).to(device)
    n_ctx = sum(p.numel() for p in model.context_encoder.parameters())
    n_pred = sum(p.numel() for p in model.predictor.parameters())
    print(f"context encoder params: {n_ctx:,} | predictor params: {n_pred:,} | device: {device}")

    if args.fit_steps_to_budget and cfg.time_budget_seconds:
        benchmark_and_set_steps(model, train_data, cfg, device, tokenizer)

    model, history, diag_history = train_model(model, train_data, val_data, cfg, device, tokenizer, out_dir)

    ckpt_path = Path(args.checkpoint) if args.checkpoint else out_dir / "text_jepa_checkpoint.pt"
    save_checkpoint(ckpt_path, model, tokenizer, cfg)
    try:
        tok_json = tokenizer.to_json_str()
        if tok_json:
            (ckpt_path.parent / "tokenizer.json").write_text(tok_json)
    except Exception:
        pass
    (out_dir / "training_history.json").write_text(
        json.dumps({"data_source": data_source, "history": history, "diagnostics": diag_history}, indent=2))

    final_diag = representation_diagnostics(model, val_data, device=device, max_seqs=128)
    print("final val diagnostics:", {k: round(v, 3) for k, v in final_diag.items()})
    print("SANITY:", "COLLAPSED - do not use; check lambda_var/lambda_cov and masking"
          if is_collapsed(final_diag)
          else "OK - representations are spread out (not collapsed)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
