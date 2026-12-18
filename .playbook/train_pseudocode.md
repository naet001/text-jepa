# Pseudocode extraction — src/text_jepa/train.py

Source: `src/text_jepa/train.py` (Training CLI, notebook §9–§12)

Trains Text JEPA with AdamW over the context encoder + predictor only (target encoder is EMA-only),
linear warmup → cosine decay, gradient clipping, fp16 autocast on CUDA.

---

## resolve_device(req)

```text
// Select torch device: explicit request, else CUDA if available else CPU

IF req is not None THEN
    RETURN torch.device(req)
RETURN torch.device("cuda" if CUDA available else "cpu")
END FUNCTION
```

---

## benchmark_and_set_steps(model, train_data, cfg, device, tokenizer)

```text
// Measure sec/step on real batches, then size max_steps to fill the time budget.
// Mutates cfg; returns sec/step. (FineWeb notebook path.)

SET model.context_encoder to train mode
SET model.predictor to train mode
rng_b ← random generator seeded 0
g_b ← torch CPU generator seeded 0
n_b ← 3
t0 ← current time

REPEAT n_b times:
    idx ← random integers in [0, len(train_data)), count = min(batch_size, len(train_data)), using g_b
    batch ← make_batch(train_data[idx], rng_b, cfg, tokenizer.pad_id) moved to device
    IF device is CUDA THEN ctx ← fp16 autocast ELSE ctx ← disabled autocast
    WITH ctx:
        loss_b, _ ← compute_loss(model, batch, cfg)
    loss_b.backward()
    model.zero_grad(set gradients to None)

sec ← (now - t0) / n_b
cfg.max_steps ← clamp(time_budget_seconds / sec, between 200 and 40000)
cfg.warmup_steps ← clamp(max_steps // 50, between 10 and 200)
print benchmark summary (sec/step, max_steps, M tokens seen, budget hours)
RETURN sec
END FUNCTION
```

---

## train_model(model, train_data, val_data, cfg, device, tokenizer, out_dir)

```text
// The training loop. Returns (model, history, diag_history).

out_dir ← Path(out_dir) or "."
params ← parameters of context_encoder + predictor that require grad
opt ← AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.999))

FUNCTION lr_at(step):
    IF step < warmup_steps THEN
        RETURN (step + 1) / max(1, warmup_steps)
    t ← (step - warmup_steps) / max(1, max_steps - warmup_steps)
    cos ← 0.5 * (1 + cos(pi * min(1.0, t)))
    RETURN min_lr_ratio + (1 - min_lr_ratio) * cos
END FUNCTION

sched ← LambdaLR(opt, lr_at)
start_step ← 0
resume_path ← out_dir / "training_checkpoint_latest.pt"

IF resume requested AND checkpoint_every AND resume_path exists:
    TRY:
        r ← load_training_raw(resume_path, device)
        IF step in r < max_steps:
            load context_encoder state from r
            load target_encoder state from r
            load predictor state from r
            load optimizer state from r
            load scheduler state from r
            start_step ← step in r + 1
            print resume message
        DELETE r
    EXCEPT e:
        print "resume failed; starting fresh"

rng ← random.Random(seed)
g ← torch generator seeded seed
train_start ← now
history, diag_history ← empty lists
SET context_encoder and predictor to train mode
SET target_encoder to eval mode

FOR step FROM start_step TO max_steps - 1:
    idx ← random integers in [0, len(train_data)), count = batch_size, generator g
    batch ← make_batch(train_data[idx], rng, cfg, tokenizer.pad_id) moved to device
    ctx ← fp16 autocast if CUDA else disabled
    WITH ctx:
        loss, parts ← compute_loss(model, batch, cfg)
    opt.zero_grad(set to None)
    loss.backward()
    clip gradients by norm at cfg.grad_clip
    opt.step()
    sched.step()
    model.ema_update(ema_momentum_at(step, max_steps, cfg))

    IF checkpoint_every AND (step + 1) divisible by checkpoint_every:
        save_training_checkpoint(resume_path, model, tokenizer, cfg, opt, sched, step)

    IF time_budget set AND step divisible by 20 AND (now - train_start) > time_budget:
        print "time budget reached at step {step}; stopping (resume from checkpoint to continue)"
        BREAK

    IF step divisible by log_every OR step is final step:
        history.append({"step": step, **parts})
        print "step {step}/{max_steps} lr={lr:.2e} {parts metrics}"

    IF (step + 1) divisible by diag_every OR step is final step:
        d ← representation_diagnostics(model, val_data, device)
        diag_history.append({"step": step, **d})
        warn ← " <-- COLLAPSE WARNING" IF is_collapsed(d) ELSE ""
        print "[diag @{step}] {d metrics}{warn}"

RETURN model, history, diag_history
END FUNCTION
```

---

## prepare_data(cfg, args, device)

```text
// Returns (tokenizer, train_data, val_data, test_data, source_name).

snapshot ← find_snapshot_dir(data_dir)
IF snapshot is not None:
    print "source: FineWeb-Edu snapshot at {snapshot}"
    tokenizer, train_data, val_data, test_data ← load_parquet_snapshot(cfg, snapshot, args.tokenizer, args.out_dir)
    RETURN tokenizer, train_data, val_data, test_data, "FineWeb-Edu snapshot at {snapshot}"

train_docs, val_docs, test_docs, source, _ ← load_documents(cfg, data_dir)
train_docs, val_docs, test_docs ← ensure_val_test(train_docs, val_docs, test_docs)
print "source: {source}"
print "documents: train={len(train_docs)} val={len(val_docs)} test={len(test_docs)}"
print "train chars (capped): {sum(len(d) for d in train_docs):,}"

tokenizer ← None
IF args.tokenizer == "bpe":
    TRY:
        tokenizer ← train_bpe_tokenizer(iter(train_docs), cfg.vocab_size)
        print "tokenizer: ByteLevel BPE trained"
    EXCEPT e:
        print f"BPE training unavailable ({e}); falling back to word-level tokenizer"
IF tokenizer is None:
    tokenizer ← train_word_tokenizer(train_docs, cfg.vocab_size, cfg.min_freq)

train_data ← build_sequences(train_docs, tokenizer, cfg.seq_len)
val_data ← build_sequences(val_docs, tokenizer, cfg.seq_len)
test_data ← build_sequences(test_docs, tokenizer, cfg.seq_len)
RETURN tokenizer, train_data, val_data, test_data, source
END FUNCTION
```

---

## main(argv)

```text
// CLI entry point. Parses args, builds config, data, model, trains, saves artifacts.

ap ← argument parser "Train Text JEPA"
--preset (choices=PRESETS, default wikitext)
--data-dir (default None → built-in sample text)
--tokenizer (word | bpe, default None → cfg.tokenizer)
--out-dir (default models)
--checkpoint (default None → <out-dir>/text_jepa_checkpoint.pt)
--max-steps, --batch-size, --seed, --device (all default None → cfg values)
--time-budget-seconds (default None)
--fit-steps-to-budget (flag; fineweb: time one step, then set max_steps to fill budget)
--no-resume (flag)
args ← ap.parse_args(argv)

cfg ← PRESETS[args.preset]()
IF args.tokenizer is None: args.tokenizer ← cfg.tokenizer
overrides ← {}
IF args.max_steps is not None: overrides["max_steps"] = args.max_steps
IF args.batch_size is not None: overrides["batch_size"] = args.batch_size
IF args.seed is not None: overrides["seed"] = args.seed
IF args.time_budget_seconds is not None: overrides["time_budget_seconds"] = args.time_budget_seconds
IF args.no_resume: overrides["resume_from_checkpoint"] = False
IF overrides non-empty: cfg ← replace(cfg, **overrides)

device ← resolve_device(args.device)
out_dir ← Path(args.out_dir); create parents if missing
random.seed(cfg.seed); torch.manual_seed(cfg.seed)
print "device={device} torch={torch.__version__} out_dir={out_dir}"
print "preset={preset} tokenizer={tokenizer} seq_len={seq_len} d_model={d_model} layers={n_layers} pred_width={predictor_width} steps={max_steps}"

tokenizer, train_data, val_data, test_data, data_source ← prepare_data(cfg, args, device)
print "tokenizer={tokenizer_type} vocab={len(vocab)} PAD={pad_id} UNK={unk_id} MASK={mask_id} EOS={eos_id}"
print "sequences: train={train.shape} val={val.shape} test={test.shape}"
IF len(train_data) > 0:
    print "sample decode: {tokenizer.decode(train_data[0][:20])[:160]}"

IF len(train_data) == 0 OR len(val_data) == 0:
    RAISE SystemExit("no train/val sequences — check --data-dir (or use --preset smoke for the sample fallback)")
IF cfg.min_train_sequences AND len(train_data) < cfg.min_train_sequences:
    RAISE SystemExit("only {len(train_data)} train sequences (< min_train_sequences); FineWeb snapshot probably not found")

model ← TextJEPA(cfg, len(tokenizer.vocab), pad_id=tokenizer.pad_id) moved to device
n_ctx ← param count of model.context_encoder
n_pred ← param count of model.predictor
print "context encoder params: {n_ctx:,} | predictor params: {n_pred:,} | device: {device}"

IF args.fit_steps_to_budget AND cfg.time_budget_seconds:
    benchmark_and_set_steps(model, train_data, cfg, device, tokenizer)

model, history, diag_history ← train_model(model, train_data, val_data, cfg, device, tokenizer, out_dir)

ckpt_path ← args.checkpoint or out_dir / "text_jepa_checkpoint.pt"
save_checkpoint(ckpt_path, model, tokenizer, cfg)
TRY:
    tok_json ← tokenizer.to_json_str()
    IF tok_json: write (ckpt_path.parent / "tokenizer.json") = tok_json
EXCEPT: pass
write (out_dir / "training_history.json") = json.dumps({"data_source": data_source, "history": history, "diagnostics": diag_history}, indent=2)

final_diag ← representation_diagnostics(model, val_data, device, max_seqs=128)
print "final val diagnostics: {rounded final_diag}"
print "SANITY: COLLAPSED - do not use; check lambda_var/lambda_cov and masking" IF is_collapsed(final_diag)
          ELSE "OK - representations are spread out (not collapsed)"
RETURN 0
END FUNCTION

IF __name__ == "__main__":
    RAISE SystemExit(main())
```

---

## Key control-flow notes

| Aspect | Behavior |
|--------|----------|
| **LR schedule** | Linear warmup for `warmup_steps`, then cosine decay to `min_lr_ratio` |
| **EMA target** | Target encoder updated every step via `ema_momentum_at`; only context encoder + predictor receive gradients |
| **Resume** | Loads `training_checkpoint_latest.pt` (model, optimizer, scheduler, step) if present and not finished |
| **Time budget** | Checked every 20 steps; breaks and leaves a latest checkpoint for resume |
| **Collapse guard** | Representation diagnostics every `diag_every` steps; final collapse check prints a SANITY warning and suggests tuning `lambda_var`/`lambda_cov` and masking |
| **Data sources** | FineWeb-Edu parquet snapshot → `load_parquet_snapshot`; otherwise raw docs → BPE or word tokenizer → `build_sequences` |
| **Mixed precision** | fp16 autocast on CUDA, disabled on CPU |
