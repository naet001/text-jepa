# Text JEPA

A basic, from-scratch **Joint Embedding Predictive Architecture (JEPA)** for text:
a context encoder sees only the visible tokens, and a small predictor must
reproduce the **latent representations** (not the tokens) of masked spans,
produced by an EMA target encoder that sees the full sequence.

> Why tokens are *not* reconstructed: JEPA (LeCun, 2022; I-JEPA, Assran et al. 2023)
> applies the loss in representation space, so the model spends capacity on
> predictable, semantic structure instead of surface detail.

```
tokens -> context encoder f_theta (bidirectional Transformer, gradient-trained;
          sees only visible context)
       -> predictor g_phi (small/narrow Transformer + learned mask tokens
          carrying target positions)
       -> predicted latents s_hat
tokens (full, unmasked) -> target encoder f_theta_bar (EMA copy, no gradient)
       -> target latents s at target positions
```

**Loss:** `L = L_latent + λ_var·L_var + λ_cov·L_cov + λ_token·L_token`

- **L_latent:** MSE between predicted and target-encoder latents at target positions.
- **L_var/L_cov:** VICReg variance-hinge + off-diagonal covariance anti-collapse
  terms (for text these are not optional — pure latent regression collapses).
- **L_token (optional anchor, default 0.1):** cross-entropy of the true tokens
  through the predictor's LM head, preserving the distribution over valid
  completions (the LLM-JEPA lesson). `lambda_token=0` gives pure JEPA.

Key details kept from the original notebooks: target spans are masked at the
target encoder's **output**, not its input; visible tokens **keep their
original position IDs**; document-level splitting happens **before** chunking
(no train/val leakage); the tokenizer is trained on the train split only;
both encoders are always evaluated (watch the collapse diagnostics, not just
the loss — a collapsed model has a beautiful JEPA loss).

**References:** I-JEPA (Assran et al., CVPR 2023) · LLM-JEPA (Huang, LeCun &
Balestriero, 2025) · VICReg (Bardes et al., 2022) · LeJEPA/SIGReg (2025).

## Layout

| Path | What |
|---|---|
| `src/text_jepa/config.py` | One `Config` dataclass + presets: `wikitext`, `fineweb`, `smoke` |
| `src/text_jepa/tokenizer.py` | Word-level tokenizer (WikiText) and ByteLevel BPE (`tokenizers`, FineWeb) |
| `src/text_jepa/data.py` | WikiText files, generic text, FineWeb Parquet snapshot, sample-text fallback |
| `src/text_jepa/masking.py` | Target-span sampling with preserved position IDs |
| `src/text_jepa/model.py` | `Backbone` (context/target encoder), `Predictor`, `TextJEPA` |
| `src/text_jepa/loss.py` | Latent + var/cov + token-anchor loss; EMA schedule |
| `src/text_jepa/diagnostics.py` | Collapse diagnostics (token std, pairwise cosine, effective rank) |
| `src/text_jepa/checkpoint.py` | Save/load (`weights_only=True`, tokenizer dispatched from checkpoint metadata) |
| `src/text_jepa/train.py` | Training CLI |
| `src/text_jepa/infer.py` | Inference CLI: probes, predictor test, `--respond`/`--chat` retrieval |
| `src/text_jepa/benchmark.py` | Benchmark CLI: diagnostics + held-out loss + probes → JSON/Markdown |
| `scripts/build_snapshot.py` | Build the FineWeb-Edu Parquet snapshot (`[data]` extra) |
| `notebooks/` | The original Kaggle notebooks this package was ported from |
| `tests/test_smoke.py` | CPU smoke test: train → save → load → infer → benchmark |

## Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .            # core: torch, numpy
pip install -e ".[all]"     # + tokenizers (BPE), pyarrow + huggingface_hub (snapshot)
```

## Train

```bash
# Fast end-to-end smoke run on the built-in sample text (CPU, seconds).
# Produces models/text_jepa_checkpoint.pt you can infer/benchmark immediately.
python -m text_jepa.train --preset smoke

# WikiText-103: point --data-dir at a dir containing
# wiki.train.tokens / wiki.valid.tokens / wiki.test.tokens
# (without it, the built-in sample text is used).
python -m text_jepa.train --preset wikitext --data-dir /path/to/wikitext-103

# FineWeb-Edu stage (BPE-16k, seq 256, d512/8L). First build a snapshot:
python scripts/build_snapshot.py --out fineweb_edu_snapshot   # --smoke for a 2M-token mini
python -m text_jepa.train --preset fineweb --data-dir fineweb_edu_snapshot
#   add --fit-steps-to-budget to time one step and size max_steps to the ~3h budget;
#   resumable training checkpoints are written every 500 steps.
```

Useful flags: `--max-steps`, `--batch-size`, `--seed`, `--device`,
`--tokenizer {word,bpe}`, `--out-dir`, `--checkpoint`, `--no-resume`.
Checkpoints are **not** shipped in this repo (see below); `models/` is gitignored.

### Presets

| preset | tokenizer | seq_len | encoder | predictor | spans | steps |
|---|---|---|---|---|---|---|
| `wikitext` | word, vocab 8192 | 128 | d384, 6 heads, 6 layers | width 192, 4 layers | 1–4 × 3–8 tokens | 300 |
| `fineweb` | ByteLevel BPE, vocab 16384 | 256 | d512, 8 heads, 8 layers | width 256, 6 layers | 1–8 × 8–20 tokens | 18000 planned (~3 h) |
| `smoke` | word (small) | 64 | d192, 6 heads, 3 layers | width 96, 2 layers | 1–4 × 3–8 tokens | 12 |

## Inference

```bash
python -m text_jepa.infer --checkpoint models/text_jepa_checkpoint.pt
python -m text_jepa.infer --respond "a puppy is barking at the visitor"
python -m text_jepa.infer --chat                 # Ctrl-D to exit
python -m text_jepa.infer --respond "..." --encoder target
```

Default checkpoint resolution: `--checkpoint`, else `$TEXT_JEPA_CKPT`, else
`models/text_jepa_checkpoint.pt`, else `./text_jepa_checkpoint.pt`.
The tokenizer is rebuilt from the checkpoint's own metadata, so WikiText
(word-level) and FineWeb (BPE) checkpoints both load correctly — a mismatch
errors loudly instead of silently embedding everything as `[UNK]`.
Inputs longer than `seq_len` are chunked (`--chunk-stride` for overlap).
"Respond" is retrieval by centred-cosine nearest neighbour: JEPA has no
decoder, so there is nothing to generate with.

## Benchmark

```bash
python -m text_jepa.benchmark --checkpoint models/text_jepa_checkpoint.pt \
    [--data-dir /path/to/wikitext-103] [--out benchmark_results.json]
```

Writes JSON + a Markdown table: collapse diagnostics and verdict for both
encoders, context↔target agreement, held-out JEPA loss (fixed span seed 123),
probe within/between cosine (raw + centred), and predictor hidden-span
cases. Without `--data-dir`, corpus sequences come from the built-in sample
text (labelled `data_source` in the JSON).

### Measured: WikiText checkpoint (300 steps), benchmarked 2026-12-12

Probe metrics use fixed sentences and are corpus-independent; diagnostics /
held-out loss below are on **built-in sample-text sequences** (no WikiText
files were present on the benchmarking machine — pass `--data-dir` for
WikiText numbers). CPU run; timings are not comparable to GPU/Kaggle.

| metric | context encoder | target encoder |
|---|---|---|
| token_dim_std | 0.930 | 0.925 |
| mean_abs_pairwise_cos | 0.900 | 0.931 |
| effective_rank | 1.967 | 1.981 |
| collapsed | False | False |
| probe within-group cosine (raw) | 0.773 | 0.762 |
| probe between-group cosine (raw) | 0.628 | 0.655 |
| probe within-group cosine (centred) | 0.251 | 0.159 |
| probe between-group cosine (centred) | -0.143 | -0.132 |
| context↔target agreement (mean cosine) | 0.744 | |
| held-out JEPA loss: total | 7.6301 | |
| held-out JEPA loss: latent | 0.8351 | |
| held-out JEPA loss: var | 0.3639 | |
| held-out JEPA loss: cov | 4.3542 | |
| held-out JEPA loss: token | 6.2104 | |

Predictor hidden-span cases (latent MSE / cosine / lm_head top-1):
stock market → MSE 1.480, cos 0.220, top-1 `[UNK]` · rice → 1.230, 0.327,
`[UNK]` · cat → 1.251, 0.362, `[UNK]` · garden → 1.227, 0.311, `the`.
(These are honest near-random LM-head predictions from a 300-step model;
representation quality is judged by the probe/diagnostic rows above.)

## Checkpoints & data (not in this repo)

GitHub files are capped at 100 MB, and datasets are far larger, so neither
ships here:

- **Final checkpoints** (`*.pt`, ~49–126 MB depending on preset) are gitignored.
  Generate one with `--preset smoke` (seconds), or train a real preset.
  A final checkpoint stores both encoders, the predictor, the full config and
  the tokenizer — but **no optimizer state**, so exact training resume needs a
  *training* checkpoint (FineWeb preset writes those every `--checkpoint-every`
  steps to `models/training_checkpoint_latest.pt`, locally only).
- **WikiText-103** (~539 MB train file): download separately and pass `--data-dir`.
- **FineWeb-Edu snapshot**: build with `scripts/build_snapshot.py` (see above);
  FineWeb-Edu is ODC-By 1.0. Training streams it from Parquet and packs a
  uint16 memmap under `models/tokenized_fineweb/`; nothing is loaded fully
  into RAM as strings.

Historical note: the only FineWeb checkpoint ever produced by the original
notebooks was a **12-step smoke checkpoint** (small dims via the notebook's
smoke override), not the full 18k-step run. The `fineweb` preset here
reproduces the intended full-scale configuration.

## Tests

```bash
python tests/test_smoke.py     # or: python -m pytest tests/
```

## Provenance

Ported from the original Kaggle notebooks in `notebooks/`
(`text-jepa.ipynb`, `text-jepa-fineweb.ipynb`, `fineweb-snapshot.ipynb`),
originally by Nommoh Hayab. The model/loss code is preserved verbatim
(including `gelu, batch_first=True, norm_first=True`) so existing
checkpoints load with `strict=True` and reproduce their original numbers.

## License

MIT — see `LICENSE`. Datasets are under their own licenses (WikiText-103;
FineWeb-Edu ODC-By 1.0 + Common Crawl Terms of Use).
