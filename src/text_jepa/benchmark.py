"""Benchmark a checkpoint: the notebook diagnostics, formalized.

Reports, for a saved checkpoint:

- representation/collapse diagnostics for **both** encoders
  (token_dim_std, mean_abs_pairwise_cos, effective_rank + collapse verdict)
- context-vs-target encoder agreement on corpus sequences
- held-out JEPA loss (latent / var / cov / token / total) with a fixed
  span-sampling seed, on test sequences
- probe grouping (within- vs between-group cosine, raw and centred)
  for both encoders, plus nearest neighbours for the context encoder
- predictor quality on fixed hidden-span cases (latent MSE/cosine,
  lm_head top-5)

Emits JSON and a Markdown table. Corpus sequences come from ``--data-dir``
if given (WikiText test split if present, else a generic text corpus),
otherwise from the built-in sample text — the ``data_source`` field in
the results says which. Span sampling for held-out loss uses seed 123,
matching the original notebook, so runs are comparable.

Example::

    python -m text_jepa.benchmark --checkpoint models/text_jepa_checkpoint.pt \
        [--data-dir /path/to/wikitext-103] [--out benchmark_results.json]
"""

import argparse
import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import find_checkpoint, load_model
from .data import build_sequences, load_documents, sample_documents
from .diagnostics import is_collapsed, representation_diagnostics
from .infer import (PREDICTOR_CASES, PROBES, embed_texts, masked_pool,
                    predictor_case_metrics)
from .loss import compute_loss
from .masking import batch_to_device, make_batch
from .train import resolve_device


def held_out_loss(model, test_data, cfg, tokenizer, device, max_seqs=256, seed=123):
    """Mean JEPA loss parts over test sequences (notebook §16)."""
    if test_data is None or len(test_data) == 0:
        return None
    model.eval()
    rng = random.Random(seed)
    parts_list = []
    n = min(len(test_data), max_seqs)
    with torch.no_grad():
        for start in range(0, n, cfg.batch_size):
            chunk = torch.as_tensor(test_data[start:start + cfg.batch_size])
            batch = batch_to_device(make_batch(chunk, rng, cfg, tokenizer.pad_id), device)
            _, parts = compute_loss(model, batch, cfg)
            parts_list.append(parts)
    return {k: sum(p[k] for p in parts_list) / len(parts_list) for k in parts_list[0]}


def probe_metrics(encoder, tok, cfg, device):
    labels = [g for g, _ in PROBES]
    texts = [t for _, t in PROBES]
    emb = embed_texts(encoder, tok, texts, cfg.seq_len, device)

    def group_means(sim):
        within, between = [], []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                (within if labels[i] == labels[j] else between).append(float(sim[i, j]))
        return sum(within) / len(within), sum(between) / len(between)

    sim = F.cosine_similarity(emb.unsqueeze(1), emb.unsqueeze(0), dim=-1)
    cen = emb - emb.mean(0, keepdim=True)
    sim_c = F.cosine_similarity(cen.unsqueeze(1), cen.unsqueeze(0), dim=-1)
    w_raw, b_raw = group_means(sim)
    w_cen, b_cen = group_means(sim_c)

    neighbours = []
    for i, (g, t) in enumerate(PROBES):
        top = torch.topk(sim_c[i], k=min(4, len(PROBES))).indices.tolist()
        nbrs = [(PROBES[j][0], PROBES[j][1], float(sim_c[i, j])) for j in top if j != i][:3]
        neighbours.append({"group": g, "text": t, "nearest": nbrs})
    return {
        "within_raw": w_raw, "between_raw": b_raw,
        "within_centred": w_cen, "between_centred": b_cen,
        "neighbours_centred": neighbours,
    }


def corpus_sequences(tok, cfg, data_dir):
    """Test/val sequences for diagnostics: --data-dir corpus if available,
    else the built-in sample text. Returns (val_seqs, test_seqs, source)."""
    if data_dir is not None:
        train_docs, val_docs, test_docs, source, tokenize_ok = load_documents(cfg, data_dir)
        if tokenize_ok and train_docs:
            if not test_docs:
                test_docs = val_docs or train_docs[:1]
            if not val_docs:
                val_docs = test_docs
            val_seqs = build_sequences(val_docs, tok, cfg.seq_len)
            test_seqs = build_sequences(test_docs, tok, cfg.seq_len)
            if len(val_seqs) and len(test_seqs):
                return val_seqs, test_seqs, source
    _, val_docs, test_docs = sample_documents(cfg.seed)
    return (build_sequences(val_docs, tok, cfg.seq_len),
            build_sequences(test_docs, tok, cfg.seq_len),
            "built-in SAMPLE_TEXT fallback (no usable --data-dir corpus)")


def run_benchmark(checkpoint, data_dir=None, device=None, max_seqs=256):
    device = resolve_device(device)
    model, tok, cfg, _ckpt = load_model(checkpoint, device=device)
    val_seqs, test_seqs, data_source = corpus_sequences(tok, cfg, data_dir)

    results = {
        "checkpoint": str(checkpoint),
        "device": str(device),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_source": data_source,
        "config": {k: asdict(cfg)[k] for k in
                   ("seq_len", "d_model", "n_heads", "n_layers", "predictor_width",
                    "predictor_layers", "lambda_token", "lambda_var", "lambda_cov")},
        "tokenizer_type": tok.tokenizer_type,
    }

    diags = {}
    for name, enc_name in (("context", "context"), ("target", "target")):
        d = representation_diagnostics(model, val_seqs, device=device, max_seqs=128, encoder=enc_name)
        d["collapsed"] = is_collapsed(d)
        diags[name] = d
    results["diagnostics"] = diags

    # context-vs-target agreement on corpus sequences (mean-pooled, notebook §13)
    n = min(len(val_seqs), 64)
    if n:
        seqs = torch.as_tensor(val_seqs[:n], dtype=torch.long).to(device)
        B, S = seqs.shape
        pos = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
        valid = torch.ones(B, S, dtype=torch.bool, device=device)
        with torch.no_grad():
            x_ctx = masked_pool(model.context_encoder(seqs, pos, valid), valid)
            x_tgt = masked_pool(model.target_encoder(seqs, pos, valid), valid)
        results["context_target_agreement_mean_cosine"] = \
            float(F.cosine_similarity(x_ctx, x_tgt, dim=-1).mean())
    else:
        results["context_target_agreement_mean_cosine"] = None

    results["held_out_loss"] = held_out_loss(model, test_seqs, cfg, tok, device, max_seqs=max_seqs)
    results["probes"] = {
        "context": probe_metrics(model.context_encoder, tok, cfg, device),
        "target": probe_metrics(model.target_encoder, tok, cfg, device),
    }
    results["predictor"] = [
        predictor_case_metrics(tok, model.context_encoder, model.target_encoder, model.predictor,
                               cfg.seq_len, text, hidden, device)
        for text, hidden in PREDICTOR_CASES
    ]
    return results


def markdown_table(results):
    lines = [
        "| metric | context encoder | target encoder |",
        "|---|---|---|",
    ]
    d = results["diagnostics"]
    for key in ("token_dim_std", "mean_abs_pairwise_cos", "effective_rank"):
        lines.append(f"| {key} | {d['context'][key]:.3f} | {d['target'][key]:.3f} |")
    lines.append(f"| collapsed | {d['context']['collapsed']} | {d['target']['collapsed']} |")
    p = results["probes"]
    for key, label in (("within_raw", "probe within-group cosine (raw)"),
                       ("between_raw", "probe between-group cosine (raw)"),
                       ("within_centred", "probe within-group cosine (centred)"),
                       ("between_centred", "probe between-group cosine (centred)")):
        lines.append(f"| {label} | {p['context'][key]:.3f} | {p['target'][key]:.3f} |")
    ag = results.get("context_target_agreement_mean_cosine")
    if ag is not None:
        lines.append(f"| context↔target agreement (mean cosine) | {ag:.3f} | |")
    hl = results.get("held_out_loss")
    if hl:
        for key in ("total", "latent", "var", "cov", "token"):
            lines.append(f"| held-out JEPA loss: {key} | {hl[key]:.4f} | |")
    lines.append("")
    lines.append("Predictor hidden-span cases (latent MSE / cosine):")
    lines.append("")
    lines.append("| case | hidden | MSE | cosine | lm_head top-1 |")
    lines.append("|---|---|---|---|---|")
    for r in results["predictor"]:
        top1 = r["top5"][0][0] if r.get("top5") and r["top5"][0] else ""
        lines.append(f"| {r['text']} | {', '.join(r['hidden'])} | {r['mse']:.3f} | "
                     f"{r['cosine']:.3f} | {top1} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Benchmark a Text JEPA checkpoint")
    ap.add_argument("--checkpoint", default=None,
                    help="default: $TEXT_JEPA_CKPT, models/text_jepa_checkpoint.pt, ./text_jepa_checkpoint.pt")
    ap.add_argument("--data-dir", default=None,
                    help="corpus for held-out loss/diagnostics (default: built-in sample text)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-seqs", type=int, default=256, help="max test sequences for held-out loss")
    ap.add_argument("--out", default="benchmark_results.json", help="JSON output path (.md written alongside)")
    args = ap.parse_args(argv)

    ckpt = find_checkpoint(args.checkpoint)
    results = run_benchmark(ckpt, data_dir=args.data_dir, device=args.device, max_seqs=args.max_seqs)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    md_path = out.with_suffix(".md")
    md_path.write_text(markdown_table(results))
    print(markdown_table(results))
    print(f"wrote {out} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
