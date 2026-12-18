#!/usr/bin/env python3
"""Gate evaluations for P1 (memory vs BM25) and P3 (verifier vs free scorer)."""

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from text_jepa.checkpoint import find_checkpoint, load_model  # noqa: E402
from text_jepa.data import find_snapshot_dir, sample_documents  # noqa: E402
from text_jepa.infer import embed_texts  # noqa: E402
from text_jepa.memory import ExternalMemory, build_memory_from_texts  # noqa: E402
from text_jepa.verifier import auroc  # noqa: E402


def bm25_scores(query, docs, k1=1.5, b=0.75):
    qtoks = re.findall(r"\w+", query.lower())
    if not qtoks or not docs:
        return []
    tokenized = [re.findall(r"\w+", d.lower()) for d in docs]
    avgdl = sum(len(t) for t in tokenized) / max(1, len(tokenized))
    df = Counter()
    for t in tokenized:
        df.update(set(t))
    n = len(docs)
    scores = []
    for toks in tokenized:
        tf = Counter(toks)
        s = 0.0
        for q in qtoks:
            if q not in tf:
                continue
            idf = math.log(1 + (n - df[q] + 0.5) / (df[q] + 0.5))
            denom = tf[q] + k1 * (1 - b + b * len(toks) / max(avgdl, 1e-9))
            s += idf * tf[q] * (k1 + 1) / denom
        scores.append(s)
    return scores


def eval_memory(model, tok, cfg, queries, query_answers, index_texts, top_k=10):
    """queries: list[str]; query_answers: list[str] expected chunk text."""
    encoder = model.context_encoder
    mem = build_memory_from_texts(encoder, tok, index_texts, cfg.seq_len)
    qemb = embed_texts(encoder, tok, queries, cfg.seq_len)
    _vecs, idx = mem.retrieve(qemb, k=top_k)
    hits = 0
    for i, ans in enumerate(query_answers):
        got = [mem.texts[int(j)] for j in idx[i].tolist()]
        if any(ans[:40] in g or g[:40] in ans for g in got):
            hits += 1
    mem_recall = hits / max(1, len(queries))
    bm_hits = 0
    for q, ans in zip(queries, query_answers):
        scores = bm25_scores(q, index_texts)
        top = sorted(range(len(scores)), key=lambda j: -scores[j])[:top_k]
        if any(ans[:40] in index_texts[j] or index_texts[j][:40] in ans for j in top):
            bm_hits += 1
    return {"memory_recall_at_k": mem_recall,
            "bm25_recall_at_k": bm_hits / max(1, len(queries)), "n_queries": len(queries)}


def eval_verifier_free(model, tok, cfg):
    """Verifier AUROC on natural predictor errors vs free latent-MSE scorer."""
    import random
    from text_jepa.masking import make_batch
    from text_jepa.data import build_sequences

    train_docs, val_docs, _ = sample_documents(cfg.seed)
    val_data = build_sequences(val_docs, tok, cfg.seq_len)
    if len(val_data) == 0:
        return {"note": "no val sequences"}
    rng = random.Random(123)
    seqs = torch.as_tensor(val_data[:32])
    batch = make_batch(seqs, rng, cfg, tok.pad_id)
    with torch.no_grad():
        ctx = model.encode_context(batch)
        pred = model.predict(batch, ctx)
        tgt_all = model.encode_target(batch["full_ids"],
                                      torch.arange(cfg.seq_len).unsqueeze(0).expand_as(batch["full_ids"]),
                                      torch.ones_like(batch["full_ids"], dtype=torch.bool))
        gold = torch.gather(tgt_all, 1, batch["target_pos"].unsqueeze(-1).expand(-1, -1, tgt_all.size(-1)))
    # positive = true future, negative = shuffled future from another row
    perm = torch.randperm(seqs.size(0))
    neg = gold[perm]
    mse_pos = (pred - gold).pow(2).mean(dim=(1, 2))
    mse_neg = (pred - neg).pow(2).mean(dim=(1, 2))
    scores = torch.cat([-mse_pos, -mse_neg]).tolist()
    labels = [1] * len(mse_pos) + [0] * len(mse_neg)
    return {"free_scorer_auroc": auroc(scores, labels), "n": len(labels)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Expanded-architecture gate evals")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default="benchmark_expansion.json")
    args = ap.parse_args(argv)
    model, tok, cfg, _ = load_model(find_checkpoint(args.checkpoint), device=args.device)
    results = {"verifier_free": eval_verifier_free(model, tok, cfg)}
    if args.data_dir and find_snapshot_dir(args.data_dir) is not None:
        from text_jepa.data import iter_parquet_texts
        snap = find_snapshot_dir(args.data_dir)
        val_texts = []
        for batch in iter_parquet_texts(snap, "val", batch_size=512):
            val_texts.extend(batch)
            if len(val_texts) >= 64:
                break
        train_texts = []
        for batch in iter_parquet_texts(snap, "train", batch_size=512):
            train_texts.extend(batch)
            if len(train_texts) >= 256:
                break
        queries = val_texts[:32]
        results["memory"] = eval_memory(model, tok, cfg, queries, queries, train_texts)
    Path(args.out).write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
