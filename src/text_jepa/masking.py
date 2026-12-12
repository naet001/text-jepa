"""Masking — spans in, positions preserved.

Text analogue of I-JEPA's blocks: sample 1..``n_spans_max`` contiguous
target spans. The context encoder sees only the remaining tokens — but
each visible token keeps its original position ID, and the predictor's
queries carry the target tokens' original positions. Without preserved
positions the predicted latents would not line up with the target latents.
"""

import torch


def sample_mask(seq_len, rng, cfg):
    # returns (context_idx, target_idx) as sorted lists of original positions
    targets = set()
    for _ in range(20):
        if len(targets) >= 1 and rng.random() < 0.4:
            break
        span_len = rng.randint(cfg.span_min, cfg.span_max)
        start = rng.randint(0, max(0, seq_len - span_len))
        cand = set(range(start, start + span_len))
        if cand & targets:
            continue
        targets |= cand
        if len(targets) >= cfg.n_spans_max * cfg.span_max:
            break
    target_idx = sorted(t for t in targets if t < seq_len)
    context_idx = [i for i in range(seq_len) if i not in targets]
    return context_idx, target_idx


def make_batch(seqs, rng, cfg, pad_id=0):
    """``seqs``: (B, S) tensor/array on CPU -> padded context/target batch dict."""
    seqs = torch.as_tensor(seqs, dtype=torch.long)
    B, S = seqs.shape
    ctx_ids, ctx_pos, tgt_pos, tgt_ids = [], [], [], []
    max_ctx, max_tgt = 0, 0
    rows = []
    for b in range(B):
        ctx_idx, tgt_idx = sample_mask(S, rng, cfg)
        rows.append((ctx_idx, tgt_idx))
        max_ctx = max(max_ctx, len(ctx_idx))
        max_tgt = max(max_tgt, len(tgt_idx))
    for b in range(B):
        ctx_idx, tgt_idx = rows[b]
        row = seqs[b]
        ctx_ids.append([int(row[i]) for i in ctx_idx] + [pad_id] * (max_ctx - len(ctx_idx)))
        ctx_pos.append(ctx_idx + [0] * (max_ctx - len(ctx_idx)))
        tgt_pos.append(tgt_idx + [0] * (max_tgt - len(tgt_idx)))
        tgt_ids.append([int(row[i]) for i in tgt_idx] + [pad_id] * (max_tgt - len(tgt_idx)))
    return {
        "context_ids": torch.tensor(ctx_ids, dtype=torch.long),
        "context_pos": torch.tensor(ctx_pos, dtype=torch.long),
        "context_mask": torch.tensor(
            [[p < len(ctx) for p in range(max_ctx)] for ctx, _ in rows], dtype=torch.bool),
        "target_pos": torch.tensor(tgt_pos, dtype=torch.long),
        "target_mask": torch.tensor(
            [[p < len(tgt) for p in range(max_tgt)] for _, tgt in rows], dtype=torch.bool),
        "target_ids": torch.tensor(tgt_ids, dtype=torch.long),
        "full_ids": seqs.clone(),
    }


def batch_to_device(batch, dev):
    return {k: v.to(dev) for k, v in batch.items()}
