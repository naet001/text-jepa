"""Collapse diagnostics (notebook §9–§10), shared by training and benchmark.

Watch these, not just the loss: a collapsed model has a beautiful JEPA
loss. The primary signal is token-level (per-dimension std over all token
latents — the quantity the variance hinge optimizes). Pooled-vector
cosine is reported too, but sentence vectors from mean-pooling are
naturally anisotropic, so its alarm threshold is much stricter (0.98).
"""

import torch
import torch.nn.functional as F


def is_collapsed(diag):
    return diag["token_dim_std"] < 0.1 or diag["mean_abs_pairwise_cos"] > 0.98


@torch.no_grad()
def representation_diagnostics(model, data, device=None, max_seqs=64, encoder="context"):
    """Diagnostics for one encoder (``"context"`` or ``"target"``) over
    full-length sequences from ``data`` (tensor or array-like rows)."""
    if device is None:
        device = next(model.parameters()).device
    enc = model.context_encoder if encoder == "context" else model.target_encoder
    was_training = enc.training
    enc.eval()
    seqs = torch.as_tensor(data[:max_seqs], dtype=torch.long).to(device)
    B, S = seqs.shape
    pos = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
    valid = torch.ones(B, S, dtype=torch.bool, device=device)
    token_latents = enc(seqs, pos, valid)                            # (B, S, D)
    token_std = token_latents.reshape(-1, token_latents.size(-1)).std(dim=0, correction=0).mean()
    pooled = token_latents.mean(dim=1)                               # (B, D) sentence vectors
    normed = F.normalize(pooled, dim=-1)
    sims = normed @ normed.T
    off = sims[~torch.eye(B, dtype=torch.bool, device=device)] if B > 1 else pooled.new_zeros(())
    pair_cos = off.abs().mean()
    if B > 2:
        centered = pooled - pooled.mean(dim=0, keepdim=True)
        sv = torch.linalg.svdvals(centered)
        p = sv / sv.sum().clamp(min=1e-12)
        eff_rank = torch.exp(-(p * p.clamp(min=1e-12).log()).sum())
    else:
        eff_rank = pooled.new_ones(())
    if was_training:
        enc.train()
    return {"token_dim_std": float(token_std), "mean_abs_pairwise_cos": float(pair_cos),
            "effective_rank": float(eff_rank)}
