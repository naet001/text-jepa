"""Verifier / cost function (P3) — scores candidate latent futures.

Free baselines that any learned verifier must beat: latent-MSE to the
target-encoder output and predictor lm_head CE (loss.py:49-56).
``free_score`` = latent MSE (lower better); ``Verifier.score`` learns a
scalar head on pooled (context, candidate) features.
"""

import torch
import torch.nn as nn


def free_score(pred, gold, _logits=None):
    """pred/gold (B, T, D) -> (B,) mean latent MSE (lower is better)."""
    return (pred.float() - gold.float()).pow(2).mean(dim=(1, 2))


class Verifier(nn.Module):
    def __init__(self, d_model, hidden=None):
        hidden = int(hidden) if hidden else min(128, max(16, 2 * int(d_model)))
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * int(d_model), int(hidden)), nn.GELU(),
            nn.Linear(int(hidden), int(hidden)), nn.GELU(),
            nn.Linear(int(hidden), 1))

    def score(self, ctx_pooled, cand_pooled):
        """Both (B, D) -> (B,) cost; lower is better (negated logit)."""
        feats = torch.cat([ctx_pooled.float(), cand_pooled.float()], dim=-1)
        return -self.net(feats).squeeze(-1)


def auroc(scores, labels):
    """Rank AUROC; higher score = more likely positive (label 1)."""
    scores = torch.as_tensor(scores, dtype=torch.float32).reshape(-1)
    labels = torch.as_tensor(labels).reshape(-1).long()
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.numel() == 0 or neg.numel() == 0:
        return float("nan")
    wins = (pos.unsqueeze(1) > neg.unsqueeze(0)).float().mean() \
        + 0.5 * (pos.unsqueeze(1) == neg.unsqueeze(0)).float().mean()
    return float(wins.item())
