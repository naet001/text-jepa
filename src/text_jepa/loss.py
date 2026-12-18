"""Loss (notebook §8) and EMA schedule (§7).

``L = L_latent + λ_var·L_var + λ_cov·L_cov + λ_token·L_token``

- **L_latent:** MSE between predicted and target-encoder latents, averaged
  over target tokens only.
- **L_var/L_cov:** the VICReg anti-collapse terms. Without them, text JEPA
  collapses (all latents → one point, loss looks great, representations
  are useless).
- **L_token (optional anchor):** cross-entropy of the true tokens at target
  positions, through the predictor's LM head. Set ``lambda_token=0`` for
  pure JEPA.
"""

import torch
import torch.nn.functional as F


def ema_momentum_at(step, total_steps, cfg):
    if total_steps <= 1:
        return cfg.ema_end
    frac = min(1.0, step / max(1, total_steps - 1))
    return cfg.ema_start + frac * (cfg.ema_end - cfg.ema_start)


def variance_covariance_loss(flat_latents):
    """flat_latents: (N, D) valid predicted latents across the batch."""
    std = flat_latents.std(dim=0, correction=0)
    var_term = F.relu(1.0 - std).mean()
    centered = flat_latents - flat_latents.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(1, flat_latents.size(0) - 1)
    d = cov.size(0)
    off_diag = (cov.pow(2).sum() - cov.diagonal().pow(2).sum()) / d
    return var_term, off_diag


def compute_loss(model, batch, cfg=None):
    if cfg is None:
        cfg = model.cfg
    ctx_latents = model.encode_context(batch)
    B, S = batch["full_ids"].shape
    all_pos = torch.arange(S, device=batch["full_ids"].device).unsqueeze(0).expand(B, S)
    all_valid = torch.ones(B, S, dtype=torch.bool, device=batch["full_ids"].device)
    tgt_all = model.encode_target(batch["full_ids"], all_pos, all_valid)   # stop-grad inside
    idx = batch["target_pos"].unsqueeze(-1).expand(-1, -1, tgt_all.size(-1))
    target_latents = torch.gather(tgt_all, 1, idx)
    pred_latents = model.predict(batch, ctx_latents)
    mask = batch["target_mask"]
    diff2 = (pred_latents - target_latents).pow(2).mean(-1)        # (B, T) per-dimension MSE
    latent_loss = (diff2 * mask).sum() / mask.sum().clamp(min=1)
    flat = pred_latents[mask]
    var_term, cov_term = variance_covariance_loss(flat)
    flat_enc = (ctx_latents * batch["context_mask"].unsqueeze(-1)).reshape(-1, ctx_latents.size(-1))
    flat_enc = flat_enc[batch["context_mask"].reshape(-1)]
    var_enc, cov_enc = variance_covariance_loss(flat_enc)
    token_loss = pred_latents.new_zeros(())
    if cfg.lambda_token > 0:
        logits = model.predictor.lm_head(pred_latents)
        token_loss = F.cross_entropy(logits[mask], batch["target_ids"][mask])
    total = latent_loss + cfg.lambda_var * var_term + cfg.lambda_cov * cov_term \
        + cfg.lambda_token * token_loss \
        + cfg.lambda_var_enc * var_enc + cfg.lambda_cov_enc * cov_enc
    parts = {"total": float(total.detach()), "latent": float(latent_loss.detach()),
             "var": float(var_term.detach()), "cov": float(cov_term.detach()),
             "var_enc": float(var_enc.detach()), "cov_enc": float(cov_enc.detach()),
             "token": float(token_loss.detach())}
    return total, parts
