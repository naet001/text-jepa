"""Predictor v2 (P3): memory-conditioned sibling of Predictor v1.

Differences from v1 (model.py Predictor, untouched for checkpoint compat):
- accepts retrieved memory vectors (B, K, D) prepended to the context;
- K-sampling: a learned per-future noise embedding is added to the mask
  queries so repeated calls produce diverse candidate futures instead of
  one MSE-mean blur.
"""

import math

import torch
import torch.nn as nn


class PredictorV2(nn.Module):
    def __init__(self, cfg, vocab_size, pad_id=0, max_futures=64):
        super().__init__()
        self.d_model = int(cfg.d_model)
        self.width = int(cfg.predictor_width)
        self.max_futures = int(max_futures)
        self.in_proj = nn.Linear(self.d_model, self.width)
        self.mem_proj = nn.Linear(self.d_model, self.width)
        self.pos_emb = nn.Embedding(cfg.seq_len, self.width)
        self.mask_token = nn.Parameter(torch.randn(1, 1, self.width) * 0.02)
        self.future_emb = nn.Embedding(self.max_futures, self.width)
        nn.init.normal_(self.future_emb.weight, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=self.width, nhead=int(cfg.n_heads),
            dim_feedforward=4 * self.width, dropout=float(cfg.dropout),
            activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=int(cfg.predictor_layers), enable_nested_tensor=False)
        self.out_proj = nn.Linear(self.width, self.d_model)
        self.lm_head = nn.Linear(self.d_model, vocab_size)

    def _run(self, ctx_latents, ctx_pos, ctx_valid, tgt_pos, tgt_valid, mem_vecs, future_ids):
        b = ctx_latents.size(0)
        ctx = self.in_proj(ctx_latents.float()) + self.pos_emb(ctx_pos.clamp(max=self.pos_emb.num_embeddings - 1))
        parts = [ctx]
        valids = [ctx_valid]
        if mem_vecs is not None and mem_vecs.size(1) > 0:
            mem = self.mem_proj(mem_vecs.float())
            parts.append(mem)
            valids.append(torch.ones(b, mem_vecs.size(1), dtype=torch.bool, device=mem.device))
        queries = self.mask_token.expand(b, tgt_pos.size(1), -1) \
            + self.pos_emb(tgt_pos.clamp(max=self.pos_emb.num_embeddings - 1)) \
            + self.future_emb(future_ids).unsqueeze(1)
        parts.append(queries)
        valids.append(tgt_valid)
        x = torch.cat(parts, dim=1)
        pad_mask = ~torch.cat(valids, dim=1)
        y = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.out_proj(y[:, x.size(1) - tgt_pos.size(1):, :])

    def rollout(self, ctx_latents, ctx_pos, ctx_valid, tgt_pos, tgt_valid,
                mem_vecs=None, n_futures=1, generator=None):
        """Returns (B, F, T, D) candidate future latents."""
        b = ctx_latents.size(0)
        outs = []
        for _ in range(int(n_futures)):
            if generator is not None:
                future_ids = torch.randint(0, self.max_futures, (b,), generator=generator,
                                             device=ctx_latents.device)
            else:
                future_ids = torch.randint(0, self.max_futures, (b,), device=ctx_latents.device)
            with torch.no_grad():
                outs.append(self._run(ctx_latents, ctx_pos, ctx_valid, tgt_pos, tgt_valid,
                                      mem_vecs, future_ids))
        return torch.stack(outs, dim=1)
