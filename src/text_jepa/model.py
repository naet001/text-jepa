"""The three networks (notebook §4–§6).

- **Context encoder:** bidirectional Transformer (embedding + learned
  positions + encoder blocks + final LayerNorm). The only encoder trained
  by gradient.
- **Target encoder:** a frozen deep copy, updated **only by EMA**. It sees
  the full unmasked sequence; we mask its *output* (loss positions),
  following I-JEPA — targets are contextualized representations, not
  masked inputs.
- **Predictor:** a narrower Transformer. Its input is the context latents
  (projected down, with their positions) plus one learned ``[MASK]`` query
  token per target position (with that position's embedding). It never
  sees target tokens. Output is projected back to encoder width; an
  optional LM head on the predicted latents gives the token-anchor loss.

Architecture is verbatim from the notebooks (``gelu``, ``batch_first=True``,
``norm_first=True``) so existing checkpoints load with ``strict=True``.
``pad_id`` is a constructor argument (not a parameter), so it does not
affect state-dict keys.
"""

import copy

import torch
import torch.nn as nn


class Backbone(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, max_len, dropout=0.1, pad_id=0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_heads,
                                           dim_feedforward=4 * d_model, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

    def forward(self, ids, positions, valid_mask):
        # valid_mask: True = real token; src_key_padding_mask wants True = pad
        x = self.tok_emb(ids) + self.pos_emb(positions.clamp(max=self.pos_emb.num_embeddings - 1))
        x = self.encoder(x, src_key_padding_mask=~valid_mask)
        return self.final_norm(x)


class Predictor(nn.Module):
    def __init__(self, d_model, width, n_heads, n_layers, max_len, vocab_size, dropout=0.1):
        super().__init__()
        self.in_proj = nn.Linear(d_model, width)
        self.pos_emb = nn.Embedding(max_len, width)
        self.mask_token = nn.Parameter(torch.randn(1, 1, width) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model=width, nhead=n_heads,
                                           dim_feedforward=4 * width, dropout=dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_proj = nn.Linear(width, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)  # optional token anchor

    def forward(self, ctx_latents, ctx_pos, ctx_valid, tgt_pos, tgt_valid):
        max_len = self.pos_emb.num_embeddings
        ctx = self.in_proj(ctx_latents) + self.pos_emb(ctx_pos.clamp(max=max_len - 1))
        queries = self.mask_token.expand(tgt_pos.size(0), tgt_pos.size(1), -1) \
            + self.pos_emb(tgt_pos.clamp(max=max_len - 1))
        x = torch.cat([ctx, queries], dim=1)
        pad_mask = ~torch.cat([ctx_valid, tgt_valid], dim=1)
        y = self.encoder(x, src_key_padding_mask=pad_mask)
        return self.out_proj(y[:, ctx.size(1):, :])


class TextJEPA(nn.Module):
    def __init__(self, cfg, vocab_size, pad_id=0):
        super().__init__()
        self.cfg = cfg
        self.pad_id = int(pad_id)
        self.context_encoder = Backbone(vocab_size, cfg.d_model, cfg.n_heads, cfg.n_layers,
                                        cfg.seq_len, cfg.dropout, pad_id=self.pad_id)
        self.target_encoder = copy.deepcopy(self.context_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.target_encoder.eval()
        self.predictor = Predictor(cfg.d_model, cfg.predictor_width, cfg.n_heads,
                                   cfg.predictor_layers, cfg.seq_len, vocab_size, cfg.dropout)

    def encode_context(self, batch):
        return self.context_encoder(batch["context_ids"], batch["context_pos"], batch["context_mask"])

    @torch.no_grad()
    def encode_target(self, full_ids, positions, valid_mask):
        self.target_encoder.eval()
        return self.target_encoder(full_ids, positions, valid_mask)

    def predict(self, batch, ctx_latents):
        return self.predictor(ctx_latents, batch["context_pos"], batch["context_mask"],
                              batch["target_pos"], batch["target_mask"])

    @torch.no_grad()
    def ema_update(self, momentum):
        for p_bar, p in zip(self.target_encoder.parameters(), self.context_encoder.parameters()):
            p_bar.data.mul_(momentum).add_(p.data, alpha=1.0 - momentum)
        for b_bar, b in zip(self.target_encoder.buffers(), self.context_encoder.buffers()):
            b_bar.data.copy_(b.data)
