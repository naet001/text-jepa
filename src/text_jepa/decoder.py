"""Autoregressive latent decoder (P2) — verbalization only.

A causal Transformer decoder cross-attending to the *full* token-latent
sequence (B, S, D) of the frozen JEPA encoder. It never feeds back into
JEPA training, and lives in its own checkpoint file so encoder checkpoints
still load strict=True. The kill-gate baseline comparisons belong to the
evaluator scripts, not this module.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

DECODER_FORMAT_VERSION = 1


class CausalLatentDecoder(nn.Module):
    def __init__(self, cfg, vocab_size, pad_id=0, d_model=None):
        super().__init__()
        d = int(d_model or cfg.d_model)
        self.d_model = d
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.tok_emb = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.pos_emb = nn.Embedding(cfg.seq_len + 1, d)
        self.lat_in = nn.Linear(int(cfg.d_model), d) if int(cfg.d_model) != d else nn.Identity()
        layer = nn.TransformerDecoderLayer(
            d_model=d, nhead=int(cfg.decoder_heads), dim_feedforward=int(cfg.decoder_ff_mult) * d,
            dropout=float(cfg.dropout), activation="gelu", batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, num_layers=int(cfg.decoder_layers))
        self.final_norm = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab_size)

    def forward(self, prefix_ids, latents):
        """prefix_ids (B, T) -> logits (B, T, V), cross-attending to latents (B, S, D)."""
        t = prefix_ids.size(1)
        pos = torch.arange(t, device=prefix_ids.device).unsqueeze(0).expand_as(prefix_ids)
        x = self.tok_emb(prefix_ids) + self.pos_emb(pos)
        mask = torch.triu(torch.ones(t, t, device=prefix_ids.device, dtype=torch.bool), diagonal=1)
        memory = self.lat_in(latents.float())
        y = self.decoder(x, memory, tgt_mask=mask,
                         tgt_key_padding_mask=(prefix_ids == self.pad_id),
                         memory_key_padding_mask=torch.zeros(
                             latents.size(0), latents.size(1), dtype=torch.bool, device=latents.device))
        return self.lm_head(self.final_norm(y))

    @torch.no_grad()
    def generate(self, latents, max_new=64, temperature=0.0, top_k=0, bos_id=None, eos_id=None):
        if bos_id is None:
            bos_id = self.pad_id
        b = latents.size(0)
        prefix = torch.full((b, 1), int(bos_id), dtype=torch.long, device=latents.device)
        out = []
        for _ in range(int(max_new)):
            logits = self.forward(prefix, latents)[:, -1, :]
            if temperature and temperature > 0:
                probs = F.softmax(logits / float(temperature), dim=-1)
                if top_k and top_k > 0:
                    vals, idx = torch.topk(probs, k=min(int(top_k), probs.size(-1)), dim=-1)
                    pick = torch.multinomial(vals, 1).squeeze(1)
                    nxt = idx.gather(1, pick.unsqueeze(1)).squeeze(1)
                else:
                    nxt = torch.multinomial(probs, 1).squeeze(1)
            else:
                nxt = logits.argmax(dim=-1)
            out.append(nxt)
            prefix = torch.cat([prefix, nxt.unsqueeze(1)], dim=1)
            if eos_id is not None and bool((nxt == int(eos_id)).all()):
                break
        if not out:
            return prefix.new_empty(b, 0)
        return torch.stack(out, dim=1)

    def save(self, path, cfg=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": DECODER_FORMAT_VERSION,
            "state_dict": self.state_dict(),
            "d_model": self.d_model,
            "vocab_size": self.vocab_size,
            "pad_id": self.pad_id,
            "config": vars(cfg) if cfg is not None else {},
        }, path)

    @classmethod
    def load(cls, path, cfg, device="cpu"):
        payload = torch.load(Path(path), map_location=device, weights_only=True)
        dec = cls(cfg, int(payload["vocab_size"]), pad_id=int(payload["pad_id"]),
                  d_model=int(payload["d_model"])).to(device)
        dec.load_state_dict(payload["state_dict"], strict=True)
        dec.eval()
        return dec


def decoder_loss(decoder, latents, gold_ids):
    """Teacher-forced CE. gold_ids (B, S): input gold[:, :-1], target gold[:, 1:]."""
    logits = decoder(gold_ids[:, :-1], latents)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), gold_ids[:, 1:].reshape(-1),
        ignore_index=decoder.pad_id, reduce="mean")


def encode_with(model, ids, device="cpu"):
    seqs = ids.to(device)
    pos = torch.arange(seqs.size(1), device=device).unsqueeze(0).expand_as(seqs)
    valid = seqs != model.pad_id
    return model.context_encoder(seqs, pos, valid)
