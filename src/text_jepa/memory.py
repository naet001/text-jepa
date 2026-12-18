"""Memory for the expanded architecture (P1).

External memory stores *pooled* encoder vectors as keys and the *raw chunk
text* as values. Pooling is only affordable for keys (per-token latents for
~400k chunks would be ~100 GB); raw text as the value preserves entity
detail (names, amounts) that pooled latents destroy.

Working memory is a per-session ring of pooled chunk latents.

Sibling-module design: nothing here is registered inside ``TextJEPA``, so
existing checkpoints still load with ``strict=True``.
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

MEMORY_FORMAT_VERSION = 1


class ExternalMemory(nn.Module):
    """Exact top-k cosine memory over pooled chunk vectors."""

    def __init__(self, dim):
        super().__init__()
        self.dim = int(dim)
        self.register_buffer("vectors", torch.empty(0, self.dim))
        self.texts = []
        self.doc_ids = []
        self.splits = []
        self.chunk_idx = []

    def __len__(self):
        return len(self.texts)

    @torch.no_grad()
    def add(self, vectors, texts, doc_ids=None, splits=None, chunk_idx=None):
        vectors = vectors.detach().cpu().float()
        assert vectors.dim() == 2 and vectors.size(1) == self.dim
        n = vectors.size(0)
        assert len(texts) == n
        if self.vectors.numel():
            self.vectors = torch.cat([self.vectors, vectors], dim=0)
        else:
            self.vectors = vectors.clone()
        self.texts.extend(texts)
        self.doc_ids.extend(list(doc_ids) if doc_ids is not None else [""] * n)
        self.splits.extend(list(splits) if splits is not None else ["train"] * n)
        self.chunk_idx.extend(list(chunk_idx) if chunk_idx is not None else list(range(n)))

    @torch.no_grad()
    def retrieve(self, query, k):
        """query (B, D) -> (vecs (B,K,D), idx (B,K)) on the query device."""
        if len(self) == 0:
            b = query.size(0)
            return query.new_empty(b, 0, self.dim), query.new_empty(b, 0, dtype=torch.long)
        k = max(1, min(int(k), len(self)))
        keys = F.normalize(self.vectors.to(query.device), dim=-1)
        q = F.normalize(query.float(), dim=-1)
        sims = q @ keys.T
        vals, idx = torch.topk(sims, k=k, dim=1)
        return self.vectors.to(query.device)[idx], idx

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "format_version": MEMORY_FORMAT_VERSION,
            "vectors": self.vectors,
            "texts": self.texts,
            "doc_ids": self.doc_ids,
            "splits": self.splits,
            "chunk_idx": self.chunk_idx,
            "dim": self.dim,
        }, path)

    @classmethod
    def load(cls, path):
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        mem = cls(payload["dim"])
        mem.vectors = payload["vectors"]
        mem.texts = list(payload["texts"])
        mem.doc_ids = list(payload["doc_ids"])
        mem.splits = list(payload["splits"])
        mem.chunk_idx = list(payload["chunk_idx"])
        return mem


class WorkingMemory(nn.Module):
    """Ring buffer of the most recent pooled chunk latents, per session."""

    def __init__(self, dim, slots=64):
        super().__init__()
        self.dim = int(dim)
        self.slots = int(slots)

    def init_state(self, batch, device=None):
        return torch.zeros(batch, self.slots, self.dim, device=device)

    def update(self, state, new):
        """new: (B, 1, D) -> ring-shifted state (oldest slot dropped)."""
        if new.size(1) != 1:
            new = new.mean(dim=1, keepdim=True)
        return torch.cat([state[:, 1:, :], new.to(state.device)], dim=1)

    def read(self, state):
        return state


def _encode_chunks(encoder, tok, texts, seq_len, chunk_tokens=32, device="cpu", batch_size=32):
    """Encode texts into fixed chunks; returns (pooled (N,D), raw chunk texts)."""
    from .infer import encode_seqs, masked_pool

    chunks, chunk_texts = [], []
    for text in texts:
        ids = tok.encode(text)
        for start in range(0, max(1, len(ids)), chunk_tokens):
            piece = ids[start:start + chunk_tokens]
            if not piece:
                continue
            chunk_texts.append(tok.decode(piece))
            chunks.append(piece)
    pooled = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        rows = [(c + [tok.eos_id] + [tok.pad_id] * seq_len)[:seq_len] for c in batch]
        seqs = torch.tensor(rows, dtype=torch.long, device=device)
        pos = torch.arange(seqs.size(1), device=device).unsqueeze(0).expand_as(seqs)
        valid = seqs != tok.pad_id
        with torch.no_grad():
            lat = encoder(seqs, pos, valid)
        pooled.append(masked_pool(lat, valid).cpu())
    if not pooled:
        return torch.empty(0, encoder.tok_emb.embedding_dim), []
    return torch.cat(pooled, dim=0), chunk_texts


def build_memory_from_texts(encoder, tok, texts, seq_len, device="cpu", doc_prefix="doc"):
    vecs, chunk_texts = _encode_chunks(encoder, tok, list(texts), seq_len, device=device)
    mem = ExternalMemory(dim=vecs.size(1) if vecs.numel() else encoder.tok_emb.embedding_dim)
    if len(chunk_texts):
        mem.add(vecs, chunk_texts, doc_ids=[f"{doc_prefix}_{i}" for i in range(len(chunk_texts))])
    return mem


def build_memory_from_snapshot(encoder, tok, snapshot_dir, seq_len, device="cpu", split="train"):
    """Index one snapshot split (train by default — never index val/test)."""
    from .data import iter_parquet_texts

    texts = []
    for batch in iter_parquet_texts(snapshot_dir, split, batch_size=512):
        texts.extend(batch)
    return build_memory_from_texts(encoder, tok, texts, seq_len, device=device)
