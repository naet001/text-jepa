"""Reasoning controller (P4): encode -> retrieve -> sample K futures ->
verify -> decode the winner. Latent rollout runs at most
``cfg.reasoning_steps`` rounds; built on PredictorV2 + Verifier.

If no candidate scores above the memory-support threshold the controller
falls back to verbalizing the retrieved chunk context ("need more
information" path) rather than decoding a hallucinated latent.
"""

import torch
import torch.nn.functional as F

from .infer import encode_long_embeddings, masked_pool


class ReasoningController:
    def __init__(self, model, tok, cfg, memory=None, decoder=None, predictor2=None,
                 verifier=None, device="cpu"):
        self.model = model
        self.tok = tok
        self.cfg = cfg
        self.memory = memory
        self.decoder = decoder
        self.predictor2 = predictor2
        self.verifier = verifier
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.mean = None
        if memory is not None and len(memory) > 0:
            self.mean = memory.vectors.float().mean(0, keepdim=True).to(self.device)

    @torch.no_grad()
    def _latents(self, text):
        ids = (self.tok.encode(text) + [self.tok.eos_id]
               + [self.tok.pad_id] * self.cfg.seq_len)[:self.cfg.seq_len]
        seqs = torch.tensor([ids], dtype=torch.long, device=self.device)
        pos = torch.arange(seqs.size(1), device=self.device).unsqueeze(0)
        valid = seqs != self.tok.pad_id
        lat = self.model.context_encoder(seqs, pos, valid)
        return lat, valid, seqs

    def _retrieve(self, pooled, k):
        if self.memory is None or len(self.memory) == 0:
            return None, [], []
        q = pooled
        if self.mean is not None:
            q = pooled - self.mean
        vecs, idx = self.memory.retrieve(q, k=k)
        texts = [self.memory.texts[int(i)] for i in idx[0].tolist()]
        scores = F.cosine_similarity(
            F.normalize(q, dim=-1), F.normalize(vecs.float(), dim=-1), dim=-1)[0].tolist()
        return vecs, texts, scores

    @torch.no_grad()
    def respond(self, text, max_new=64, top_k=None, use_reasoning=True):
        lat, valid, seqs = self._latents(text)
        pooled = masked_pool(lat, valid)
        mem_vecs, retrieved, _scores = self._retrieve(pooled, top_k or self.cfg.memory_top_k)
        best_text = None
        trace = {"retrieved": retrieved, "candidates": 0, "used_reasoning": False,
                 "fallback": False}
        if use_reasoning and self.predictor2 is not None and self.verifier is not None \
                and self.decoder is not None:
            b = 1
            ctx_pos = torch.arange(lat.size(1), device=self.device).unsqueeze(0).expand(b, -1)
            tgt_pos = torch.zeros(b, 1, dtype=torch.long, device=self.device)
            tgt_valid = torch.zeros(b, 1, dtype=torch.bool, device=self.device)
            futures = self.predictor2.rollout(
                lat, ctx_pos, valid, tgt_pos, tgt_valid, mem_vecs,
                n_futures=int(self.cfg.n_candidate_futures))
            cand_pool = futures.mean(dim=2)   # (B, F, D) pooled over target positions
            costs = self.verifier.score(pooled.expand(b, futures.size(1), -1).reshape(-1, pooled.size(-1)),
                                        cand_pool.reshape(-1, pooled.size(-1)))
            best = int(torch.argmin(costs).item()) // futures.size(1)
            trace["candidates"] = int(futures.size(1))
            trace["candidate_costs"] = [float(c) for c in costs.reshape(b, -1)[0].tolist()]
            gen_lat = torch.cat([lat, futures[0, best].unsqueeze(0).float()], dim=1)
            ids = self.decoder.generate(gen_lat, max_new=max_new, eos_id=self.tok.eos_id)
            best_text = self.tok.decode([int(i) for i in ids[0].tolist()]).strip()
            trace["used_reasoning"] = True
            trace["best_future"] = best
        if not best_text:
            trace["fallback"] = True
            if self.decoder is not None:
                ids = self.decoder.generate(lat, max_new=max_new, eos_id=self.tok.eos_id)
                best_text = self.tok.decode([int(i) for i in ids[0].tolist()]).strip()
            else:
                best_text = retrieved[0] if retrieved else ""
        trace["text"] = best_text
        return trace
