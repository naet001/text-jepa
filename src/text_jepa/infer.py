"""Inference for a Text JEPA checkpoint.

Ported from ``Documents/text-jepa-infer/infer.py``: probes + predictor
test by default, nearest-corpus-sentence retrieval with ``--respond`` /
``--chat`` (JEPA has no decoder, so "respond" = nearest embedding).
Sentence pooling is a *masked* mean over real tokens. Inputs longer than
``seq_len`` are chunked automatically in respond/chat mode.

The tokenizer is rebuilt from the checkpoint's own metadata
(``tokenizer_type``/``tokenizer_json``/``vocab``), so both the WikiText
word-level checkpoint and the FineWeb BPE checkpoint load correctly —
no silent [UNK] degradation.

Usage::

    python -m text_jepa.infer [--checkpoint PATH]
    python -m text_jepa.infer --respond "a puppy is barking"
    python -m text_jepa.infer --chat
"""

import argparse

import torch
import torch.nn.functional as F

from .checkpoint import find_checkpoint, load_model

PROBES = [
    ("animals", "a cat sits on the mat"),
    ("animals", "a kitten is lying on the rug"),
    ("animals", "the dog barked at the stranger"),
    ("animals", "the puppy barked at the visitor"),
    ("finance", "the stock market fell sharply today"),
    ("finance", "share prices dropped in trading this morning"),
    ("cooking", "cook the rice with two cups of water"),
    ("cooking", "boil the pasta until it is soft"),
    ("nature", "rain fell gently on the garden all week"),
    ("nature", "the plants grew quickly in the spring sunshine"),
    ("learning", "practising a new language every day helps"),
    ("learning", "daily practice makes learning easier over time"),
]

CORPUS = [
    "The history of the small town began many years ago when families first settled along the river and built wooden houses near the water.",
    "Science helps people understand the world by making careful observations and testing ideas against evidence gathered over time.",
    "A good story needs characters who want something, face problems, and change as the events of the narrative unfold around them.",
    "Cooking rice well requires attention to the amount of water, the heat of the stove, and patience while the grains absorb the liquid.",
    "The garden grew quickly in spring because the soil was rich, the days were warm, and rain fell gently at least once each week.",
    "Music can change the mood of a room in a moment, lifting spirits or calming a crowd before a speaker begins to talk.",
    "Engineers design bridges by calculating loads, wind forces, and material limits so that travellers can cross safely for decades.",
    "Learning a new language takes daily practice, honest mistakes, and the courage to speak even when sentences come out imperfectly.",
    "a cat sits on the mat",
    "a kitten is lying on the rug",
    "the dog barked at the stranger",
    "the puppy barked at the visitor",
    "the stock market fell sharply today",
    "share prices dropped in trading this morning",
    "cook the rice with two cups of water",
    "boil the pasta until it is soft",
    "rain fell gently on the garden all week",
    "the plants grew quickly in the spring sunshine",
    "practising a new language every day helps",
    "daily practice makes learning easier over time",
]

PREDICTOR_CASES = [
    ("the stock market fell sharply today", ["stock", "market"]),
    ("cook the rice with two cups of water", ["rice"]),
    ("a cat sits on the mat", ["cat"]),
    ("rain fell gently on the garden all week", ["garden"]),
]


def encode_seqs(encoder, tok, texts, seq_len, device="cpu"):
    """Returns (token_latents (B,S,D), valid_mask (B,S)) for padded texts."""
    rows = []
    for t in texts:
        ids = (tok.encode(t) + [tok.eos_id] + [tok.pad_id] * seq_len)[:seq_len]
        rows.append(ids)
    seqs = torch.tensor(rows, dtype=torch.long, device=device)
    pos = torch.arange(seqs.size(1), device=device).unsqueeze(0).expand_as(seqs)
    valid = seqs != tok.pad_id
    with torch.no_grad():
        lat = encoder(seqs, pos, valid)
    return lat, valid


def masked_pool(lat, valid):
    w = valid.unsqueeze(-1).float()
    return (lat * w).sum(1) / w.sum(1).clamp(min=1)


def embed_texts(encoder, tok, texts, seq_len, device="cpu"):
    lat, valid = encode_seqs(encoder, tok, texts, seq_len, device)
    return masked_pool(lat, valid)


def encode_long_embeddings(encoder, tok, texts, seq_len, stride=None, device="cpu"):
    """Embed texts of any length by chunking into <= seq_len-token pieces.

    Each chunk is encoded independently (position IDs restart at 0, no
    cross-chunk attention), and chunk embeddings are averaged weighted by
    token count. Inputs <= seq_len tokens take a single chunk, identical
    to :func:`encode_seqs` up to padding numerics. ``stride`` < seq_len
    overlaps windows. Returns (B, D) embeddings on CPU.
    """
    stride = stride or seq_len
    embs = []
    for text in texts:
        ids = tok.encode(text) + [tok.eos_id]
        chunks = [ids[i:i + seq_len] for i in range(0, len(ids), stride)] or [[tok.eos_id]]
        chunk_embs, weights = [], []
        for chunk in chunks:
            seqs = torch.tensor([chunk], dtype=torch.long, device=device)
            pos = torch.arange(len(chunk), device=device).unsqueeze(0)
            valid = torch.ones_like(seqs, dtype=torch.bool)
            with torch.no_grad():
                lat = encoder(seqs, pos, valid)
            chunk_embs.append(masked_pool(lat, valid)[0].cpu())
            weights.append(len(chunk))
        w = torch.tensor(weights, dtype=torch.float32)
        embs.append((torch.stack(chunk_embs) * w.unsqueeze(-1)).sum(0) / w.sum())
    return torch.stack(embs)


def probe_report(name, emb, labels, texts):
    sim = F.cosine_similarity(emb.unsqueeze(1), emb.unsqueeze(0), dim=-1)
    cen = emb - emb.mean(0, keepdim=True)
    sim_c = F.cosine_similarity(cen.unsqueeze(1), cen.unsqueeze(0), dim=-1)

    def group_means(s):
        within, between = [], []
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                (within if labels[i] == labels[j] else between).append(float(s[i, j]))
        return sum(within) / len(within), sum(between) / len(between)

    w_raw, b_raw = group_means(sim)
    w_cen, b_cen = group_means(sim_c)
    print(f"\n[{name}] cosine raw:     within={w_raw:.3f}  between={b_raw:.3f}")
    print(f"[{name}] cosine centred: within={w_cen:.3f}  between={b_cen:.3f}")
    print(f"[{name}] nearest neighbours (centred):")
    for i, (g, t) in enumerate(PROBES):
        top = torch.topk(sim_c[i], k=min(4, len(PROBES))).indices.tolist()
        neigh = [f"[{labels[j]}] {texts[j][:38]} ({float(sim_c[i, j]):.2f})" for j in top if j != i][:3]
        print(f"  [{g}] {t[:38]:38s} -> " + " | ".join(neigh))
    return {"within_raw": w_raw, "between_raw": b_raw,
            "within_centred": w_cen, "between_centred": b_cen}


def probe_diagnostics(name, lat, valid, emb):
    flat = lat[valid]
    token_std = flat.std(dim=0, correction=0).mean().item() if flat.size(0) > 1 else float("nan")
    normed = F.normalize(emb, dim=-1)
    sims = normed @ normed.T
    B = emb.size(0)
    pair_cos = sims[~torch.eye(B, dtype=torch.bool)].abs().mean().item() if B > 1 else float("nan")
    centered = emb - emb.mean(0, keepdim=True)
    sv = torch.linalg.svdvals(centered)
    p = sv / sv.sum().clamp(min=1e-12)
    eff_rank = torch.exp(-(p * p.clamp(min=1e-12).log()).sum()).item()
    warn = "  <-- COLLAPSE WARNING" if token_std < 0.1 or pair_cos > 0.98 else ""
    print(f"[diag:{name}] token_dim_std={token_std:.3f} mean_abs_pairwise_cos={pair_cos:.3f} "
          f"effective_rank={eff_rank:.2f}{warn}")
    return {"token_dim_std": token_std, "mean_abs_pairwise_cos": pair_cos, "effective_rank": eff_rank}


def find_hidden_positions(tok, text, hidden_words):
    """Token positions to hide for a predictor case. Works for both
    tokenizers: word-level matches whole-word positions (even words
    missing from the vocab, which encode as [UNK] at that position),
    BPE matches the token piece(s) containing the word."""
    from .tokenizer import TOKEN_RE

    ids = tok.encode(text)
    word_set = [w.lower() for w in hidden_words]
    hits = []
    if getattr(tok, "tokenizer_type", "word") == "word":
        toks = TOKEN_RE.findall(text)
        hits = [i for i, t in enumerate(toks) if t.lower() in word_set]
    else:
        for i, tid in enumerate(ids):
            piece = tok.decode([tid]).lower()
            if any(w in piece for w in word_set):
                hits.append(i)
    if not hits and ids:
        hits = [len(ids) // 2]
    return ids, hits


def predictor_case_metrics(tok, ctx_enc, tgt_enc, pred, seq_len, text, hidden_words, device="cpu"):
    """Hide a span, predict its latents; return MSE/cosine + lm_head top-5."""
    ids_text, tgt_idx = find_hidden_positions(tok, text, hidden_words)
    ctx_idx = [i for i in range(len(ids_text)) if i not in tgt_idx]
    ids_full = ids_text + [tok.eos_id]
    S = len(ids_full)
    ctx_ids = [ids_full[i] for i in ctx_idx] + [tok.pad_id] * (seq_len - len(ctx_idx))
    ctx_pos = ctx_idx + [0] * (seq_len - len(ctx_idx))
    ctx_valid = torch.tensor([[p < len(ctx_idx) for p in range(seq_len)]], device=device)
    tgt_pos = torch.tensor([tgt_idx + [0] * (seq_len - len(tgt_idx))], device=device)
    tgt_valid = torch.tensor([[p < len(tgt_idx) for p in range(seq_len)]], device=device)
    full = torch.tensor([ids_full + [tok.pad_id] * (seq_len - S)], device=device)
    all_pos = torch.arange(seq_len, device=device).unsqueeze(0)
    all_valid = torch.tensor([[p < S for p in range(seq_len)]], device=device)
    with torch.no_grad():
        ctx_lat = ctx_enc(torch.tensor([ctx_ids], device=device),
                          torch.tensor([ctx_pos], device=device), ctx_valid)
        pred_lat = pred(ctx_lat, torch.tensor([ctx_pos], device=device), ctx_valid, tgt_pos, tgt_valid)
        tgt_lat = tgt_enc(full, all_pos, all_valid)
        logits = pred.lm_head(pred_lat)
    tgt_true = tgt_lat[0, tgt_idx]
    p = pred_lat[0, :len(tgt_idx)]
    mse = (p - tgt_true).pow(2).mean().item()
    cos = F.cosine_similarity(p, tgt_true, dim=-1).mean().item()
    def piece(tid):
        tid = int(tid)
        if getattr(tok, "tokenizer_type", "word") == "word":
            return tok.inv.get(tid, "[UNK]")  # decode() drops specials; inv keeps them
        return tok.decode([tid])

    tops = []
    for k in range(len(tgt_idx)):
        top5 = torch.topk(logits[0, k], k=5)
        tops.append([piece(j) for j in top5.indices.tolist()])
    if getattr(tok, "tokenizer_type", "word") == "word":
        from .tokenizer import TOKEN_RE
        word_toks = TOKEN_RE.findall(text)
        hidden = [word_toks[i] if i < len(word_toks) else tok.decode([ids_text[i]]) for i in tgt_idx]
    else:
        hidden = [tok.decode([ids_text[i]]) for i in tgt_idx]
    return {"text": text, "hidden": hidden, "mse": mse, "cosine": cos, "top5": tops}


def predictor_test(tok, ctx_enc, tgt_enc, pred, seq_len, device="cpu"):
    print("\npredictor test (hidden span -> lm_head top-5):")
    results = []
    for text, hidden_words in PREDICTOR_CASES:
        r = predictor_case_metrics(tok, ctx_enc, tgt_enc, pred, seq_len, text, hidden_words, device)
        results.append(r)
        top5_str = ["/".join(pieces) for pieces in r["top5"]]
        print(f"  {text!r} hidden={r['hidden']} latent MSE={r['mse']:.3f} "
              f"cosine={r['cosine']:.3f} top5={top5_str}")
    return results


class Responder:
    """Retrieval responder: JEPA has no decoder, so 'respond' means
    returning the corpus sentence whose embedding is nearest (centred
    cosine) to the input sentence's embedding."""

    def __init__(self, encoder, tok, seq_len, corpus=CORPUS, stride=None, device="cpu"):
        self.encoder, self.tok, self.seq_len, self.stride, self.device = \
            encoder, tok, seq_len, stride, device
        self.corpus = corpus
        self.emb = encode_long_embeddings(encoder, tok, corpus, seq_len, stride, device)
        self.mean = self.emb.mean(0, keepdim=True)

    def respond(self, text, top_k=3):
        q = encode_long_embeddings(self.encoder, self.tok, [text], self.seq_len, self.stride, self.device)
        sims = F.cosine_similarity(q - self.mean, self.emb - self.mean, dim=-1).reshape(-1)
        top = torch.topk(sims, k=min(top_k, len(self.corpus)))
        return [(float(s), self.corpus[int(i)]) for s, i in zip(top.values, top.indices)]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Text JEPA inference (probes / retrieval responder)")
    ap.add_argument("--checkpoint", default=None, help="default: $TEXT_JEPA_CKPT, models/text_jepa_checkpoint.pt, ./text_jepa_checkpoint.pt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--encoder", choices=["context", "target"], default="context",
                    help="encoder used by --respond/--chat")
    ap.add_argument("--respond", metavar="TEXT", help="one-shot: print nearest corpus sentence(s)")
    ap.add_argument("--chat", action="store_true", help="interactive respond loop (Ctrl-D/Ctrl-C to exit)")
    ap.add_argument("--chunk-stride", type=int, default=None,
                    help="tokens between chunk starts for >seq_len inputs (default: seq_len, no overlap)")
    ap.add_argument("--decode", metavar="TEXT", help="encode TEXT and decode text from its latents (needs --decoder)")
    ap.add_argument("--reason", metavar="TEXT", help="run the P4 reasoning controller on TEXT")
    ap.add_argument("--decoder", default=None, help="latent-decoder checkpoint (P2), default: models/decoder.pt if present")
    ap.add_argument("--memory", default=None, help="external memory index (P1), default: models/memory_ft.pt if present")
    ap.add_argument("--max-new", type=int, default=64)
    args = ap.parse_args(argv)

    device = torch.device(args.device)
    ckpt_path = find_checkpoint(args.checkpoint)
    model, tok, cfg, _ckpt = load_model(ckpt_path, device=device)
    ctx_enc, tgt_enc, pred = model.context_encoder, model.target_encoder, model.predictor

    if args.decode or args.reason:
        from pathlib import Path as _P

        from .decoder import CausalLatentDecoder
        from .memory import ExternalMemory
        from .reason import ReasoningController

        dec_path = args.decoder or ("models/decoder.pt" if _P("models/decoder.pt").exists() else None)
        if dec_path is None:
            raise SystemExit("--decode/--reason need a decoder checkpoint: train scripts/train_decoder.py or pass --decoder")
        decoder = CausalLatentDecoder.load(dec_path, cfg, device=str(device))
        mem_path = args.memory or ("models/memory_ft.pt" if _P("models/memory_ft.pt").exists() else None)
        memory = ExternalMemory.load(mem_path) if mem_path else None
        predictor2 = verifier = None
        if args.reason:
            from .predictor2 import PredictorV2
            from .verifier import Verifier

            predictor2 = PredictorV2(cfg, len(tok.vocab), pad_id=tok.pad_id).to(device)
            verifier = Verifier(cfg.d_model).to(device)
        ctrl = ReasoningController(model, tok, cfg, memory=memory, decoder=decoder,
                                   predictor2=predictor2, verifier=verifier, device=str(device))
        text = args.reason or args.decode
        result = ctrl.respond(text, max_new=args.max_new,
                              use_reasoning=bool(args.reason and predictor2 is not None))
        print(f"\ninput: {text}")
        print(f"retrieved: {result['retrieved'][:2]}")
        print(f"output: {result['text']}")
        if args.reason:
            print(f"reasoning: candidates={result.get('candidates', 0)} "
                  f"used={result.get('used_reasoning', False)} fallback={result.get('fallback', False)}")
        return 0

    if args.respond or args.chat:
        encoder = ctx_enc if args.encoder == "context" else tgt_enc
        responder = Responder(encoder, tok, cfg.seq_len, stride=args.chunk_stride, device=device)

        def ask(text):
            hits = responder.respond(text)
            print(f"\nyou: {text}")
            print(f"response: {hits[0][1]}")
            print("alternatives: " + " | ".join(f"({s:.2f}) {t}" for s, t in hits[1:]))

        if args.respond:
            ask(args.respond)
        else:
            print("type a sentence; Enter on empty line / Ctrl-D exits")
            while True:
                try:
                    line = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nbye")
                    break
                if line:
                    ask(line)
        return 0

    labels = [g for g, _ in PROBES]
    texts = [t for _, t in PROBES]

    for name, enc in (("context", ctx_enc), ("target", tgt_enc)):
        lat, valid = encode_seqs(enc, tok, texts, cfg.seq_len, device)
        emb = masked_pool(lat, valid)
        probe_report(name, emb, labels, texts)
        probe_diagnostics(name, lat, valid, emb)

    with torch.no_grad():
        lat_c, valid = encode_seqs(ctx_enc, tok, texts, cfg.seq_len, device)
        lat_t, _ = encode_seqs(tgt_enc, tok, texts, cfg.seq_len, device)
        agreement = F.cosine_similarity(masked_pool(lat_c, valid), masked_pool(lat_t, valid), dim=-1).mean().item()
    print(f"\ncontext-vs-target agreement (mean cosine, probes): {agreement:.3f}")

    predictor_test(tok, ctx_enc, tgt_enc, pred, cfg.seq_len, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
