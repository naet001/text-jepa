"""Unit tests for P0 fixes and the expanded-architecture modules (P1-P4).

Run with:  python tests/test_expansion.py   (or pytest)
"""

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from text_jepa.config import Config  # noqa: E402
from text_jepa.data import find_snapshot_dir  # noqa: E402
from text_jepa.loss import compute_loss  # noqa: E402
from text_jepa.masking import make_batch  # noqa: E402
from text_jepa.model import TextJEPA  # noqa: E402
from text_jepa.memory import ExternalMemory, WorkingMemory  # noqa: E402
from text_jepa.tokenizer import train_word_tokenizer  # noqa: E402
from text_jepa.data import sample_documents  # noqa: E402


def tiny(**over):
    base = dict(seq_len=32, vocab_size=512, d_model=32, n_heads=4, n_layers=2,
                predictor_width=16, predictor_layers=1, batch_size=8,
                max_steps=4, warmup_steps=2, decoder_layers=2, decoder_heads=4)
    base.update(over)
    return Config(**base)


def tiny_model_and_tok():
    cfg = tiny()
    train_docs, _, _ = sample_documents(cfg.seed)
    tok = train_word_tokenizer(train_docs, cfg.vocab_size, cfg.min_freq)
    torch.manual_seed(0)
    model = TextJEPA(cfg, len(tok.vocab), pad_id=tok.pad_id)
    seqs = torch.randint(4, len(tok.vocab), (8, cfg.seq_len))
    return cfg, model, tok, seqs


def test_snapshot_dir_accepts_suffixed_name():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "fineweb_edu_snapshot100m"
        d.mkdir()
        for s in ("train", "val", "test"):
            (d / f"{s}.parquet").touch()
        assert find_snapshot_dir(td) == d
        other = Path(td) / "unrelated"
        other.mkdir()
        (other / "train.parquet").touch()
        assert find_snapshot_dir(td) == d


def test_loss_reports_encoder_var_cov_and_backward():
    import random
    cfg, model, tok, seqs = tiny_model_and_tok()
    batch = make_batch(seqs, random.Random(0), cfg, tok.pad_id)
    loss, parts = compute_loss(model, batch, cfg)
    assert "var_enc" in parts and "cov_enc" in parts
    loss.backward()
    assert model.context_encoder.tok_emb.weight.grad is not None


def test_external_memory_retrieve_and_roundtrip():
    mem = ExternalMemory(dim=8)
    vecs = torch.randn(20, 8)
    texts = [f"chunk {i}" for i in range(20)]
    mem.add(vecs, texts, doc_ids=[f"d{i}" for i in range(20)], splits=["train"] * 20)
    q = vecs[3:4].clone()
    got_vecs, idx = mem.retrieve(q, k=3)
    assert idx.shape == (1, 3) and got_vecs.shape == (1, 3, 8)
    assert int(idx[0, 0]) == 3, "exact self-match must rank first"
    assert mem.texts[int(idx[0, 0])] == "chunk 3"
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mem.pt"
        mem.save(p)
        mem2 = ExternalMemory.load(p)
        assert mem2.texts == mem.texts and mem2.vectors.shape == mem.vectors.shape


def test_working_memory_ring():
    wm = WorkingMemory(dim=4, slots=3)
    state = wm.init_state(2)
    assert state.shape == (2, 3, 4)
    for i in range(4):
        state = wm.update(state, torch.full((2, 1, 4), float(i)))
    assert state[0, -1, 0].item() == 3.0 and state[0, 0, 0].item() == 1.0


def test_decoder_forward_and_generate():
    from text_jepa.decoder import CausalLatentDecoder
    cfg, model, tok, seqs = tiny_model_and_tok()
    dec = CausalLatentDecoder(cfg, len(tok.vocab), pad_id=tok.pad_id)
    with torch.no_grad():
        lat = model.context_encoder(seqs, torch.arange(cfg.seq_len).expand_as(seqs),
                                    torch.ones_like(seqs, dtype=torch.bool))
        logits = dec(seqs[:, :-1], lat)
        assert logits.shape == (8, cfg.seq_len - 1, len(tok.vocab))
        out = dec.generate(lat[:1], max_new=5, temperature=0.0)
        assert out.shape == (1, 5)


def test_predictor2_and_verifier():
    from text_jepa.predictor2 import PredictorV2
    from text_jepa.verifier import Verifier, auroc, free_score
    import random
    cfg, model, tok, seqs = tiny_model_and_tok()
    p2 = PredictorV2(cfg, len(tok.vocab), pad_id=tok.pad_id)
    mem_vecs = torch.randn(8, 3, cfg.d_model)
    batch = make_batch(seqs, random.Random(0), cfg, tok.pad_id)
    with torch.no_grad():
        ctx_lat_hack = model.context_encoder(batch["context_ids"], batch["context_pos"],
                                             batch["context_mask"]) \
            if batch["context_ids"].size(1) == batch["context_pos"].size(1) else None
        lat = model.context_encoder(seqs, torch.arange(cfg.seq_len).expand_as(seqs),
                                    torch.ones_like(seqs, dtype=torch.bool))
    # rollout ctx must align with context_pos: use the masked-context encoding
    fut = p2.rollout(ctx_lat_hack, batch["context_pos"], batch["context_mask"],
                     batch["target_pos"], batch["target_mask"], mem_vecs, n_futures=2)
    assert fut.shape == (8, 2, batch["target_pos"].size(1), cfg.d_model)
    ver = Verifier(cfg.d_model)
    scores = ver.score(lat.mean(1), fut[:, 0].mean(1))
    assert scores.shape == (8,)
    assert auroc([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1]) == 1.0
    fs = free_score(torch.zeros(2, 4, cfg.d_model), torch.zeros(2, 4, cfg.d_model), None)
    assert fs.shape == (2,)


def test_reasoning_end_to_end():
    from text_jepa.decoder import CausalLatentDecoder
    from text_jepa.memory import ExternalMemory, build_memory_from_texts
    from text_jepa.predictor2 import PredictorV2
    from text_jepa.reason import ReasoningController
    from text_jepa.verifier import Verifier
    cfg, model, tok, seqs = tiny_model_and_tok()
    train_docs, _, _ = sample_documents(cfg.seed)
    mem = build_memory_from_texts(model.context_encoder, tok, train_docs[:8], cfg.seq_len)
    dec = CausalLatentDecoder(cfg, len(tok.vocab), pad_id=tok.pad_id)
    p2 = PredictorV2(cfg, len(tok.vocab), pad_id=tok.pad_id)
    ver = Verifier(cfg.d_model)
    ctrl = ReasoningController(model, tok, cfg, memory=mem, decoder=dec, predictor2=p2, verifier=ver)
    result = ctrl.respond("a cat sits on the mat", max_new=6)
    assert result["text"] and result["retrieved"]
    direct = ctrl.respond("the stock market fell sharply today", max_new=6,
                          use_reasoning=False)
    assert direct["text"]


if __name__ == "__main__":
    test_snapshot_dir_accepts_suffixed_name(); print("ok: snapshot dir discovery")
    test_loss_reports_encoder_var_cov_and_backward(); print("ok: encoder var/cov in loss")
    test_external_memory_retrieve_and_roundtrip(); print("ok: external memory")
    test_working_memory_ring(); print("ok: working memory")
    test_decoder_forward_and_generate(); print("ok: decoder")
    test_predictor2_and_verifier(); print("ok: predictor2 + verifier")
    test_reasoning_end_to_end(); print("ok: reasoning controller")
    print("EXPANSION TESTS PASSED")
