"""End-to-end smoke test: tiny train -> checkpoint -> infer -> benchmark.

Run with either::

    python -m pytest tests/
    python tests/test_smoke.py

CPU-only and fast (seconds). Uses tiny dimensions; the real presets are
 exercised separately by the CLI smoke runs documented in the README.
"""

import sys
import tempfile
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from text_jepa.checkpoint import load_model, save_checkpoint  # noqa: E402
from text_jepa.config import Config  # noqa: E402
from text_jepa.data import build_sequences, sample_documents  # noqa: E402
from text_jepa.masking import sample_mask  # noqa: E402
from text_jepa.model import TextJEPA  # noqa: E402
from text_jepa.tokenizer import WordTokenizer, train_word_tokenizer  # noqa: E402
from text_jepa.train import train_model  # noqa: E402


def tiny_cfg(**over):
    base = dict(seq_len=32, vocab_size=512, d_model=32, n_heads=4, n_layers=2,
                predictor_width=16, predictor_layers=1, batch_size=8,
                max_steps=4, warmup_steps=2, log_every=2, diag_every=2)
    base.update(over)
    return Config(**base)


def test_word_tokenizer_specials_validation():
    tok = WordTokenizer({"[PAD]": 0, "[UNK]": 1, "[MASK]": 2, "[EOS]": 3, "cat": 4})
    tok.validate_specials()
    # A BPE-style vocab (specials not at 0..3) must be rejected, not silently used.
    bad = WordTokenizer({"cat": 0, "[PAD]": 5, "[UNK]": 6, "[MASK]": 7, "[EOS]": 8})
    try:
        bad.validate_specials()
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for mismatched specials")


def test_masking_disjoint_and_complete():
    import random
    cfg = tiny_cfg()
    rng = random.Random(0)
    for _ in range(50):
        ctx, tgt = sample_mask(cfg.seq_len, rng, cfg)
        assert set(ctx) & set(tgt) == set()
        assert sorted(ctx + tgt) == list(range(cfg.seq_len))
        assert tgt, "expected at least one target token"


def test_train_save_load_infer_benchmark_roundtrip():
    from text_jepa import benchmark as bench
    from text_jepa import infer as infer_mod

    cfg = tiny_cfg()
    train_docs, val_docs, test_docs = sample_documents(cfg.seed)
    tok = train_word_tokenizer(train_docs, cfg.vocab_size, cfg.min_freq)
    train_data = build_sequences(train_docs, tok, cfg.seq_len)
    val_data = build_sequences(val_docs, tok, cfg.seq_len)
    assert len(train_data) > cfg.batch_size and len(val_data) > 0

    torch.manual_seed(cfg.seed)
    model = TextJEPA(cfg, len(tok.vocab), pad_id=tok.pad_id)
    model, history, diags = train_model(model, train_data, val_data, cfg,
                                         torch.device("cpu"), tok)
    assert len(history) >= 1 and len(diags) >= 1
    assert all("total" in h for h in history)

    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "text_jepa_checkpoint.pt"
        save_checkpoint(ckpt, model, tok, cfg)

        loaded, tok2, cfg2, _raw = load_model(ckpt, device="cpu")
        assert cfg2.d_model == cfg.d_model and cfg2.seq_len == cfg.seq_len
        assert tok2.tokenizer_type == "word"
        assert len(tok2.vocab) == len(tok.vocab)

        # inference helpers on the reloaded model
        emb = infer_mod.embed_texts(loaded.context_encoder, tok2,
                                    ["a cat sits on the mat"], cfg2.seq_len)
        assert emb.shape == (1, cfg.d_model)
        long_emb = infer_mod.encode_long_embeddings(
            loaded.context_encoder, tok2, ["word " * 200], cfg2.seq_len)
        assert long_emb.shape == (1, cfg.d_model)

        # benchmark on the reloaded model (sample fallback corpus)
        results = bench.run_benchmark(ckpt, device="cpu", max_seqs=16)
        assert results["diagnostics"]["context"]["token_dim_std"] >= 0
        assert results["held_out_loss"] is not None
        assert set(results["probes"]) == {"context", "target"}
        assert len(results["predictor"]) == len(infer_mod.PREDICTOR_CASES)
        md = bench.markdown_table(results)
        assert "token_dim_std" in md and "held-out JEPA loss" in md


if __name__ == "__main__":
    test_word_tokenizer_specials_validation()
    print("ok: tokenizer specials validation")
    test_masking_disjoint_and_complete()
    print("ok: masking disjoint/complete")
    test_train_save_load_infer_benchmark_roundtrip()
    print("ok: train -> save -> load -> infer -> benchmark roundtrip")
    print("SMOKE TEST PASSED")
