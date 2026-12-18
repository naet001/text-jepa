"""Configuration for Text JEPA training/inference.

The defaults are the WikiText-103 preset from the original
``text-jepa.ipynb`` notebook (owner: Nommoh Hayab). The FineWeb-Edu
preset and the smoke preset reproduce the corresponding notebook
variants. A checkpoint's saved ``config`` dict is authoritative at
load time (see :mod:`text_jepa.checkpoint`).
"""

from dataclasses import dataclass, fields, replace


@dataclass
class Config:
    # ----- data / tokenizer -----
    seq_len: int = 128
    vocab_size: int = 8192
    tokenizer: str = "word"  # "word" (WikiText preset) or "bpe" (FineWeb preset)
    min_freq: int = 3
    max_train_chars: int = 60_000_000   # cap WikiText-103 train (file is ~539 MB) for a basic run
    max_eval_chars: int = 5_000_000
    # ----- context encoder (bidirectional Transformer) -----
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    dropout: float = 0.1
    # ----- predictor (narrow Transformer) -----
    predictor_width: int = 192
    predictor_layers: int = 4
    # ----- masking: 1..4 contiguous spans of 3..8 tokens (~15% of sequence) -----
    n_spans_max: int = 4
    span_min: int = 3
    span_max: int = 8
    # ----- loss -----
    lambda_var: float = 5.0    # variance hinge (anti-collapse)
    lambda_cov: float = 1.0    # off-diagonal covariance penalty (anti-collapse)
    lambda_token: float = 0.1  # optional MLM-style token anchor through the predictor; 0 = pure JEPA
    # ----- EMA target encoder -----
    ema_start: float = 0.996
    ema_end: float = 0.9995    # never 1.0: a frozen target stops tracking a moving context encoder
    # ----- encoder-latent anti-collapse (P0 fix: VICReg previously saw predictor outputs only) -----
    lambda_var_enc: float = 5.0
    lambda_cov_enc: float = 1.0
    min_train_sequences: int = 0   # >0 (FineWeb presets): abort if packing yields fewer sequences
    # ----- expanded architecture (P1-P4; sibling modules, old checkpoints unaffected) -----
    memory_top_k: int = 4
    decoder_layers: int = 4
    decoder_heads: int = 8
    decoder_ff_mult: int = 4
    n_candidate_futures: int = 8
    reasoning_steps: int = 3
    # ----- optimisation -----
    batch_size: int = 32
    max_steps: int = 300
    warmup_steps: int = 20
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    log_every: int = 10
    diag_every: int = 50
    seed: int = 42
    # ----- FineWeb-Edu stage (0 / False disables; added by the FineWeb notebook) -----
    time_budget_seconds: int = 0        # >0: stop training after this many seconds
    checkpoint_every: int = 0           # >0: save resumable training checkpoint every N steps
    resume_from_checkpoint: bool = False

    @classmethod
    def from_dict(cls, data):
        """Rebuild a Config from a checkpoint dict, ignoring unknown keys.

        Old checkpoints predate some fields (e.g. the WikiText checkpoint
        has no ``tokenizer``/``time_budget_seconds`` keys); missing keys
        fall back to defaults and unknown keys are dropped.
        """
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(data).items() if k in known})


def wikitext_config():
    """The original WikiText-103 preset (also the dataclass defaults)."""
    return Config()


def fineweb100m_config():
    """~100M-parameter FineWeb-Edu preset (BPE-16k, total = context encoder
    + EMA target encoder + predictor). d512/11L encoder + w256/6L predictor
    = 99.9M total / 56.7M trainable. Deeper rather than wider so step cost
    stays close to the 8-layer FineWeb preset on a T4.
    """
    return Config(
        seq_len=256,
        vocab_size=16384,
        tokenizer="bpe",
        d_model=512,
        n_heads=8,
        n_layers=11,
        predictor_width=256,
        predictor_layers=6,
        n_spans_max=8,
        span_min=8,
        span_max=20,
        max_steps=12200,       # 32*256*12200 ~= 100M tokens seen; --fit-steps-to-budget may trim to the 3h budget
        warmup_steps=200,
        time_budget_seconds=10800,  # ~3h target for the main run
        checkpoint_every=500,       # periodic training checkpoints (with optimizer) for resume
        resume_from_checkpoint=True,
        min_train_sequences=10000,
    )


def fineweb_config():
    """The scaled FineWeb-Edu preset (BPE-16k) from ``text-jepa-fineweb.ipynb``."""
    return Config(
        seq_len=256,
        vocab_size=16384,
        tokenizer="bpe",
        d_model=512,
        n_heads=8,
        n_layers=8,
        predictor_width=256,
        predictor_layers=6,
        n_spans_max=8,
        span_min=8,
        span_max=20,
        max_steps=18000,       # placeholder — --fit-steps-to-budget resets this from timing
        warmup_steps=100,
        time_budget_seconds=10800,  # ~3h target for the main run
        checkpoint_every=500,       # periodic training checkpoints (with optimizer) for resume
        resume_from_checkpoint=True,
        min_train_sequences=10000,
    )


def smoke_config():
    """Fast end-to-end smoke run (WikiText notebook's ``TEXT_JEPA_SMOKE=1``)."""
    return replace(
        Config(),
        seq_len=64, d_model=192, n_heads=6, n_layers=3,
        predictor_width=96, predictor_layers=2, batch_size=16,
        max_steps=12, warmup_steps=3, diag_every=6, log_every=4,
        max_train_chars=2_000_000, max_eval_chars=2_000_000,
    )


PRESETS = {
    "wikitext": wikitext_config,
    "fineweb": fineweb_config,
    "fineweb100m": fineweb100m_config,
    "smoke": smoke_config,
}
