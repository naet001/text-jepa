"""Checkpoint save/load.

A checkpoint stores context **and** target encoder weights (I-JEPA
evaluates the target encoder; test both downstream), the full config,
and everything needed to rebuild the exact tokenizer: ``vocab`` for the
word tokenizer, ``tokenizer_type`` + ``tokenizer_json`` for BPE.

Loading uses ``weights_only=True`` (a ``.pt`` file is a pickle; never load
untrusted checkpoints any other way) and dispatches the tokenizer on the
stored ``tokenizer_type`` — feeding a BPE checkpoint through the word
tokenizer silently turns everything into [UNK], which is exactly the
failure this module exists to prevent.

Final checkpoints contain no optimizer/scheduler state, so exact training
resume is impossible from them alone; resumable *training* checkpoints
(see ``save_training_checkpoint``) do include that state.
"""

import os
from dataclasses import asdict
from pathlib import Path

import torch

from .config import Config
from .model import TextJEPA
from .tokenizer import BPETokenizer, WordTokenizer

ENV_CKPT_VAR = "TEXT_JEPA_CKPT"
DEFAULT_NAME = "text_jepa_checkpoint.pt"


def _tokenizer_payload(tokenizer):
    return {
        "tokenizer_type": getattr(tokenizer, "tokenizer_type", "word"),
        "tokenizer_json": tokenizer.to_json_str() if hasattr(tokenizer, "to_json_str") else None,
        "vocab": tokenizer.vocab,
    }


def save_checkpoint(path, model, tokenizer, cfg):
    """Save a final (inference) checkpoint. Returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "context_encoder": model.context_encoder.state_dict(),
        "target_encoder": model.target_encoder.state_dict(),
        "predictor": model.predictor.state_dict(),
        "config": asdict(cfg),
        **_tokenizer_payload(tokenizer),
    }, path)
    print(f"saved checkpoint -> {path} ({path.stat().st_size / 1e6:.1f} MB)")
    return path


def save_training_checkpoint(path, model, tokenizer, cfg, optimizer, scheduler, step):
    """Save a resumable training checkpoint (rotates latest -> prev)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "context_encoder": model.context_encoder.state_dict(),
        "target_encoder": model.target_encoder.state_dict(),
        "predictor": model.predictor.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": int(step),
        "config": asdict(cfg),
        **_tokenizer_payload(tokenizer),
    }
    prev = path.with_name("training_checkpoint_prev.pt")
    if path.exists():
        path.replace(prev)          # rotate: latest -> prev (keeps last two)
    tmp = path.with_name(path.stem + ".tmp.pt")
    torch.save(payload, tmp)
    tmp.replace(path)
    print(f"  [checkpoint] step={step} -> {path} ({path.stat().st_size / 1e6:.0f} MB)")
    return path


def tokenizer_from_checkpoint(ckpt):
    """Rebuild the exact training tokenizer from checkpoint metadata."""
    tok_type = ckpt.get("tokenizer_type")
    tok_json = ckpt.get("tokenizer_json")
    if tok_type == "bpe" or tok_json:
        if not tok_json:
            raise ValueError(
                "checkpoint declares a BPE tokenizer but stores no tokenizer_json; "
                "cannot reconstruct it (refusing to guess with the word tokenizer)")
        return BPETokenizer.from_json_str(tok_json)
    if "vocab" not in ckpt:
        raise ValueError("checkpoint has neither tokenizer_json nor vocab; cannot rebuild tokenizer")
    tok = WordTokenizer(ckpt["vocab"])
    tok.validate_specials()
    return tok


def load_raw(path, device="cpu"):
    """Load a checkpoint dict with ``weights_only=True`` only."""
    return torch.load(Path(path), map_location=device, weights_only=True)


def load_training_raw(path, device="cpu"):
    """Load a resumable training checkpoint (contains optimizer state).

    Tries ``weights_only=True`` first; falls back to ``weights_only=False``
    with a warning — only ever point this at checkpoints you produced
    yourself, since ``weights_only=False`` can execute code in a pickle.
    """
    try:
        return torch.load(Path(path), map_location=device, weights_only=True)
    except Exception as e:
        print(f"[warn] weights_only load failed ({e}); retrying with weights_only=False "
              "— only safe for your own checkpoints")
        return torch.load(Path(path), map_location=device, weights_only=False)


def build_model(ckpt, tokenizer, device="cpu"):
    cfg = Config.from_dict(ckpt["config"])          # restore exact training configuration
    model = TextJEPA(cfg, len(tokenizer.vocab), pad_id=getattr(tokenizer, "pad_id", 0)).to(device)
    model.context_encoder.load_state_dict(ckpt["context_encoder"], strict=True)
    model.target_encoder.load_state_dict(ckpt["target_encoder"], strict=True)
    model.predictor.load_state_dict(ckpt["predictor"], strict=True)
    model.eval()
    return model, cfg


def load_model(path, device="cpu"):
    """Returns ``(model, tokenizer, cfg, ckpt_dict)``, model in eval mode."""
    ckpt = load_raw(path, device=device)
    tokenizer = tokenizer_from_checkpoint(ckpt)
    model, cfg = build_model(ckpt, tokenizer, device=device)
    bad = sum(int(torch.isnan(p).sum()) + int(torch.isinf(p).sum())
              for p in list(model.context_encoder.parameters()) + list(model.predictor.parameters()))
    print(f"loaded {path} | tokenizer={tokenizer.tokenizer_type} d_model={cfg.d_model} "
          f"vocab={len(tokenizer.vocab)} seq_len={cfg.seq_len} | NaN/Inf params: {bad}")
    return model, tokenizer, cfg, ckpt


def find_checkpoint(explicit=None):
    """Resolve a checkpoint path: explicit arg, ``$TEXT_JEPA_CKPT``,
    ``models/text_jepa_checkpoint.pt``, then ``./text_jepa_checkpoint.pt``."""
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env = os.environ.get(ENV_CKPT_VAR)
    if env:
        candidates.append(Path(env))
    candidates += [Path("models") / DEFAULT_NAME, Path(DEFAULT_NAME)]
    for p in candidates:
        if p.exists():
            return p
    searched = ", ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"no checkpoint found (searched: {searched}). Train one with "
        "`python -m text_jepa.train --preset smoke` (fast, local) or pass --checkpoint PATH "
        f"or set ${ENV_CKPT_VAR}. Checkpoints are not shipped in this repo (see README).")
