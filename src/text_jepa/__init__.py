"""Text JEPA — a from-scratch Joint Embedding Predictive Architecture for text.

A context encoder sees only the visible tokens, and a small predictor must
reproduce the *latent representations* (not the tokens) of masked spans,
produced by an EMA target encoder that sees the full sequence. Loss =
latent MSE + VICReg variance/covariance anti-collapse terms + an optional
MLM-style token anchor.

References: I-JEPA (Assran et al., CVPR 2023) · LLM-JEPA (Huang, LeCun &
Balestriero, 2025) · VICReg (Bardes et al., 2022) · LeJEPA/SIGReg (2025).
"""

from .config import Config, fineweb_config, smoke_config, wikitext_config
from .model import Backbone, Predictor, TextJEPA

__all__ = [
    "Config", "wikitext_config", "fineweb_config", "smoke_config",
    "Backbone", "Predictor", "TextJEPA",
]

__version__ = "0.1.0"
