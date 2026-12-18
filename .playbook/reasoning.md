## Reasoning: New expanded-architecture JEPA notebook

**Goal:** Create a single Kaggle-ready notebook that trains the basic JEPA core
and layers the expanded-architecture phases (P1 external memory, P2 latent
decoder, P3 predictor-v2/verifier, P4 reasoning controller) on top of it.

**Why a new notebook:** The existing `notebooks/` set covers the basic core
(text-jepa.ipynb) and the FineWeb stage (text-jepa-fineweb.ipynb / main), plus
the snapshot builder (fineweb-snapshot.ipynb), but the expanded modules
(memory.py, decoder.py, predictor2.py, verifier.py, reason.py) only exist as
library code + CLI scripts. There is no end-to-end notebook that wires P1–P4
together: train base → build memory → train decoder → train verifier → run
reasoning controller. This notebook fills that gap.

**Design decisions:**
- Primary data path: FineWeb-Edu snapshot (`fineweb_edu_snapshot100m/` already
  present locally; build via scripts/build_snapshot.py otherwise). P1 memory
  retrieval and P4 reasoning only make sense on a real corpus.
- Fallback: built-in sample text so the notebook still executes end-to-end
  without a snapshot attached (smoke mode).
- All expanded modules are *siblings* of TextJEPA (not registered inside it),
  so base checkpoints still load with strict=True — the notebook preserves this
  by keeping base and expansion checkpoints in separate files.
- Kaggle-native: inline code, writes to /kaggle/working, reads inputs from
  /kaggle/input, GPU enabled, internet enabled (for snapshot build + tokenizers).
- Includes the KMeans guard (n_clusters = min(6, n_rows)) and
  enable_nested_tensor=False fixes from the prior Kaggle run.

**Contents:**
§0 Setup & config (expanded Config fields: memory_top_k, decoder_layers/heads,
n_candidate_futures, reasoning_steps, lambda_var_enc/cov_enc)
§1 Data — FineWeb-Edu snapshot + sample-text fallback
§2 Tokenizer + packing (BPE-16k, memmap)
§3 Masking — spans, preserved position IDs
§4–6 Context encoder · Target encoder · Predictor
§7 EMA target encoder
§8 Loss — latent + var/cov + token + encoder var/cov
§9–10 Training loop + collapse diagnostics
§11–12 Checkpoint + sanity evaluation
§P1 External memory — build index (train split only), top-k cosine retrieval
§P2 Latent decoder — teacher-forced CE on frozen JEPA latents, generate
§P3 PredictorV2 + Verifier — candidate futures, K-sampling, free vs learned scorer
§P4 Reasoning controller — encode → retrieve → sample K futures → verify → decode
§13–16 Analysis — probes, PCA graphs, held-out loss, training curves

**Next step after this notebook:** push to Kaggle as
`nommohhayab/text-jepa-expanded-architecture` (private, GPU, internet).
