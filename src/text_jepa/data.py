"""Data loading and sequence building.

Split rule (the important part): split **by document first**, then chunk
into fixed-length sequences *within* each split. Chunk-then-split leaks
overlapping text between train and validation. With WikiText's official
files the split already exists, so it is used as-is; for a generic text
file documents are split 90/5/5 with a fixed seed. The FineWeb-Edu
snapshot is already split by document-id hash (see
``scripts/build_snapshot.py``).

No dataset ships with this repo. Point ``--data-dir`` at WikiText-103
files (``wiki.train.tokens`` etc.), a directory of ``.txt``/``.tokens``
files, or a FineWeb snapshot directory (see ``load_parquet_snapshot``).
With no data attached the built-in sample text is used so every entry
point runs end-to-end.
"""

import random
import re
from pathlib import Path

import torch

_SAMPLE_PARAS = [
    "The history of the small town began many years ago when families first settled along the river and built wooden houses near the water.",
    "Science helps people understand the world by making careful observations and testing ideas against evidence gathered over time.",
    "A good story needs characters who want something, face problems, and change as the events of the narrative unfold around them.",
    "Cooking rice well requires attention to the amount of water, the heat of the stove, and patience while the grains absorb the liquid.",
    "The garden grew quickly in spring because the soil was rich, the days were warm, and rain fell gently at least once each week.",
    "Music can change the mood of a room in a moment, lifting spirits or calming a crowd before a speaker begins to talk.",
    "Engineers design bridges by calculating loads, wind forces, and material limits so that travellers can cross safely for decades.",
    "Learning a new language takes daily practice, honest mistakes, and the courage to speak even when sentences come out imperfectly.",
]
SAMPLE_TEXT = "\n\n".join(_SAMPLE_PARAS * 40)  # fallback corpus repeated so chunking/tokenizer have data


def docs_from_text(text):
    return [d.strip() for d in re.split(r"\n\s*\n", text) if d.strip()]


def _read_capped(path, cap_chars):
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    if len(text) > cap_chars:  # truncate on a line boundary (document-aligned enough for official splits)
        cut = text.rfind("\n", 0, cap_chars)
        text = text[:cut if cut > 0 else cap_chars]
    return text


def _split_docs(docs, seed):
    docs = list(docs)
    rng = random.Random(seed)
    rng.shuffle(docs)
    n = len(docs)
    n_tr = int(0.90 * n)
    n_va = int(0.05 * n)
    return docs[:n_tr], docs[n_tr:n_tr + n_va], docs[n_tr + n_va:]


def sample_documents(seed=42):
    """The built-in fallback corpus, split 90/5/5 by document."""
    return _split_docs(docs_from_text(SAMPLE_TEXT), seed)


def load_documents(cfg, data_dir=None):
    """Returns ``(train_docs, val_docs, test_docs, source_name, tokenize_docs)``.

    ``tokenize_docs`` is False only if a FineWeb Parquet snapshot is found
    under ``data_dir`` — those corpora are streamed/packed by
    :func:`load_parquet_snapshot` instead of materialised as documents.
    """
    roots = []
    if data_dir is not None:
        roots.append(Path(data_dir))
    roots.append(Path("."))

    found = []
    for root in roots:
        if root.exists():
            found += [p for p in root.rglob("*") if p.is_file()]
    by_name = {}
    for p in found:
        by_name.setdefault(p.name, p)

    if find_snapshot_dir(data_dir) is not None:
        snap = find_snapshot_dir(data_dir)
        return None, None, None, f"FineWeb-Edu snapshot at {snap}", False

    if "wiki.train.tokens" in by_name:  # official WikiText splits
        train = docs_from_text(_read_capped(by_name["wiki.train.tokens"], cfg.max_train_chars))
        val = docs_from_text(_read_capped(by_name["wiki.valid.tokens"], cfg.max_eval_chars)) \
            if "wiki.valid.tokens" in by_name else []
        test = docs_from_text(_read_capped(by_name["wiki.test.tokens"], cfg.max_eval_chars)) \
            if "wiki.test.tokens" in by_name else []
        return train, val, test, "WikiText-103 (official splits)", True

    if data_dir is not None:
        txt_files = sorted(
            p for p in found if p.suffix.lower() in {".txt", ".text", ".tokens"}
            and p.name not in {"LICENSE.txt", "README.txt"}
            and _under(p, Path(data_dir)))
        if txt_files:
            docs = docs_from_text("\n\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in txt_files))
            train, val, test = _split_docs(docs, cfg.seed)
            return train, val, test, "generic text file(s), document split 90/5/5", True

    train, val, test = sample_documents(cfg.seed)
    return train, val, test, "built-in SAMPLE_TEXT fallback", True


def _under(p, root):
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except Exception:
        return False


def ensure_val_test(train_docs, val_docs, test_docs):
    if not val_docs:
        val_docs = train_docs[:max(1, len(train_docs) // 20)]
    if not test_docs:
        test_docs = val_docs
    return train_docs, val_docs, test_docs


def build_sequences(docs, tokenizer, seq_len):
    """Concatenate each split's documents (EOS between them) and cut
    non-overlapping ``seq_len`` chunks. Because the document split happens
    first, no chunk can straddle train/val."""
    stream = []
    for d in docs:
        stream.extend(tokenizer.encode(d))
        stream.append(tokenizer.eos_id)
    n_chunks = len(stream) // seq_len
    if n_chunks == 0:
        return torch.empty((0, seq_len), dtype=torch.long)
    return torch.tensor(stream[:n_chunks * seq_len], dtype=torch.long).view(n_chunks, seq_len)


# ---------------------------------------------------------------------------
# FineWeb-Edu Parquet snapshot (built by scripts/build_snapshot.py)
# ---------------------------------------------------------------------------

def find_snapshot_dir(data_dir=None):
    """Locate a ``fineweb_edu_snapshot`` dir (train/val/test.parquet)."""
    roots = []
    if data_dir is not None:
        roots.append(Path(data_dir))
    roots.append(Path("."))
    for root in roots:
        if not root.exists():
            continue
        for train_path in sorted(root.rglob("train.parquet")):
            parent = train_path.parent
            if parent.name.startswith("fineweb_edu_snapshot") and \
               (parent / "val.parquet").exists() and (parent / "test.parquet").exists():
                return parent
        # also accept pointing straight at the snapshot dir
        if (root / "train.parquet").exists() and (root / "val.parquet").exists() \
                and (root / "test.parquet").exists():
            return root
    return None


def iter_parquet_texts(snapshot_dir, split, batch_size=512):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(Path(snapshot_dir) / f"{split}.parquet")
    for batch in pf.iter_batches(batch_size=batch_size, columns=["text"]):
        yield batch.column("text").to_pylist()


def pack_parquet_split(snapshot_dir, split, tokenizer, seq_len, out_path):
    """Encode a Parquet split into a uint16/uint32 memmap of ``seq_len``
    sequences (EOS between documents). Returns the memmap."""
    import numpy as np

    arrays, total = [], 0
    for texts in iter_parquet_texts(snapshot_dir, split, 512):
        for ids in tokenizer.encode_batch(texts):
            arr = np.asarray(ids + [tokenizer.eos_id], dtype=np.uint32)
            arrays.append(arr)
            total += len(arr)
    n_seq = total // seq_len
    dtype = np.uint16 if len(tokenizer.vocab) < 65535 else np.uint32
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.memmap(out_path, dtype=dtype, mode="w+", shape=(n_seq, seq_len))
    flat = mm.reshape(-1)
    pos = 0
    for arr in arrays:
        if pos >= flat.size:
            break
        take = min(len(arr), flat.size - pos)
        flat[pos:pos + take] = arr[:take]
        pos += take
    mm.flush()
    print(f"packed {split}: {n_seq:,} sequences of {seq_len} -> {out_path}")
    return mm


def load_parquet_snapshot(cfg, snapshot_dir, tokenizer_kind, out_dir):
    """Train the tokenizer on the snapshot's train split and pack all splits.

    Returns ``(tokenizer, train_data, val_data, test_data)`` where the data
    are memmaps. BPE training falls back to the word tokenizer if the
    ``tokenizers`` library is unavailable (as in the FineWeb notebook).
    """
    from .tokenizer import train_bpe_tokenizer, train_word_tokenizer

    tokenizer = None
    if tokenizer_kind == "bpe":
        def train_texts():
            for texts in iter_parquet_texts(snapshot_dir, "train", 512):
                yield from texts
        try:
            tokenizer = train_bpe_tokenizer(train_texts(), cfg.vocab_size)
            print("tokenizer: ByteLevel BPE trained")
        except Exception as e:
            print(f"BPE training unavailable ({e}); falling back to word-level tokenizer")
            tokenizer = None
    if tokenizer is None:
        docs = []
        for texts in iter_parquet_texts(snapshot_dir, "train", 512):
            docs.extend(texts)
            if len(docs) >= 20000:
                break
        tokenizer = train_word_tokenizer(docs, cfg.vocab_size, cfg.min_freq)

    tokenized_dir = Path(out_dir) / "tokenized_fineweb"
    train = pack_parquet_split(snapshot_dir, "train", tokenizer, cfg.seq_len, tokenized_dir / "train.npy")
    val = pack_parquet_split(snapshot_dir, "val", tokenizer, cfg.seq_len, tokenized_dir / "val.npy")
    test = pack_parquet_split(snapshot_dir, "test", tokenizer, cfg.seq_len, tokenized_dir / "test.npy")
    return tokenizer, train, val, test
