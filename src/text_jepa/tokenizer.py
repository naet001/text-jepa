"""Tokenizers: word-level (WikiText preset) and ByteLevel BPE (FineWeb preset).

Both expose the same interface: ``encode``, ``encode_batch``, ``decode``,
``token_to_id``, ``vocab``, ``tokenizer_type`` and the special-token ids
``pad_id``/``unk_id``/``mask_id``/``eos_id``. The special ids are read back
from the tokenizer itself (the FineWeb notebook did the same), never assumed.

Checkpoints store ``tokenizer_type`` (and ``tokenizer_json`` for BPE), so
loading dispatches on that metadata — see :mod:`text_jepa.checkpoint`.
"""

import re
from collections import Counter

TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

PAD_ID, UNK_ID, MASK_ID, EOS_ID = 0, 1, 2, 3
SPECIALS = ["[PAD]", "[UNK]", "[MASK]", "[EOS]"]


class WordTokenizer:
    """Dependency-free word/punctuation tokenizer. Vocab is built from the
    train split only; specials are ``PAD=0, UNK=1, MASK=2, EOS=3``."""

    tokenizer_type = "word"

    def __init__(self, vocab):
        self.vocab = vocab                       # token -> id
        self.inv = {i: t for t, i in vocab.items()}
        self.pad_id = int(vocab.get("[PAD]", PAD_ID))
        self.unk_id = int(vocab.get("[UNK]", UNK_ID))
        self.mask_id = int(vocab.get("[MASK]", MASK_ID))
        self.eos_id = int(vocab.get("[EOS]", EOS_ID))

    def validate_specials(self):
        """Raise if the checkpoint vocab doesn't match the word-level layout.

        This guards against the old silent-failure mode where a BPE
        checkpoint was fed through the word tokenizer and everything became
        [UNK]."""
        expected = {"[PAD]": 0, "[UNK]": 1, "[MASK]": 2, "[EOS]": 3}
        bad = {t: self.vocab.get(t) for t, i in expected.items() if self.vocab.get(t) != i}
        if bad:
            raise ValueError(
                f"vocab specials do not match the word-level layout "
                f"(expected [PAD]=0 [UNK]=1 [MASK]=2 [EOS]=3, got {bad}). "
                "This checkpoint was probably produced by the BPE tokenizer; "
                "load it via its tokenizer_type/tokenizer_json instead.")

    def encode(self, text):
        return [self.vocab.get(tok, self.unk_id) for tok in TOKEN_RE.findall(text)]

    def encode_batch(self, texts):
        return [self.encode(t) for t in texts]

    def decode(self, ids):
        return " ".join(self.inv.get(int(i), "[UNK]") for i in ids if int(i) > 3)

    def token_to_id(self, tok):
        return self.vocab.get(tok)

    def to_json_str(self):
        return None


# Backwards-compatible alias (the notebooks call it ``Tokenizer``).
Tokenizer = WordTokenizer


def train_word_tokenizer(docs, vocab_size, min_freq):
    counter = Counter()
    for d in docs:
        counter.update(TOKEN_RE.findall(d))
    vocab = {tok: i for i, tok in enumerate(SPECIALS)}
    for tok, _ in counter.most_common(vocab_size - len(SPECIALS)):
        if counter[tok] >= min_freq:
            vocab[tok] = len(vocab)
    return WordTokenizer(vocab)


class BPETokenizer:
    """ByteLevel BPE backed by the Hugging Face ``tokenizers`` library."""

    tokenizer_type = "bpe"

    def __init__(self, auto_tokenizer):
        self.auto_tokenizer = auto_tokenizer
        self.pad_id = self._special_id("[PAD]", PAD_ID)
        self.unk_id = self._special_id("[UNK]", UNK_ID)
        self.mask_id = self._special_id("[MASK]", MASK_ID)
        self.eos_id = self._special_id("[EOS]", EOS_ID)

    def _special_id(self, tok, default):
        i = self.auto_tokenizer.token_to_id(tok)
        return int(i) if i is not None else default

    @property
    def vocab(self):
        return self.auto_tokenizer.get_vocab()

    def encode(self, text):
        return self.auto_tokenizer.encode(text, add_special_tokens=False).ids

    def encode_batch(self, texts):
        return [e.ids for e in self.auto_tokenizer.encode_batch(list(texts), add_special_tokens=False)]

    def decode(self, ids):
        return self.auto_tokenizer.decode([int(i) for i in ids])

    def token_to_id(self, tok):
        return self.auto_tokenizer.token_to_id(tok)

    def to_json_str(self):
        return self.auto_tokenizer.to_str()

    @classmethod
    def from_json_str(cls, s):
        from tokenizers import Tokenizer as HFTokenizer
        return cls(HFTokenizer.from_str(s))


def train_bpe_tokenizer(texts, vocab_size, max_chars=100_000_000):
    """Train a ByteLevel BPE (``tokenizers`` Rust trainer) on a text sample.

    ``texts`` is any iterable of strings; training stops after ~100M chars.
    Raises whatever the ``tokenizers`` library raises — callers decide
    whether to fall back to the word tokenizer (the FineWeb notebook did).
    """
    from tokenizers import Tokenizer as HFTokenizer, decoders, models, pre_tokenizers, trainers

    def text_gen():
        chars = 0
        for t in texts:
            if chars > max_chars:
                return
            chars += len(t)
            yield t

    auto = HFTokenizer(models.BPE(unk_token="[UNK]"))
    auto.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    auto.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2,
        special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False)
    auto.train_from_iterator(text_gen(), trainer=trainer)
    return BPETokenizer(auto)
