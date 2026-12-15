"""Caption text: cleaning, tokenizing and the word vocabulary.

Each CUB image comes with 10 human captions in one ``description`` field,
separated by newlines. Captions are lowercased and split into words made of
letters only, so punctuation and digits are dropped ("Bird's" -> "bird", "s").
The metrics compare these same tokens, so cleaning never changes a score.
"""
import json
import re
from collections import Counter
from pathlib import Path

_WORD = re.compile(r"[a-z]+")

PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"


def split_captions(description):
    """The ``description`` field -> list of non-empty caption strings."""
    return [line.strip() for line in str(description).split("\n") if line.strip()]


def tokenize(caption):
    return _WORD.findall(caption.lower())


class Vocabulary:
    """Word <-> id mapping. Ids 0-3 are the special tokens."""

    pad_id, start_id, end_id, unk_id = 0, 1, 2, 3

    def __init__(self, words):
        self.itos = [PAD, START, END, UNK] + list(words)
        self.stoi = {word: i for i, word in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists, min_freq):
        """Keep words seen at least ``min_freq`` times; rarer words become ``<unk>``."""
        counts = Counter(word for tokens in token_lists for word in tokens)
        words = sorted((w for w, c in counts.items() if c >= min_freq), key=lambda w: (-counts[w], w))
        return cls(words)

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, max_len):
        """``<start> w1 .. wn <end>`` as ids, keeping at most ``max_len`` words."""
        ids = [self.stoi.get(word, self.unk_id) for word in tokens[:max_len]]
        return [self.start_id] + ids + [self.end_id]

    def decode(self, ids):
        """Ids -> words, stopping at the first ``<end>``; ``<start>``/``<pad>`` are skipped."""
        words = []
        for i in ids:
            i = int(i)
            if i == self.end_id:
                break
            if i not in (self.start_id, self.pad_id):
                words.append(self.itos[i])
        return words

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.itos}, f, indent=0)

    @classmethod
    def from_itos(cls, itos):
        assert itos[:4] == [PAD, START, END, UNK], "unexpected special tokens"
        return cls(itos[4:])
