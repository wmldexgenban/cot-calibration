"""Whitespace/symbol tokenizer for the synthetic tasks.

Character-class regex tokenizer: identifiers (incl. underscore) are one token,
each DIGIT is its own token (so the answer "12" is two tokens 1,2 -- this is what
makes the answer genuinely multi-token and the single-token cancellation only
approximate), operators are single tokens. Newlines become an explicit <nl>
token so line structure survives encode/decode round-trips.
"""
from __future__ import annotations

import json
import re

SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>", "<reasoning>", "<final>", "<nl>"]
DEFAULT_SYMBOL_TOKENS = list("0123456789") + ["=", "(", ")", ",", "+", "-", "*", "/", ";", ":"]
TOKEN_PATTERN = re.compile(r"<[^>\s]+>|[A-Za-z_][A-Za-z0-9_]*|\d|[=()+\-*/,;:]|\S")


class WhitespaceTokenizer:
    def __init__(self, vocab: dict[str, int] | None = None):
        if vocab is None:
            vocab = {}
            for tok in SPECIAL_TOKENS + DEFAULT_SYMBOL_TOKENS:
                if tok not in vocab:
                    vocab[tok] = len(vocab)
        self.vocab = dict(vocab)
        self.inv = {i: t for t, i in self.vocab.items()}

    # -- ids of the special tokens --
    @property
    def pad_id(self): return self.vocab["<pad>"]
    @property
    def bos_id(self): return self.vocab["<bos>"]
    @property
    def eos_id(self): return self.vocab["<eos>"]
    @property
    def unk_id(self): return self.vocab["<unk>"]
    @property
    def reasoning_id(self): return self.vocab["<reasoning>"]
    @property
    def final_id(self): return self.vocab["<final>"]
    @property
    def nl_id(self): return self.vocab["<nl>"]
    @property
    def vocab_size(self): return len(self.vocab)

    def _normalize(self, text: str) -> list[str]:
        toks: list[str] = []
        for line in text.split("\n"):
            line = line.strip()
            if line:
                toks.extend(TOKEN_PATTERN.findall(line))
            toks.append("<nl>")
        if toks and toks[-1] == "<nl>":
            toks.pop()
        return toks

    def build_vocab(self, texts) -> None:
        for text in texts:
            for tok in self._normalize(text):
                if tok not in self.vocab:
                    self.vocab[tok] = len(self.vocab)
        self.inv = {i: t for t, i in self.vocab.items()}

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids = [self.vocab.get(t, self.unk_id) for t in self._normalize(text)]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def decode(self, ids, skip_special: bool = False) -> str:
        toks = [self.inv.get(int(i), "<unk>") for i in ids]
        lines, cur = [], []
        for t in toks:
            if t == "<nl>":
                lines.append(cur); cur = []
            elif skip_special and t in SPECIAL_TOKENS:
                continue
            else:
                cur.append(t)
        lines.append(cur)
        out = []
        for line in lines:
            s = " ".join(line)
            s = re.sub(r"(?<=\d) (?=\d)", "", s)          # merge digit tokens: 1 2 -> 12
            s = re.sub(r"([A-Za-z_]) \(", r"\1(", s)       # name ( -> name(
            s = re.sub(r"\( ", "(", s)
            s = re.sub(r" \)", ")", s)
            s = re.sub(r" ,", ",", s)
            out.append(s)
        return "\n".join(out)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.vocab, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))
