"""Tokenisers behind one small interface, with character offsets for every token.

Offsets are what connect a record's field spans to token positions, so the
evals can ask "did the model predict every token of this ID?".
"""

from __future__ import annotations

from typing import Protocol


class Encoder(Protocol):
    eos_id: int
    pad_id: int
    vocab_size: int

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Token ids and the (start, end) character range of each token, no special tokens."""
        ...

    def decode(self, ids: list[int]) -> str:
        """Text of the ids, special tokens dropped."""
        ...


class CharEncoder:
    """One token per character. For tests: no download, and the offsets are obvious."""

    vocab_size = 258
    eos_id = 256
    pad_id = 257

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        return [min(ord(c), 255) for c in text], [(i, i + 1) for i in range(len(text))]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids if i < 256)


class HFEncoder:
    def __init__(self, name: str, revision: str | None = None):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name, revision=revision)
        if not self.tok.is_fast:
            raise ValueError(f"{name}: need a fast tokenizer for offsets")
        self.eos_id = self.tok.eos_token_id
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.eos_id
        self.vocab_size = len(self.tok)

    def encode(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        e = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return e["input_ids"], [tuple(o) for o in e["offset_mapping"]]

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def span_tokens(offsets: list[tuple[int, int]], start: int, end: int) -> list[int]:
    """Indices of the tokens that overlap the character range [start, end)."""
    return [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
