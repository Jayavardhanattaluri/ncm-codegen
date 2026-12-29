"""Byte-level BPE tokenizer for Python code with exact UTF-8 round-tripping."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, processors

SPECIAL_TOKENS = ["<|endoftext|>", "<|pad|>", "<|mask|>"]
EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
MASK_TOKEN = "<|mask|>"


class CodeTokenizer:
    """Thin wrapper around HuggingFace `tokenizers` for code."""

    def __init__(self, tokenizer: Tokenizer):
        self._tok = tokenizer
        self.eos_id = int(tokenizer.token_to_id(EOS_TOKEN))
        self.pad_id = int(tokenizer.token_to_id(PAD_TOKEN))
        self.mask_id = int(tokenizer.token_to_id(MASK_TOKEN))
        self.vocab_size = int(tokenizer.get_vocab_size())

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = 4096,
        min_frequency: int = 2,
        save_path: str | Path | None = None,
    ) -> "CodeTokenizer":
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        # Mask/pad are ordinary special tokens; no automatic post-processing is added.
        tok.post_processor = processors.ByteLevel(trim_offsets=False)
        trainer = trainers.BpeTrainer(
            vocab_size=int(vocab_size),
            min_frequency=int(min_frequency),
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator((t for t in texts if t), trainer=trainer)
        # The trained vocabulary may be smaller than the requested cap when the
        # corpus is small; that is fine (we never pad with reserved tokens, which
        # would otherwise be decodable into stray text). All models size their
        # embeddings using `tokenizer.vocab_size`.
        obj = cls(tok)
        if save_path is not None:
            obj.save(save_path)
        return obj

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "CodeTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = self._tok.encode(text, add_special_tokens=False).ids
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: Sequence[int], skip_special: bool = True) -> str:
        ids = list(map(int, ids))
        if skip_special:
            special = {self.eos_id, self.pad_id, self.mask_id}
            ids = [i for i in ids if i not in special]
        return self._tok.decode(ids, skip_special_tokens=False)

    def encode_fixed(
        self,
        text: str,
        length: int,
        pad_id: int | None = None,
        add_eos: bool = False,
        pad_right: bool = True,
        eos_on_truncate: bool = False,
    ) -> list[int]:
        """Encode and pad/truncate to a fixed length.

        For target code, `eos_on_truncate=False` keeps a hard length cap without
        pretending the truncated code ended; callers should filter too-long code.
        """
        pad = self.pad_id if pad_id is None else int(pad_id)
        ids = self.encode(text)
        if add_eos:
            ids = ids[: max(0, length - 1)] + [self.eos_id]
        else:
            ids = ids[:length]
        if len(ids) < length:
            pad_n = length - len(ids)
            ids = ids + [pad] * pad_n if pad_right else [pad] * pad_n + ids
        return ids

    def metadata(self) -> dict:
        return {
            "type": "byte_level_bpe",
            "vocab_size": self.vocab_size,
            "eos_id": self.eos_id,
            "pad_id": self.pad_id,
            "mask_id": self.mask_id,
            "special_tokens": SPECIAL_TOKENS,
        }


def save_tokenizer_meta(tok: CodeTokenizer, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tok.metadata(), indent=2), encoding="utf-8")
