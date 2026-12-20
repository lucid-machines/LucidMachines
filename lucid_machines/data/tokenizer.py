"""Tokenizer loading and optional tokenizer training helpers."""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

SPECIAL_TOKENS = [
    "[PAD]",
    "[UNK]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "<|endoftext|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|start_header_id|>",
    "<|end_header_id|>",
    "<|eot_id|>",
    "<|thought|>",
    "<|end_thought|>",
    "<|tool_call|>",
    "<|tool_return|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
]


def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\u00a1"), ord("\u00ac") + 1))
        + list(range(ord("\u00ae"), ord("\u00ff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(x) for x in cs]))


class PurePythonBPETokenizer:
    def __init__(self, json_path: Union[str, Path]):
        with open(str(json_path), "r", encoding="utf-8") as f:
            data = json.load(f)
        model = data.get("model", {})
        self.vocab: Dict[str, int] = model.get("vocab", {})
        self.inv_vocab: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        raw_merges = model.get("merges", [])
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, item in enumerate(raw_merges):
            if isinstance(item, list) and len(item) == 2:
                self.bpe_ranks[tuple(item)] = rank
            elif isinstance(item, str):
                parts = tuple(item.split(" ", 1))
                if len(parts) == 2:
                    self.bpe_ranks[parts] = rank

        self.byte_encoder = bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.pat = re.compile(
            r"""'s|'t|'re|'ve|'m|'ll|'d|[^\r\n\w\s]?[a-zA-Z]+|\d{1,3}| ?[^\s\w\d]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
        )
        self.special_tokens_set = set(SPECIAL_TOKENS)

    def _get_pairs(self, word: Tuple[str, ...]):
        pairs = set()
        prev_char = word[0]
        for char in word[1:]:
            pairs.add((prev_char, char))
            prev_char = char
        return pairs

    @functools.lru_cache(maxsize=65536)
    def bpe(self, token: str) -> str:
        word = tuple(token)
        pairs = self._get_pairs(word)
        if not pairs:
            return token
        while True:
            bigram = min(pairs, key=lambda pair: self.bpe_ranks.get(pair, float("inf")))
            if bigram not in self.bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = self._get_pairs(word)
        return " ".join(word)

    def encode(self, text: str, allowed_special: str = "all"):
        bpe_tokens: List[int] = []
        for match in re.finditer(self.pat, text):
            token = match.group(0)
            if token in self.special_tokens_set and allowed_special in ("all", token):
                tid = self.vocab.get(token, self.vocab.get("[UNK]", 1))
                bpe_tokens.append(tid)
                continue
            token_bytes = "".join(self.byte_encoder[b] for b in token.encode("utf-8"))
            for bpe_token in self.bpe(token_bytes).split(" "):
                tid = self.vocab.get(bpe_token, self.vocab.get("[UNK]", 1))
                bpe_tokens.append(tid)

        class EncResult:
            def __init__(self, ids: List[int]):
                self.ids = ids

        return EncResult(bpe_tokens)

    def decode(self, ids: List[int], skip_special_tokens: bool = True) -> str:
        byte_arr = bytearray()
        for tid in ids:
            tok = self.inv_vocab.get(tid)
            if tok is None:
                continue
            if skip_special_tokens and (
                tok in self.special_tokens_set
                or (tok.startswith("<|") and tok.endswith("|>"))
                or (tok.startswith("[") and tok.endswith("]"))
            ):
                continue
            for ch in tok:
                if ch in self.byte_decoder:
                    byte_arr.append(self.byte_decoder[ch])
                else:
                    byte_arr.extend(ch.encode("utf-8"))
        return byte_arr.decode("utf-8", errors="replace")

    def decode_stream_step(self, buffer: bytearray, token_id: int) -> Tuple[bytearray, str]:
        tok = self.inv_vocab.get(token_id)
        if tok is None:
            return buffer, ""
        if tok in self.special_tokens_set:
            return buffer, ""
        for ch in tok:
            if ch in self.byte_decoder:
                buffer.append(self.byte_decoder[ch])
            else:
                buffer.extend(ch.encode("utf-8"))
        try:
            text = buffer.decode("utf-8")
            return bytearray(), text
        except UnicodeDecodeError:
            for cutoff in range(1, min(4, len(buffer)) + 1):
                try:
                    text = buffer[:-cutoff].decode("utf-8")
                    return buffer[-cutoff:], text
                except UnicodeDecodeError:
                    continue
            return buffer, ""

    def apply_chat_template(self, messages: List[Dict[str, str]], add_generation_prompt: bool = True) -> str:
        prompt_parts = ["<|begin_of_text|>"]
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            prompt_parts.append(f"<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>")
        if add_generation_prompt:
            prompt_parts.append("<|start_header_id|>assistant<|end_header_id|>\n\n")
        return "".join(prompt_parts)

    def get_vocab_size(self) -> int:
        return len(self.vocab)

    def token_to_id(self, token: str) -> Optional[int]:
        return self.vocab.get(token)

    def id_to_token(self, tid: int) -> Optional[str]:
        return self.inv_vocab.get(tid)


TriuneTokenizer = PurePythonBPETokenizer


def load_tokenizer(path: Union[str, Path]) -> Any:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Tokenizer file not found: {path}")

    # Auto-detect saved DynamicTokenizer rule tables (JSON with dynamic_id_start / merges / decomp_rules)
    if p.suffix.lower() == ".json":
        try:
            peek = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(peek, dict) and (
                "dynamic_id_start" in peek or "ngram_to_id" in peek or "decomp_rules" in peek
            ) and "model" not in peek:
                from .dynamic_tokenizer import DynamicTokenizer

                base_tok = None
                base_path = p.with_name("triune_tokenizer.json")
                if base_path.is_file() and base_path.resolve() != p.resolve():
                    base_tok = load_tokenizer(base_path)
                return DynamicTokenizer.load_rules(p, base_tokenizer=base_tok)
        except Exception:
            pass

    try:
        from tokenizers import Tokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder

        try:
            tok = Tokenizer.from_file(str(p))
            if tok.decoder is None:
                tok.decoder = ByteLevelDecoder()
            return tok
        except Exception:
            with open(str(p), "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("decoder") and data["decoder"].get("type") == "ByteLevel":
                data["decoder"] = {
                    "type": "ByteLevel",
                    "add_prefix_space": True,
                    "trim_offsets": True,
                    "use_regex": True,
                }
            tok = Tokenizer.from_str(json.dumps(data))
            if tok.decoder is None:
                tok.decoder = ByteLevelDecoder()
            return tok
    except (ImportError, Exception):
        return PurePythonBPETokenizer(p)


def build_tokenizer(
    output_path: Union[str, Path],
    *,
    vocab_size: int = 131_072,
    min_frequency: int = 2,
    target_chars: int = 5_000_000_000,
    dataset_name: str = "wikitext",
    dataset_config: Optional[str] = "wikitext-103-raw-v1",
) -> Any:
    """Train and save a BPE tokenizer directly from a dataset stream."""
    try:
        from datasets import load_dataset
        from tokenizers import Tokenizer
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel
        from tokenizers.processors import ByteLevel as ByteLevelProcessor
        from tokenizers.trainers import BpeTrainer
    except ImportError as e:
        raise RuntimeError(f"Tokenizer training requires 'tokenizers' and 'datasets' packages: {e}")

    dataset = load_dataset(dataset_name, dataset_config, split="train", streaming=True)
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=True)
    tokenizer.post_processor = ByteLevelProcessor(trim_offsets=True)
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=min_frequency, special_tokens=SPECIAL_TOKENS)
    seen = 0

    def texts():
        nonlocal seen
        for sample in dataset:
            text = sample.get("text", "")
            if not text.strip():
                continue
            seen += len(text)
            yield text
            if seen >= target_chars:
                return

    tokenizer.train_from_iterator(texts(), trainer=trainer)
    tokenizer.save(str(output_path))
    return tokenizer
