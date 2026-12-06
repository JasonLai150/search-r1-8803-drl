"""Test doubles: a character-level tokenizer and a scripted generator."""
import re

SPECIALS = {"<|im_start|>": 2_000_001, "<|im_end|>": 2_000_002, "<|pad|>": 2_000_003}
_ID_TO_SPECIAL = {v: k for k, v in SPECIALS.items()}
_SPLIT = re.compile("(" + "|".join(re.escape(s) for s in SPECIALS) + ")")
EOS = SPECIALS["<|im_end|>"]
PAD = SPECIALS["<|pad|>"]


class CharTokenizer:
    """One token per character, plus chat special tokens. Enough to check
    token-level bookkeeping exactly."""

    eos_token_id = EOS
    pad_token_id = PAD

    def __call__(self, text, add_special_tokens=False):
        ids = []
        for part in _SPLIT.split(text):
            if part in SPECIALS:
                ids.append(SPECIALS[part])
            else:
                ids.extend(ord(c) for c in part)
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=False):
        out = []
        for i in ids:
            if i in _ID_TO_SPECIAL:
                if not skip_special_tokens:
                    out.append(_ID_TO_SPECIAL[i])
            else:
                out.append(chr(i))
        return "".join(out)

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text


class ScriptedGenerator:
    """Plays back fixed chunks per question. A chunk is a string, or
    (string, True) when the model should end its turn with EOS."""

    def __init__(self, tokenizer, scripts: dict):
        self.tok = tokenizer
        self.scripts = {q: list(chunks) for q, chunks in scripts.items()}
        self.calls = []  # list of context texts, one list per generate() call

    def generate(self, contexts, sample):
        texts = [self.tok.decode(c) for c in contexts]
        self.calls.append(texts)
        out = []
        for text in texts:
            question = next(q for q in self.scripts if q in text)
            chunk = self.scripts[question].pop(0)
            eos = False
            if isinstance(chunk, tuple):
                chunk, eos = chunk
            ids = self.tok(chunk)["input_ids"]
            out.append((ids + [EOS], True) if eos else (ids, False))
        return out
