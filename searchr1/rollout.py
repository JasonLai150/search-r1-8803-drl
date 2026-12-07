"""Multi-turn rollouts with a search engine (after the paper's Algorithm 1).

A trajectory is a prompt plus a list of token segments. Each segment is
either written by the model (an action) or inserted by the environment (an
observation: retrieved passages, or the rethink message). The loss mask is
read straight off those flags in `Trajectory.loss_mask`: this is the paper's
retrieved-token masking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Protocol

from .data import Example
from .em import extract_answer
from .prompts import RETHINK_TEXT, build_prompt_ids
from .retriever import format_passages

STOP_STRINGS = ["</search>", "</answer>"]
_SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)


@dataclass
class Segment:
    ids: list[int]
    is_model: bool  # True: sampled from the policy. False: environment text.


@dataclass
class Trajectory:
    example: Example
    prompt_ids: list[int]
    segments: list[Segment] = field(default_factory=list)
    n_search: int = 0  # searches that were executed
    n_invalid: int = 0  # chunks that were neither a search nor an answer
    answer: str | None = None
    done: bool = False
    stop_reason: str = ""  # answer | budget | overflow

    def input_ids(self) -> list[int]:
        ids = list(self.prompt_ids)
        for seg in self.segments:
            ids.extend(seg.ids)
        return ids

    def loss_mask(self, mask_retrieved: bool = True) -> list[int]:
        """1 where the token takes part in the policy and KL losses.

        With mask_retrieved (the paper's setting) that is exactly the tokens
        the model generated. Retrieved passages and other environment text
        are observations, not actions, and get 0. Without it (the ablation)
        everything after the prompt gets 1.
        """
        mask = [0] * len(self.prompt_ids)
        for seg in self.segments:
            keep = 1 if (seg.is_model or not mask_retrieved) else 0
            mask.extend([keep] * len(seg.ids))
        return mask

    def model_token_count(self) -> int:
        return sum(len(s.ids) for s in self.segments if s.is_model)


def parse_action(text: str) -> tuple[str, str | None]:
    """Classify one generated chunk: ('answer', a), ('search', q) or ('invalid', None)."""
    answer = extract_answer(text)
    if answer is not None:
        return "answer", answer
    queries = _SEARCH_RE.findall(text)
    if queries and queries[-1].strip():
        return "search", queries[-1].strip()
    return "invalid", None


class Generator(Protocol):
    def generate(self, contexts: list[list[int]], sample: bool) -> list[tuple[list[int], bool]]:
        """For each context, the newly generated token ids and whether the
        model ended its turn with an end-of-sequence token (included in the
        ids when it did)."""


def trim_generated(row: list[int], eos_ids: set[int], decode) -> tuple[list[int], bool]:
    """Cut one row of batched generate() output down to what the model wrote.

    Rows that finish early are padded, and the pad id is usually also an
    end-of-sequence id, so "first EOS-like token" alone cannot tell a real
    EOS from padding. If the text before it already contains a stop string,
    generation was stopped by that string and what follows is padding.
    """
    cut = next((i for i, tok in enumerate(row) if tok in eos_ids), len(row))
    ids = row[:cut]
    if cut == len(row):
        return ids, False
    if any(stop in decode(ids) for stop in STOP_STRINGS):
        return ids, False
    return row[: cut + 1], True


def _encode(tokenizer, text: str) -> list[int]:
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def rethink_turn_text(tokenizer, eos_text: str) -> str:
    """The rethink message as a new user turn plus a fresh assistant header.

    Used when the model closed its turn without answering, so that what
    follows the EOS token is still well-formed chat. Derived from the
    tokenizer's own chat template rather than hard-coded markers.
    """
    history = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "R"}]
    before = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=False)
    after = tokenizer.apply_chat_template(
        history + [{"role": "user", "content": RETHINK_TEXT}],
        tokenize=False,
        add_generation_prompt=True,
    )
    if not after.startswith(before) or "R" not in before:
        return f"\n{RETHINK_TEXT}\n"
    turn_end = before[before.rindex("R") + 1 :]  # e.g. "<|im_end|>\n"
    if turn_end.startswith(eos_text):
        turn_end = turn_end[len(eos_text) :]  # the model already wrote it
    return turn_end + after[len(before) :]


def run_rollouts(
    generator: Generator,
    tokenizer,
    retriever,
    examples: list[Example],
    template: str,
    cfg,
    sample: bool,
    passages_for_prompt: bool = False,
) -> list[Trajectory]:
    """Roll out one trajectory per example, all in parallel.

    Budget: `cfg.max_search_actions` chunks in which a search is executed if
    asked for, then one final chunk in which only an answer counts.
    """
    if passages_for_prompt:  # naive RAG: retrieve once, up front
        hits = retriever.search([ex.question for ex in examples], cfg.top_k)
        users = [
            template.format(question=ex.question, passages=format_passages(h))
            for ex, h in zip(examples, hits)
        ]
    else:
        users = [template.format(question=ex.question) for ex in examples]
    trajs = [Trajectory(ex, build_prompt_ids(tokenizer, u)) for ex, u in zip(examples, users)]

    plain_rethink = _encode(tokenizer, f"\n{RETHINK_TEXT}\n")
    max_context = cfg.max_seq_len - cfg.max_new_tokens_per_turn

    for action in range(cfg.max_search_actions + 1):
        final_turn = action == cfg.max_search_actions
        active = []
        for t in trajs:
            if t.done:
                continue
            if len(t.input_ids()) > max_context:
                t.done, t.stop_reason = True, "overflow"
            else:
                active.append(t)
        if not active:
            break

        outputs = generator.generate([t.input_ids() for t in active], sample)
        searching: list[tuple[Trajectory, str]] = []
        for t, (new_ids, ended_with_eos) in zip(active, outputs):
            t.segments.append(Segment(list(new_ids), is_model=True))
            kind, payload = parse_action(tokenizer.decode(new_ids, skip_special_tokens=True))
            if kind == "answer":
                t.answer, t.done, t.stop_reason = payload, True, "answer"
            elif final_turn:
                t.done, t.stop_reason = True, "budget"
            elif kind == "search":
                searching.append((t, payload))
            else:
                t.n_invalid += 1
                if ended_with_eos:
                    eos_text = tokenizer.decode(new_ids[-1:], skip_special_tokens=False)
                    env = _encode(tokenizer, rethink_turn_text(tokenizer, eos_text))
                else:
                    env = plain_rethink
                t.segments.append(Segment(list(env), is_model=False))

        if searching:
            results = retriever.search([q for _, q in searching], cfg.top_k)
            for (t, _), passages in zip(searching, results):
                t.n_search += 1
                info = f"\n\n<information>{format_passages(passages)}</information>\n\n"
                t.segments.append(Segment(_encode(tokenizer, info), is_model=False))

    return trajs


def generation_batches(lengths: list[int], max_count: int, token_budget: int) -> list[list[int]]:
    """Group sequences of similar length for generate(): at most max_count
    per batch, and padded size (longest length x count) within token_budget,
    so memory stays bounded as contexts grow. A sequence longer than the
    budget gets a batch of its own."""
    batches: list[list[int]] = []
    for i in sorted(range(len(lengths)), key=lambda i: lengths[i]):
        if batches and len(batches[-1]) < max_count and (len(batches[-1]) + 1) * lengths[i] <= token_budget:
            batches[-1].append(i)
        else:
            batches.append([i])
    return batches


class HFGenerator:
    """Batched generation with Hugging Face `generate`, one chunk per call."""

    def __init__(self, model, tokenizer, cfg):
        self.model, self.tokenizer, self.cfg = model, tokenizer, cfg
        eos = model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos or [])
        self.eos_ids = set(eos) | {tokenizer.eos_token_id}
        self.eos_ids.discard(None)
        self.pad_id = tokenizer.pad_token_id
        if self.pad_id is None:
            self.pad_id = tokenizer.eos_token_id

    def generate(self, contexts: list[list[int]], sample: bool) -> list[tuple[list[int], bool]]:
        import torch

        from .modeling import autocast_ctx

        device = next(self.model.parameters()).device
        decode = lambda ids: self.tokenizer.decode(ids, skip_special_tokens=False)  # noqa: E731
        # Pinned explicitly: the generation config shipped with Qwen sets
        # top_k, top_p, temperature and a repetition penalty. Any of them
        # would make the sampling distribution differ from the model's
        # softmax, and the policy-gradient ratio would be wrong.
        kwargs = dict(
            max_new_tokens=self.cfg.max_new_tokens_per_turn,
            do_sample=sample,
            repetition_penalty=1.0,
            stop_strings=STOP_STRINGS,
            tokenizer=self.tokenizer,
            pad_token_id=self.pad_id,
            eos_token_id=sorted(self.eos_ids),
        )
        if sample:
            kwargs.update(temperature=1.0, top_p=1.0, top_k=0)
        results: list = [None] * len(contexts)
        was_training = self.model.training
        self.model.eval()
        try:
            for batch in generation_batches(
                [len(c) + self.cfg.max_new_tokens_per_turn for c in contexts],
                self.cfg.gen_batch_size, self.cfg.gen_token_budget,
            ):
                width = max(len(contexts[i]) for i in batch)
                input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
                attention = torch.zeros((len(batch), width), dtype=torch.long)
                for row, i in enumerate(batch):  # left padding
                    n = len(contexts[i])
                    input_ids[row, width - n :] = torch.tensor(contexts[i], dtype=torch.long)
                    attention[row, width - n :] = 1
                with torch.no_grad(), autocast_ctx(device):
                    out = self.model.generate(
                        input_ids=input_ids.to(device),
                        attention_mask=attention.to(device),
                        **kwargs,
                    )
                for row, i in enumerate(batch):
                    results[i] = trim_generated(out[row, width:].tolist(), self.eos_ids, decode)
        finally:
            self.model.train(was_training)
        return results
