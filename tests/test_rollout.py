import pytest

from fakes import EOS, PAD, CharTokenizer, ScriptedGenerator
from searchr1.config import Config
from searchr1.data import Example
from searchr1.prompts import RAG_TEMPLATE, RETHINK_TEXT, SEARCH_R1_TEMPLATE
from searchr1.retriever import BM25Retriever
from searchr1.rollout import generation_batches, parse_action, run_rollouts, trim_generated

CORPUS = [
    {"title": "Curious (fragrance)", "text": "Curious is a fragrance by Britney Spears."},
    {"title": "Britney Spears", "text": "Spears was born in McComb, Mississippi."},
    {"title": "Dogs", "text": "Dogs are great pets."},
]
Q1 = "Curious is a fragrance by a singer born where?"
Q2 = "Are dogs great pets?"
SEARCH_1 = "<think>who made it</think><search> Curious fragrance </search>"
SEARCH_2 = "<think>where born</think><search> Britney Spears born </search>"
ANSWER = "<think>done</think><answer> McComb, Mississippi </answer>"
INFO_1 = '\n\n<information>Doc 1(Title: "Curious (fragrance)") Curious is a fragrance by Britney Spears.</information>\n\n'
INFO_2 = '\n\n<information>Doc 1(Title: "Britney Spears") Spears was born in McComb, Mississippi.</information>\n\n'

tok = CharTokenizer()


def ex(question, qid="q"):
    return Example(id=qid, question=question, answers=["McComb, Mississippi"], qtype="bridge", dataset="hotpotqa")


def cfg(**kw):
    base = dict(top_k=1, max_search_actions=4, max_new_tokens_per_turn=50, max_seq_len=100_000)
    base.update(kw)
    return Config(**base)


@pytest.fixture(scope="module")
def retriever():
    return BM25Retriever(CORPUS)


def rollout(retriever, scripts, examples=None, template=SEARCH_R1_TEMPLATE, **kw):
    passages_for_prompt = kw.pop("passages_for_prompt", False)
    gen = ScriptedGenerator(tok, scripts)
    examples = examples or [ex(q) for q in scripts]
    trajs = run_rollouts(gen, tok, retriever, examples, template, cfg(**kw), sample=True,
                         passages_for_prompt=passages_for_prompt)
    return trajs, gen


def split_by_mask(traj, mask_retrieved=True):
    ids, mask = traj.input_ids(), traj.loss_mask(mask_retrieved)
    assert len(ids) == len(mask)
    n = len(traj.prompt_ids)
    assert mask[:n] == [0] * n
    model = tok.decode([i for i, m in zip(ids[n:], mask[n:]) if m == 1])
    env = tok.decode([i for i, m in zip(ids[n:], mask[n:]) if m == 0])
    return model, env


# --- parse_action -----------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("<think>x</think><search> who is x </search>", ("search", "who is x")),
    ("<answer> Paris </answer>", ("answer", "Paris")),
    ("<search>a\nb</search>", ("search", "a\nb")),
    ("<search>   </search>", ("invalid", None)),
    ("<search> never closed", ("invalid", None)),
    ("</search>", ("invalid", None)),
    ("just talking", ("invalid", None)),
    ("", ("invalid", None)),
])
def test_parse_action(text, expected):
    assert parse_action(text) == expected


# --- trim_generated ---------------------------------------------------------

def enc(s):
    return tok(s)["input_ids"]


def test_trim_stop_string_then_padding_is_not_an_eos():
    row = enc("<search> q </search>") + [EOS, EOS, EOS]  # pad id doubles as EOS
    assert trim_generated(row, {EOS}, tok.decode) == (enc("<search> q </search>"), False)


def test_trim_real_eos_is_kept():
    row = enc("I think it is Paris.") + [EOS, PAD, PAD]
    assert trim_generated(row, {EOS, PAD}, tok.decode) == (enc("I think it is Paris.") + [EOS], True)


def test_trim_no_stop_at_all():
    row = enc("<think> still thinking")
    assert trim_generated(row, {EOS}, tok.decode) == (row, False)


def test_trim_stop_string_split_inside_last_token_without_padding():
    row = enc("<answer> x </answer>")
    assert trim_generated(row, {EOS}, tok.decode) == (row, False)


def test_trim_immediate_eos():
    assert trim_generated([EOS, PAD], {EOS, PAD}, tok.decode) == ([EOS], True)


# --- run_rollouts -----------------------------------------------------------

def test_search_then_answer(retriever):
    (t,), gen = rollout(retriever, {Q1: [SEARCH_1, SEARCH_2, ANSWER]})
    assert (t.n_search, t.n_invalid, t.answer, t.done, t.stop_reason) == (
        2, 0, "McComb, Mississippi", True, "answer")
    assert [s.is_model for s in t.segments] == [True, False, True, False, True]
    # The second and third calls saw the retrieved passages.
    assert gen.calls[1][0].endswith(SEARCH_1 + INFO_1)
    assert gen.calls[2][0].endswith(SEARCH_1 + INFO_1 + SEARCH_2 + INFO_2)


def test_mask_is_one_exactly_on_model_tokens(retriever):
    (t,), _ = rollout(retriever, {Q1: [SEARCH_1, SEARCH_2, ANSWER]})
    model, env = split_by_mask(t)
    assert model == SEARCH_1 + SEARCH_2 + ANSWER  # closing tags included
    assert env == INFO_1 + INFO_2
    assert sum(t.loss_mask()) == t.model_token_count() == len(SEARCH_1 + SEARCH_2 + ANSWER)


def test_mask_off_covers_everything_after_the_prompt(retriever):
    (t,), _ = rollout(retriever, {Q1: [SEARCH_1, ANSWER]})
    model, env = split_by_mask(t, mask_retrieved=False)
    assert model == SEARCH_1 + INFO_1 + ANSWER and env == ""


def test_prompt_is_the_paper_template_in_chat_format(retriever):
    (t,), _ = rollout(retriever, {Q1: [ANSWER]})
    prompt = tok.decode(t.prompt_ids)
    assert prompt == "<|im_start|>user\n" + SEARCH_R1_TEMPLATE.format(question=Q1) + "<|im_end|>\n<|im_start|>assistant\n"


def test_four_searches_then_final_answer(retriever):
    (t,), gen = rollout(retriever, {Q1: [SEARCH_1] * 4 + [ANSWER]})
    assert (t.n_search, t.answer, t.stop_reason) == (4, "McComb, Mississippi", "answer")
    assert len(gen.calls) == 5


def test_search_in_the_final_turn_is_not_executed(retriever):
    (t,), gen = rollout(retriever, {Q1: [SEARCH_1] * 5 + ["never used"]})
    assert (t.n_search, t.answer, t.done, t.stop_reason) == (4, None, True, "budget")
    assert len(gen.calls) == 5
    assert t.segments[-1].is_model  # no information block after the last chunk
    assert sum(not s.is_model for s in t.segments) == 4


def test_invalid_action_gets_the_rethink_text_and_uses_an_action(retriever):
    (t,), _ = rollout(retriever, {Q1: ["Hmm, let me see.", ANSWER]})
    assert (t.n_search, t.n_invalid, t.answer) == (0, 1, "McComb, Mississippi")
    model, env = split_by_mask(t)
    assert env == f"\n{RETHINK_TEXT}\n"
    assert model == "Hmm, let me see." + ANSWER


def test_empty_query_is_invalid(retriever):
    (t,), _ = rollout(retriever, {Q1: ["<search>  </search>", ANSWER]})
    assert (t.n_search, t.n_invalid) == (0, 1)


def test_query_with_no_hits_still_counts_as_a_search(retriever):
    (t,), _ = rollout(retriever, {Q1: ["<search> zzzz qqqq </search>", ANSWER]})
    assert t.n_search == 1
    _, env = split_by_mask(t)
    assert env == "\n\n<information>No results found.</information>\n\n"


def test_eos_without_answer_opens_a_new_chat_turn(retriever):
    (t,), gen = rollout(retriever, {Q1: [("It is McComb.", True), ANSWER]})
    assert (t.n_invalid, t.answer) == (1, "McComb, Mississippi")
    first = t.segments[0]
    assert first.is_model and first.ids[-1] == EOS  # the EOS was the model's choice
    assert tok.decode(t.segments[1].ids) == (
        f"\n<|im_start|>user\n{RETHINK_TEXT}<|im_end|>\n<|im_start|>assistant\n")
    assert t.segments[1].is_model is False
    assert gen.calls[1][0].endswith(
        f"It is McComb.<|im_end|>\n<|im_start|>user\n{RETHINK_TEXT}<|im_end|>\n<|im_start|>assistant\n")


def test_truncated_mid_tag_chunk_is_invalid_and_mask_stays_exact(retriever):
    cut = "<think>hmm</think><sear"
    (t,), _ = rollout(retriever, {Q1: [cut, ANSWER]})
    model, env = split_by_mask(t)
    assert (t.n_search, t.n_invalid) == (0, 1)
    assert model == cut + ANSWER and env == f"\n{RETHINK_TEXT}\n"


def test_no_search_actions_gives_one_answer_only_chunk(retriever):
    (t,), gen = rollout(retriever, {Q1: [SEARCH_1, "never used"]}, max_search_actions=0)
    assert (t.n_search, t.answer, t.stop_reason, len(gen.calls)) == (0, None, "budget", 1)
    (t,), gen = rollout(retriever, {Q1: [ANSWER]}, max_search_actions=0)
    assert (t.answer, len(gen.calls)) == ("McComb, Mississippi", 1)


def test_overlong_context_ends_the_trajectory(retriever):
    prompt_len = len(tok.apply_chat_template(
        [{"role": "user", "content": SEARCH_R1_TEMPLATE.format(question=Q1)}],
        add_generation_prompt=True))
    # Room for the first chunk only: after the information block it overflows.
    limit = prompt_len + 50 + 10
    (t,), gen = rollout(retriever, {Q1: [SEARCH_1, "never used"]}, max_seq_len=limit)
    assert (t.done, t.stop_reason, t.answer, t.n_search) == (True, "overflow", None, 1)
    assert len(gen.calls) == 1


def test_trajectories_in_a_batch_advance_independently(retriever):
    trajs, gen = rollout(
        retriever,
        {Q1: [SEARCH_1, SEARCH_2, ANSWER], Q2: ["<answer> yes </answer>"]},
    )
    a, b = trajs
    assert (a.n_search, a.answer) == (2, "McComb, Mississippi")
    assert (b.n_search, b.answer) == (0, "yes")
    assert [len(c) for c in gen.calls] == [2, 1, 1]  # the finished one drops out


def test_rag_prompt_carries_the_top_passages(retriever):
    (t,), gen = rollout(retriever, {Q2: ["<answer> yes </answer>"]}, template=RAG_TEMPLATE,
                        max_search_actions=0, passages_for_prompt=True)
    assert '<information>Doc 1(Title: "Dogs") Dogs are great pets.</information>' in tok.decode(t.prompt_ids)
    assert t.answer == "yes" and t.n_search == 0


# --- generation batches -----------------------------------------------------

def test_generation_batches_respect_count_and_token_budget():
    lengths = [900, 100, 120, 110, 4000, 950, 105, 3000]
    batches = generation_batches(lengths, max_count=3, token_budget=2000)
    assert sorted(i for b in batches for i in b) == list(range(len(lengths)))
    for b in batches:
        assert len(b) <= 3
        assert len(b) == 1 or len(b) * max(lengths[i] for i in b) <= 2000
    assert [4] in batches and [7] in batches  # longer than the budget: alone
    assert batches[0] == [1, 6, 3]  # shortest first, similar lengths together


def test_generation_batches_without_a_binding_budget_are_plain_chunks():
    assert [len(b) for b in generation_batches([10] * 7, max_count=3, token_budget=10**9)] == [3, 3, 1]
    assert generation_batches([], 3, 100) == []
