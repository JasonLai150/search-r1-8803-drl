"""Prompt templates. SEARCH_R1_TEMPLATE is the paper's Table 1, verbatim."""
from __future__ import annotations

SEARCH_R1_TEMPLATE = (
    "Answer the given question. You must conduct reasoning inside <think> and "
    "</think> first every time you get new information. After reasoning, if you "
    "find you lack some knowledge, you can call a search engine by <search> "
    "query </search>, and it will return the top searched results between "
    "<information> and </information>. You can search as many times as you "
    "want. If you find no further external knowledge needed, you can directly "
    "provide the answer inside <answer> and </answer> without detailed "
    "illustrations. For example, <answer> xxx </answer>. Question: {question}\n"
)

# Inference baselines: same answer format, no search instructions.
NO_SEARCH_TEMPLATE = (
    "Answer the given question. Provide the answer inside <answer> and "
    "</answer> without detailed illustrations. For example, <answer> xxx "
    "</answer>. Question: {question}\n"
)

RAG_TEMPLATE = (
    "Answer the given question. The top searched results are given between "
    "<information> and </information>. Provide the answer inside <answer> and "
    "</answer> without detailed illustrations. For example, <answer> xxx "
    "</answer>.\n\n<information>{passages}</information>\n\n"
    "Question: {question}\n"
)

# Algorithm 1, line 19.
RETHINK_TEXT = "My action is not correct. Let me rethink."


def build_prompt_ids(tokenizer, user_text: str) -> list[int]:
    """User message in the model's chat template, assistant turn left open."""
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer(text, add_special_tokens=False)["input_ids"]
