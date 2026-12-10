import math
import subprocess
import sys

import pytest

from searchr1.analysis import (
    agreement, answer_stats, behaviour_stats, break_even_lambda, em_on_reference_answered,
    first_steps_mean, gold_retrieved, last_steps_mean, moving_average_range, one_search_each,
    parse_rollouts, sample_em, split_by_search, word_overlap,
)


def rec(i, em, answered=True, n_search=1, qtype="bridge", prediction="x"):
    return {"id": str(i), "em": em, "answered": answered, "n_search": n_search, "qtype": qtype,
            "prediction": prediction if answered else None, "model_tokens": 10}


def test_answer_stats_separates_missing_tags_from_wrong_answers():
    records = [rec(0, 1.0, prediction="Paris"), rec(1, 0.0, prediction="New York City"),
               rec(2, 0.0, answered=False), rec(3, 0.0, answered=False, qtype="comparison")]
    s = answer_stats(records)
    assert s["n"] == 4 and s["answered_rate"] == 0.5
    assert s["em"] == 0.25 and s["em_answered"] == 0.5
    assert s["answer_words"] == 2.0  # unanswered questions have no answer length
    assert answer_stats(records, "comparison")["answered_rate"] == 0.0
    assert math.isnan(answer_stats(records, "comparison")["em_answered"])


def test_em_on_reference_answered_scores_both_on_the_same_questions():
    reference = [rec(0, 1.0), rec(1, 0.0), rec(2, 0.0, answered=False)]
    trained = [rec(0, 0.0), rec(1, 1.0), rec(2, 1.0)]  # question 2 is left out: the reference skipped it
    assert em_on_reference_answered(reference, trained) == ([1.0, 0.0], [0.0, 1.0])
    with pytest.raises(ValueError):
        em_on_reference_answered(reference, list(reversed(trained)))


def test_split_by_search():
    records = [rec(0, 1.0, n_search=1), rec(1, 0.0, n_search=2), rec(2, 1.0, n_search=0),
               rec(3, 1.0, n_search=0, qtype="comparison")]
    assert split_by_search(records, "bridge") == {"n_searched": 2, "em_searched": 0.5,
                                                  "n_skipped": 1, "em_skipped": 1.0}


def test_break_even_lambda():
    # one search: 0.4·(1 − λ); skipping: 0.3; equal at λ = 0.25
    assert break_even_lambda(0.4, 0.3) == pytest.approx(0.25)
    assert break_even_lambda(0.3, 0.4) == 0.0  # searching never helps
    assert break_even_lambda(0.3, 0.0) == 1.0  # nothing is right without the search
    assert math.isnan(break_even_lambda(0.0, 0.0))
    assert math.isnan(break_even_lambda(0.3, float("nan")))


def test_agreement_normalizes_answers_and_counts_two_missing_answers_as_the_same():
    a = [rec(0, 1.0, prediction="The Beatles"), rec(1, 0.0, prediction="1963"), rec(2, 0.0, answered=False)]
    b = [rec(0, 1.0, prediction="beatles"), rec(1, 1.0, prediction="1964"), rec(2, 0.0, answered=False)]
    assert agreement(a, b) == {"same_answer": 2 / 3, "same_em": 2 / 3}
    with pytest.raises(ValueError):
        agreement(a, list(reversed(b)))


def test_one_search_each_needs_every_rollout_at_exactly_one():
    assert one_search_each({"search_rate": 1.0, "searches": 1.0})
    assert not one_search_each({"search_rate": 0.9, "searches": 1.0})  # some 0s and some 2s
    assert not one_search_each({"search_rate": 1.0, "searches": 1.2})


def test_step_means_and_moving_average_range():
    rows = [{"x": float(i)} for i in range(20)]
    assert first_steps_mean(rows, "x", 2) == 0.5 and last_steps_mean(rows, "x", 2) == 18.5
    # windows of 10 inside the last 12 steps end at steps 17, 18 and 19
    assert moving_average_range(rows, "x", width=10, last=12) == (12.5, 14.5)
    # a run shorter than `last` uses every full window
    assert moving_average_range(rows[:11], "x", width=10, last=60) == (4.5, 5.5)


ROLLOUTS = """### question: Which band did the co-writer of Happily debut with?
### gold: ['White Eskimo'] | predicted: 'Harry Styles' | reward: 0.0 | searches: 1 | type: bridge | stop: answer
--- MODEL ---
<search> Which band did the co-writer of Happily debut with? </search>

--- ENV (masked) ---


<information>Doc 1(Title: "Harry Styles") He made his debut as a singer with his band White Eskimo.</information>


--- MODEL ---
<answer> Harry Styles </answer>

================================================================================

### question: Are Oasis and Blur both British bands?
### gold: ['yes'] | predicted: 'yes | no' | reward: 0.5 | searches: 0 | type: comparison | stop: answer
--- MODEL ---
<think> Both are from England. </think>
<answer> yes </answer>

================================================================================
"""


def test_parse_rollouts_reads_the_training_sample_format():
    a, b = parse_rollouts(ROLLOUTS, step=150)
    assert (a["step"], a["qtype"], a["n_search"], a["reward"], a["gold"]) == (150, "bridge", 1, 0.0, ["White Eskimo"])
    assert a["queries"] == ["Which band did the co-writer of Happily debut with?"]
    assert "White Eskimo" in a["env_text"] and "White Eskimo" not in a["model_text"]
    assert a["thoughts"] == [] and b["thoughts"] == ["Both are from England."]
    # a '|' inside the predicted answer does not shift the fixed fields
    assert (b["reward"], b["n_search"], b["qtype"], b["stop"]) == (0.5, 0, "comparison", "answer")


def test_sample_em_is_recomputed_from_the_answer():
    a, b = parse_rollouts(ROLLOUTS, step=1)
    assert (sample_em(a), sample_em(b)) == (0.0, 1.0)  # b's logged reward is 0.5, its EM is 1


def test_gold_retrieved_matches_whole_words_and_ignores_markup():
    a, b = parse_rollouts(ROLLOUTS, step=1)
    assert gold_retrieved(a)  # 'Eskimo.</information>' still contains 'Eskimo'
    assert not gold_retrieved(b)
    a["gold"] = ["Eski"]
    assert not gold_retrieved(a)


def test_word_overlap_goes_one_way():
    question = "Which band did the co-writer of Happily debut with?"
    assert word_overlap("Happily co-writer", question) == 1.0  # every query word is in the question
    assert word_overlap(question, "Happily co-writer") == 0.25  # but it covers 2 of the question's 8 words
    assert word_overlap("", question) == 0.0


def test_behaviour_stats():
    s = behaviour_stats(parse_rollouts(ROLLOUTS, step=150))
    assert (s["n"], s["questions"], s["max_searches"]) == (2, 2, 1)
    assert s["search_rate"] == 0.5 and s["think_rate"] == 0.5 and s["em"] == 0.5
    assert s["query_from_question"] == 1.0 and s["question_in_query"] == 1.0  # one copied query


def test_analyze_script_runs_on_the_committed_results():
    out = subprocess.run([sys.executable, "scripts/analyze.py"], capture_output=True, text=True, check=True).stdout
    for heading in ("## 1. Answer format", "## 2. Break-even", "## 3. Agreement", "## 4. Training dynamics",
                    "## 5. Search behaviour"):
        assert heading in out
