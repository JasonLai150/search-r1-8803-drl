from searchr1.em import exact_match, extract_answer, normalize_answer


def test_normalize_strips_case_punctuation_articles_and_spaces():
    assert normalize_answer("The  Eiffel Tower!") == "eiffel tower"
    assert normalize_answer("An apple, a day.") == "apple day"


def test_extract_takes_the_last_answer():
    assert extract_answer("<answer>a</answer> x <answer> b </answer>") == "b"


def test_extract_handles_newlines_and_missing_tags():
    assert extract_answer("<answer>\nMcComb, Mississippi\n</answer>") == "McComb, Mississippi"
    assert extract_answer("the answer is b") is None
    assert extract_answer("<answer> unfinished") is None


def test_exact_match():
    assert exact_match("the eiffel tower", ["Eiffel Tower"]) == 1.0
    assert exact_match("Paris", ["London", "paris."]) == 1.0
    assert exact_match("Paris, France", ["Paris"]) == 0.0
    assert exact_match(None, ["x"]) == 0.0
