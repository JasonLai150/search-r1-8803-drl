import pytest

from searchr1.retriever import NO_RESULTS, BM25Retriever, format_passages

CORPUS = [
    {"title": "Cats", "text": "The cat sat on the mat."},
    {"title": "Dogs", "text": "Dogs are great pets."},
    {"title": "Britney Spears", "text": "Spears was born in McComb, Mississippi."},
    {"title": "Long", "text": " ".join(f"word{i}" for i in range(500))},
]


@pytest.fixture(scope="module")
def retriever():
    return BM25Retriever(CORPUS, max_passage_words=10)


def test_best_match_comes_first(retriever):
    hits = retriever.search(["Britney Spears birthplace"], k=3)[0]
    assert hits[0]["title"] == "Britney Spears"


def test_title_terms_are_searchable(retriever):
    assert retriever.search(["cats"], k=1)[0][0]["title"] == "Cats"


def test_batch_of_queries(retriever):
    out = retriever.search(["great pets", "mat"], k=1)
    assert [hits[0]["title"] for hits in out] == ["Dogs", "Cats"]


def test_k_larger_than_corpus_does_not_raise(retriever):
    assert len(retriever.search(["cat dogs spears word1"], k=50)[0]) <= len(CORPUS)


@pytest.mark.parametrize("query", ["", "   ", "the of and", "zzzz qqqq"])
def test_queries_with_no_matching_terms_return_nothing(retriever, query):
    assert retriever.search([query], k=3) == [[]]


def test_no_queries(retriever):
    assert retriever.search([], k=3) == []


def test_long_passages_are_cut(retriever):
    hit = retriever.search(["word3"], k=1)[0][0]
    assert hit["text"].split() == [f"word{i}" for i in range(10)]


def test_format_is_the_papers():
    text = format_passages(CORPUS[:2])
    assert text == (
        'Doc 1(Title: "Cats") The cat sat on the mat.\n'
        'Doc 2(Title: "Dogs") Dogs are great pets.'
    )
    assert format_passages([]) == NO_RESULTS


def test_empty_corpus_is_an_error():
    with pytest.raises(ValueError):
        BM25Retriever([])
