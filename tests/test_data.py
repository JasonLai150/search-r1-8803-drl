from searchr1.data import (
    Example,
    dedup_passages,
    load_examples,
    pick_subset,
    row_to_example,
    row_to_passages,
    write_jsonl,
)

ROW = {
    "id": "5a8b57f2",
    "question": "Were Scott Derrickson and Ed Wood of the same nationality? ",
    "answer": "yes",
    "type": "comparison",
    "level": "hard",
    "context": {
        "title": ["Ed Wood", "Scott Derrickson", "Empty"],
        "sentences": [
            ["Ed Wood was an American filmmaker.", " He made cult films."],
            ["Scott Derrickson is an American director."],
            [],
        ],
    },
}


def test_row_to_example():
    assert row_to_example(ROW, "hotpotqa") == Example(
        id="5a8b57f2",
        question="Were Scott Derrickson and Ed Wood of the same nationality?",
        answers=["yes"],
        qtype="comparison",
        dataset="hotpotqa",
    )


def test_row_to_passages_joins_sentences_and_skips_empty_paragraphs():
    assert row_to_passages(ROW) == [
        {"title": "Ed Wood", "text": "Ed Wood was an American filmmaker. He made cult films."},
        {"title": "Scott Derrickson", "text": "Scott Derrickson is an American director."},
    ]


def test_pick_subset_is_deterministic_and_seeded():
    a = pick_subset(1000, 50, data_seed=0)
    assert a == pick_subset(1000, 50, data_seed=0)
    assert a != pick_subset(1000, 50, data_seed=1)
    assert len(set(a)) == 50 and all(0 <= i < 1000 for i in a)
    assert sorted(pick_subset(5, 50, data_seed=0)) == [0, 1, 2, 3, 4]


def test_dedup_removes_exact_repeats_only():
    ps = [
        {"title": "A", "text": "x"},
        {"title": "A", "text": "x"},
        {"title": "A", "text": "y"},
        {"title": "B", "text": "x"},
    ]
    assert dedup_passages(ps) == [ps[0], ps[2], ps[3]]


def test_examples_round_trip_through_jsonl(tmp_path):
    ex = row_to_example(ROW, "hotpotqa")
    path = str(tmp_path / "sub" / "x.jsonl")
    write_jsonl(path, [ex])
    assert load_examples(path) == [ex]
