"""BM25 search over the shared passage corpus (the 'search engine')."""
from __future__ import annotations

import bm25s
import Stemmer

NO_RESULTS = "No results found."


class BM25Retriever:
    def __init__(self, passages: list[dict], max_passage_words: int = 150):
        if not passages:
            raise ValueError("corpus is empty")
        self.passages = [
            {"title": p["title"], "text": " ".join(p["text"].split()[:max_passage_words])}
            for p in passages
        ]
        self._stemmer = Stemmer.Stemmer("english")
        # Titles are indexed with the text: many HotpotQA hops are entity lookups.
        docs = [f"{p['title']} {p['text']}" for p in self.passages]
        self._bm25 = bm25s.BM25()
        self._bm25.index(self._tokenize(docs), show_progress=False)

    def _tokenize(self, texts: list[str]):
        return bm25s.tokenize(texts, stopwords="en", stemmer=self._stemmer, show_progress=False)

    def search(self, queries: list[str], k: int = 3) -> list[list[dict]]:
        """Top-k passages per query, best first. Passages that share no term
        with the query are dropped, so a query of only stopwords returns []."""
        if not queries:
            return []
        k = min(k, len(self.passages))
        ids, scores = self._bm25.retrieve(self._tokenize(queries), k=k, show_progress=False)
        return [
            [self.passages[int(i)] for i, s in zip(row_ids, row_scores) if s > 0]
            for row_ids, row_scores in zip(ids, scores)
        ]


def format_passages(passages: list[dict]) -> str:
    """The paper's passage format: Doc 1(Title: "T") text"""
    if not passages:
        return NO_RESULTS
    return "\n".join(
        f'Doc {i}(Title: "{p["title"]}") {p["text"]}' for i, p in enumerate(passages, 1)
    )
