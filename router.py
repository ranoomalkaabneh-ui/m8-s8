"""Module 8 — Tuesday Stretch (Honors Track): Query Router.

Build a routing layer that classifies an incoming query into one of three
types and dispatches it to a different retrieval pipeline:
    factoid (rare entity, date, figure) -> BM25
    semantic (paraphrastic, descriptive) -> dense
    mixed / unknown -> hybrid (alpha=0.5)
"""

from __future__ import annotations
import re
import json
from typing import Callable
import weaviate
from sentence_transformers import SentenceTransformer
from retrieval_helpers import bm25_search, dense_search, hybrid_search

embedder = SentenceTransformer("all-MiniLM-L6-v2")

def classify_query(query: str) -> str:
    """Return one of "factoid", "semantic", "mixed".

    Two valid implementations are accepted (pick one and explain in
    routing_report.md):

      Rule-based: heuristics over query length, presence of named entities
      (regex for capitalized multi-word phrases), presence of digits,
      exact-phrase quotes.

      Embedding-similarity-based: maintain three labeled exemplar query sets
      (10 each); embed the incoming query; classify to the nearest exemplar
      centroid in embedding space.
    """
    q=query.strip()
    words = q.split()

    has_quotes ="'" in q or '"' in q
    has_digits = any(char.isdigit() for char in q)
    has_named_entity = bool(
        re.search(r"\b[A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)+\b", q)
    )
    if has_quotes or has_digits:
        return "factoid"
    if has_named_entity:
        return "mixed"

    return "semantic"

def routed_search(client: weaviate.Client, query: str, k: int, embedder) -> list[str]:
    """Dispatch to BM25 / dense / hybrid based on classify_query(query).

    Return the ordered list of doc_id strings, length <= k.
    """
    query_type =classify_query(query)
    if query_type =="factoid":
        return bm25_search(client, query, k)
    
    if query_type =="semantic":
        return dense_search(client, query, k, embedder)
    
    if query_type =="mixed":
        return hybrid_search(client, query, k, embedder)
    else:
        raise ValueError(f"Unknown query type: {query_type}")

        
def evaluate_retriever(eval_path: str, search_fn: Callable, k_values=(5, 10)) -> dict:
    """Evaluate a retrieval function against labeled query/document pairs.

    ``eval_path`` is a JSONL file where each row contains ``query``,
    ``gold_doc_id``, and ``query_type``. Call
    ``search_fn(query, k=max(k_values))`` exactly once per row and derive all
    metrics from that single ranked list. For the lab, ``k_values`` defaults to
    ``(5, 10)`` and MRR is computed over the top-10 result list.

    The return shape is intentionally fixed because the comparison brief and
    tests consume these keys:

    Returns:
        {
          "recall@5": <mean hit@5>,
          "recall@10": <mean hit@10>,
          "mrr": <mean MRR>,
          "by_type": {
            "factoid": {"recall@5": ..., "recall@10": ..., "mrr": ...},
            "paraphrastic": {"recall@5": ..., "recall@10": ..., "mrr": ...}
          }
        }

    Empty inputs should not raise from division by zero; use ``0.0`` metrics
    for any aggregate bucket with no rows.
    """
    def empty_bucket() -> dict:
        return {
            "count": 0,
            "recall@5": 0.0,
            "recall@10": 0.0,
            "mrr": 0.0,
        }

    def add_result(bucket: dict, ranked_doc_ids: list[str], gold_doc_id: str) -> None:
        bucket["count"] += 1
        if gold_doc_id in ranked_doc_ids[:5]:
            bucket["recall@5"] += 1.0
        if gold_doc_id in ranked_doc_ids[:10]:
            bucket["recall@10"] += 1.0
        for rank, doc_id in enumerate(ranked_doc_ids[:10], start=1):
            if doc_id == gold_doc_id:
                bucket["mrr"] += 1.0 / rank
                break

    def finalize(bucket: dict) -> dict:
        count = bucket["count"]
        if count == 0:
            return {
                "recall@5": 0.0,
                "recall@10": 0.0,
                "mrr": 0.0,
            }
        return {
            "recall@5": bucket["recall@5"] / count,
            "recall@10": bucket["recall@10"] / count,
            "mrr": bucket["mrr"] / count,
        }

    max_k = max(k_values)
    overall = empty_bucket()
    by_type = {
        "factoid": empty_bucket(),
        "paraphrastic": empty_bucket(),
    }

    with open(eval_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ranked_doc_ids = search_fn(row["query"], k=max_k)
            gold_doc_id = row["gold_doc_id"]
            query_type = row["query_type"]

            add_result(overall, ranked_doc_ids, gold_doc_id)
            if query_type not in by_type:
                by_type[query_type] = empty_bucket()
            add_result(by_type[query_type], ranked_doc_ids, gold_doc_id)

    metrics = finalize(overall)
    metrics["by_type"] = {
        query_type: finalize(bucket)
        for query_type, bucket in by_type.items()
    }
    return metrics

def main() -> None:
    """Evaluate BM25, Dense, Hybrid, and Routed search on retrieval_eval.jsonl."""

    client = weaviate.Client("http://localhost:8080")
    eval_path = "data/retrieval_eval.jsonl"

    # -------------------------
    # Wrapper functions
    # evaluate_retriever expects: search_fn(query, k)
    # But our real functions need client and sometimes embedder.
    # -------------------------

    def bm25_search_fn(query: str, k: int) -> list[str]:
        return bm25_search(client, query, k)

    def dense_search_fn(query: str, k: int) -> list[str]:
        return dense_search(client, query, k, embedder)

    def hybrid_search_fn(query: str, k: int) -> list[str]:
        return hybrid_search(client, query, k, embedder)

    def routed_search_fn(query: str, k: int) -> list[str]:
        return routed_search(client, query, k, embedder)

    # -------------------------
    # Run evaluation
    # -------------------------

    results = {
        "BM25": evaluate_retriever(eval_path, bm25_search_fn),
        "Dense": evaluate_retriever(eval_path, dense_search_fn),
        "Hybrid (alpha=0.5)": evaluate_retriever(eval_path, hybrid_search_fn),
        "Routed": evaluate_retriever(eval_path, routed_search_fn),
    }

    # -------------------------
    # Print comparison table
    # -------------------------

    print("\n| Retriever | recall@5 | recall@10 | MRR | factoid recall@5 | paraphrastic recall@5 |")
    print("|---|---:|---:|---:|---:|---:|")

    for name, metrics in results.items():
        factoid_recall = metrics["by_type"]["factoid"]["recall@5"]
        paraphrastic_recall = metrics["by_type"]["paraphrastic"]["recall@5"]

        print(
            f"| {name} "
            f"| {metrics['recall@5']:.3f} "
            f"| {metrics['recall@10']:.3f} "
            f"| {metrics['mrr']:.3f} "
            f"| {factoid_recall:.3f} "
            f"| {paraphrastic_recall:.3f} |"
        )

    # -------------------------
    # Show classifier decisions
    # -------------------------

    print("\nClassifier demo:")
    test_queries = [
        "What happened in 2020?",
        "How do vector databases help semantic search?",
        'Find posts about "machine learning"',
        "OpenAI API documentation",
    ]

    for query in test_queries:
        print(f"{query!r} -> {classify_query(query)}")

if __name__ == "__main__":
    main()