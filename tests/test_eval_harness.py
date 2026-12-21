from eval.run_eval import run_benchmark


def test_rag_evaluation_quality_gates():
    metrics = run_benchmark()
    cats = metrics["by_category"]
    # Questions that share key words with their source must be found
    assert cats["lexical"]["score"] >= 0.90, f"Lexical Hit@5 regressed: {metrics}"
    # Never answer from documents the role cannot read, never answer out of domain
    assert cats["rbac"]["score"] == 1.0, f"RBAC isolation regressed: {metrics}"
    assert cats["unanswerable"]["score"] == 1.0, f"Out-of-domain refusal regressed: {metrics}"
    assert metrics["refusal_and_rbac_accuracy"] == 1.0, f"Refusal accuracy regressed: {metrics}"
    # Every answer given cites only retrieved chunks
    assert metrics["answered_citation_accuracy"] == 1.0, f"Citation accuracy regressed: {metrics}"
    assert metrics["p95_latency_ms"] < 100.0, f"Latency regressed: {metrics}"
    # Paraphrases are tracked, not gated: the default hash embedder matches words,
    # not meaning, so it misses most of them (see README).
    assert cats["paraphrase"]["queries"] >= 5
