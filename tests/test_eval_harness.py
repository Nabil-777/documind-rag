from eval.run_eval import run_benchmark


def test_rag_evaluation_quality_gates():
    metrics = run_benchmark()
    assert metrics["hit_at_5"] >= 0.90, f"Hit@5 regressed: {metrics}"
    assert metrics["mrr"] >= 0.85, f"MRR regressed: {metrics}"
    assert metrics["citation_accuracy"] == 1.0, f"Citation accuracy regressed: {metrics}"
    assert metrics["refusal_and_rbac_accuracy"] == 1.0, f"RBAC/Refusal accuracy regressed: {metrics}"
    assert metrics["p95_latency_ms"] < 100.0, f"Latency regressed: {metrics}"
