# CV bullets

- Improved evidence retrieval for HKEX direct lookups, raising page Recall@5 from 0.65 to 0.8 across 20 questions by preserving financial table headers and fusing metadata-routed dense and BM25 results.
- Diagnosed and resolved 512-token table truncation in cross-encoder reranking across 140 benchmark queries on an RTX 4060 GPU, raising combined page Recall@5 from 0.569 to 0.677 (0.435 to 0.639 on numerical reasoning) and MRR@5 from 0.422 to 0.547 by upgrading to the 8,192-token `BAAI/bge-reranker-v2-m3`.
- Guarded against unsupported claims and calculation errors, with clean refusals on all 16 unanswerable questions and 0 judge-labeled arithmetic errors across 140 cold answers, by requiring filing evidence and evaluating formulas in an AST sandbox.
- Accelerated concurrent serving in GPU Docker Compose with Redis 7, cutting median `v4` latency from 136,000 ms (CPU) to 22,000 ms uncached and 15,000 ms cached (raising throughput from 0.049 to 0.476 req/s with 0 failed requests and 3.23 ms paraphrase cache hits).

## Metric Provenance

| Claim | Source rows and fields |
|---|---|
| Evidence retrieval | HKEX `direct_lookup`, v1 and v2. `sample_count` and `page_recall_at_5`. [Ablation CSV](ablation_summary.csv) |
| Long-context GPU reranking | Combined `all` and `numerical_reasoning`, `v3_base` and `v3_m3`. `sample_count`, `page_recall_at_5`, and `mrr_at_5`. [GPU Comparison CSV](gpu_reranker_comparison.csv) |
| Refusals and arithmetic | Combined `unanswerable`, v4. `sample_count` and `refusal_accuracy`. The cold-answer total and combined `arithmetic_error` count come from the judge taxonomy. [Ablation CSV](ablation_summary.csv) · [Error analysis](error_analysis.md) |
| Concurrent serving | `v4_uncached`, `v4_gpu_uncached`, and `v4_gpu_cached`. `p50_ms`, `rps`, and `failure_count` in each row, plus the GPU Redis 7 HSBC smoke check (`cache_hit=true`, `3.231 ms`). [Locust CSV](load_test_stats.csv) |
