# CV bullets

- Improved evidence retrieval for HKEX direct lookups, raising page Recall@5 from 0.65 to 0.8 across 20 questions by preserving financial table headers and fusing metadata-routed dense and BM25 results.
- Guarded against unsupported claims and calculation errors, with clean refusals on all 16 unanswerable questions and 0 judge-labeled arithmetic errors across 140 cold answers, by requiring filing evidence and evaluating formulas in an AST sandbox.
- Reduced median response time under concurrent load from 136,000 ms to 114,000 ms with 0 failed requests in either run by serving repeated and paraphrased questions from a metadata-scoped semantic cache.

## Metric Provenance

| Claim | Source rows and fields |
|---|---|
| Evidence retrieval | HKEX `direct_lookup`, v1 and v2. `sample_count` and `page_recall_at_5`. [Ablation CSV](ablation_summary.csv) |
| Refusals and arithmetic | Combined `unanswerable`, v4. `sample_count` and `refusal_accuracy`. The cold-answer total and combined `arithmetic_error` count come from the judge taxonomy. [Ablation CSV](ablation_summary.csv) · [Error analysis](error_analysis.md) |
| Concurrent serving | `v4_uncached` and `v4_cached`. `p50_ms` and `failure_count` in each row. [Locust CSV](load_test_stats.csv) |
