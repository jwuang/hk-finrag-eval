# HK-FinRAG

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue) ![FastAPI](https://img.shields.io/badge/API-FastAPI-teal) ![Qdrant](https://img.shields.io/badge/Vector_search-Qdrant-crimson) ![OpenAI](https://img.shields.io/badge/Models-OpenAI-black) [![CI](https://github.com/jwuang/hk-finrag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/jwuang/hk-finrag-eval/actions/workflows/ci.yml) ![License: MIT](https://img.shields.io/badge/License-MIT-green)

## Executive summary & problem statement

HK-FinRAG answers questions about SEC filings and Hong Kong annual reports with page citations. Its ablation study follows **140 verified queries** through retrieval, generation and serving. Table-aware hybrid retrieval gave the highest combined answer correctness. The strictest pipeline refused every unanswerable question and also withheld answers the filings supported.

A fixed text window can separate a value from its row label, fiscal year, currency or scale. A model can divide figures from different columns or make a mental arithmetic error even with the right inputs. The v4 generator can send those inputs to a restricted Python calculator. When a filing omits the requested metric or covers an earlier period, the correct response is to abstain. The benchmark scores evidence retrieval, numerical answers and justified refusals separately.

## System architecture

```mermaid
flowchart TD
    pdf["SEC filings and HKEX annual reports"] --> plain["v1 · PyMuPDF fixed windows"]
    pdf --> tables["v2–v4 · table-aware GFM Markdown"]
    plain --> dense["Local Qdrant dense search"]
    tables --> dense
    tables --> sparse["Financial BM25"]
    dense --> fusion["Metadata router and reciprocal rank fusion (k=60)"]
    sparse --> fusion
    expand["Financial query expander (v3/v4)"] --> fusion
    dense -->|v1| gen["Answer generation"]
    fusion -->|v2| gen
    fusion -->|v3/v4| rerank["Cross-encoder reranker"]
    rerank -->|v3| gen
    rerank -->|v4| quant["Abstention guard and quant AST Python sandbox"]
    cache["Redis / fakeredis semantic cache"] -->|v4 miss| expand
    quant -->|store| cache
    cache -->|v4 hit| response["Answer, citations and tool trace"]
    quant --> response
    gen --> response
    response --> api["FastAPI"]
    response --> harness["3-layer evaluation harness"]
```

The table parser keeps rows intact in GitHub-Flavored Markdown and repeats column headers across chunks. The router scopes retrieval to the issuer and fiscal period when available. A v4 cache hit can return while a cold rerank holds the lock. If Redis is unavailable, the service uses in-process fakeredis.

## Dual-track benchmark methodology

**Corpus.** The 26 PDFs contain 4,640 pages and produced 38,004 parsed chunks across both parsers.

| Track | Construction and verification |
|---|---|
| FinanceBench | 60 stratified queries across 22 filings, including SEC 10-K, 10-Q and 8-K filings and earnings releases. The loader converts 0-indexed evidence pages to 1-indexed PDF pages and checks each against the source document. [FinanceBench loader](eval/fetch_financebench.py) |
| Custom HKEX | 80 queries across Alibaba FY2026, HSBC FY2025, Meituan FY2025 and Tencent FY2025. The verified split contains 20 `direct_lookup`, 24 `numerical_reasoning`, 20 `multi_hop` and 16 `unanswerable`. The finalized set passed 100% of applicable checks for entity/year, AST-recomputed math and PDF grounding. Answerable items required ≥65% token overlap with the cited pages. [Verified questions](data/benchmarks/hkex_verified.jsonl) · [Validation checks](eval/validate_benchmark.py) |

**Measured configuration.** Embeddings used `OPENAI_EMBED_MODEL=text-embedding-3-large` (3072 dimensions), generation used `OPENAI_GEN_MODEL=gpt-6.2-sol`, and judging and HKEX question synthesis used `OPENAI_JUDGE_MODEL=gpt-6.2-astra`. The reranker was `RERANKER_MODEL=BAAI/bge-reranker-base` on a 16-thread Intel i5-1340P CPU with 7.6 GiB RAM. SQLite cached embedding and completion requests at `data/cache/openai_cache.db`.

## Ablation results

Each applicable query has equal weight. Page recall measures the fraction of gold evidence pages retrieved. Numeric accuracy uses questions with a gold number, and clean-refusal accuracy uses unanswerable questions. The judge grades faithfulness to the excerpts and correctness against the reference answer. Cold runs bypass the semantic cache and retain the SQLite request cache. The warm replay reuses each cold answer and its grade. [Full tables](results/ablation_summary.md) · [Source CSV](results/ablation_summary.csv)

| Combined | Page R@5 | Page R@10 | Numeric accuracy | Faithfulness | Answer correctness | Refusal accuracy | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 | 0.569 | 0.698 | 0.588 | 0.921 | 0.755 | 0.125 | 3,498.686 |
| v2 | 0.649 | 0.798 | 0.565 | 0.990 | 0.822 | 0.125 | 3,662.273 |
| v3 | 0.569 | 0.758 | 0.565 | 0.994 | 0.794 | 0.062 | 24,105.807 |
| v4 | 0.569 | 0.758 | 0.600 | 0.939 | 0.709 | 1.000 | 25,030.590 |
| v4_warm | 0.569 | 0.758 | 0.600 | 0.939 | 0.709 | 1.000 | 2.322 |

![Combined page recall, ranking, numeric accuracy, faithfulness and refusal accuracy by version](results/charts/ablation_progression.png)

| Benchmark | Version | Page R@5 | Numeric accuracy | Answer correctness | False refusal rate |
|---|---|---:|---:|---:|---:|
| FinanceBench | v2 | 0.650 | 0.667 | 0.741 | 0.017 |
| FinanceBench | v4 | 0.575 | 0.524 | 0.559 | 0.350 |
| HKEX | v2 | 0.648 | 0.531 | 0.883 | 0.016 |
| HKEX | v4 | 0.562 | 0.625 | 0.822 | 0.219 |

| Combined category | Queries | Measure | v1 | v2 | v3 | v4 |
|---|---:|---|---:|---:|---:|---:|
| Direct lookup | 46 | Answer correctness | 0.715 | 0.879 | 0.858 | 0.748 |
| Numerical reasoning | 54 | Numeric accuracy | 0.705 | 0.682 | 0.659 | 0.659 |
| Multi-hop | 24 | Answer correctness | 0.777 | 0.768 | 0.745 | 0.527 |
| Unanswerable | 16 | Refusal accuracy | 0.125 | 0.125 | 0.062 | 1.000 |

![Baseline and v4 answer scores by question category](results/charts/category_breakdown.png)

## Concurrent load and warm replay

Locust used `-u 10 -r 2 -t 60s` and a workload configured for 70% unique questions and 30% repeats or paraphrases. In-flight requests drained after the time limit and count toward measured throughput. Enabling the semantic cache reduced P95 by **26.3%** and raised throughput by **50.9%**, calculated from the unrounded CSV values. [Locust results](results/load_test_stats.csv)

| Mode | Completed | Failures | HTTP 5xx | Cache hit rate | P50 (ms) | P95 (ms) | Requests/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4_uncached | 12 | 0 | 0 | 0.0% | 136,000 | 194,000 | 0.049 |
| v4_cached | 14 | 0 | 0 | 28.6% | 114,000 | 142,896 | 0.074 |

In the separate `v4_warm` ablation, every question replayed a seeded answer through fakeredis. Median latency fell from **25,030.6 ms** cold to **2.32 ms** warm, a **10,778x** speedup calculated from the unrounded medians. Warm timing covers routing, embedding lookup and semantic lookup. [Ablation results](results/ablation_summary.md)

![Median and P95 latency across cold versions and the v4 warm replay](results/charts/latency_cache_comparison.png)

## Error analysis & engineering trade-offs

The judge assigned one primary label to each cold v4 answer. The false refusal rate in the ablation uses a separate deterministic check on answerable questions. [Error analysis and representative cases](results/error_analysis.md)

| Judge label | Combined | FinanceBench | HKEX |
|---|---:|---:|---:|
| none | 94 | 32 | 62 |
| false_refusal | 33 | 19 | 14 |
| retrieval_miss | 9 | 6 | 3 |
| table_parse_error | 2 | 1 | 1 |
| unit_mismatch | 1 | 1 | 0 |
| hallucination | 1 | 1 | 0 |
| **arithmetic_error** | **0** | **0** | **0** |

**Abstention.** Clean refusals on unanswerable questions rose from 12.5% in v1 to 100.0% in v4. Note that deterministic `refusal_accuracy` requires zero printed figures, so `v1–v3` refusals citing contextual filing numbers scored `0.994–1.000` on LLM judge `answer_correctness` while failing the zero-figure check, whereas `v4` rewrites abstentions to a zero-figure refusal template. The judge labeled 0.7% of all v4 answers and 0.0% of HKEX answers as hallucinations. The guard also refused 28.2% of answerable questions. For Ulta Beauty, it refused even with the right page ranked first. The question called the period FY2023 and the filing called it “fiscal 2022.” Fiscal-period aliases and confidence thresholds calibrated on held-out answerable questions are the next experiment. [Failure cases](results/error_analysis.md) · [Refusal metrics](results/ablation_summary.csv)

**Retrieval and CPU cost.** Table-aware Markdown and metadata-routed hybrid RRF delivered the largest combined gain. From v1 to v2, Page R@5 rose from 56.9% to 64.9%, Page R@10 from 69.8% to 79.8%, faithfulness from 92.1% to 99.0% and answer correctness from 75.5% to 82.2%. Mean and P95 latency both fell, while the median rose slightly. Adding query expansion and the CPU cross-encoder in v3 cost about 21 s per query on average and lowered page recall. On an Alibaba numerical question, a gold-page table exceeding the reranker's 512-token window fell out of the generation context. Truncation is a plausible cause.

Among the measured cold versions, v2 had both the lowest mean latency and the highest answer correctness. For CPU serving, v2 retrieval paired directly with v4's AST sandbox and semantic cache is a candidate for the Pareto frontier. Comparing that combination with a long-context reranker fine-tuned on financial tables would test the trade-off. [Measured ablations](results/ablation_summary.md)

**Memory.** The CPU scorer uses `batch_size=4`, and the container sets `MALLOC_ARENA_MAX=2`. In a separate local startup check, RSS readings from `/proc/self/smaps_rollup` immediately before and after the Qdrant heap trim showed **~1.0 GiB** reclaimed. The service also calls glibc's `malloc_trim` after each cold v3/v4 rerank while holding the cold lock. Both Locust modes completed on the 7.6 GiB host with 0 failures. [Heap-trim implementation](src/retrieval/vector_store.py) · [Load results](results/load_test_stats.csv)

## GPU follow-up: long-context reranking and Redis 7 serving

Using the exact same cached embeddings and completions (`0` live OpenAI API calls) on an **NVIDIA GeForce RTX 4060 Laptop GPU** (`8,188 MiB` VRAM, `batch_size=16`), follow-up experiments tested the 512-token truncation hypothesis and verified containerized serving with real **Redis 7**.

### Long-context reranker ablation (Layer 1 retrieval)

Running [the reranker comparison script](eval/compare_rerankers.py) (`--check-trace-parity`) across all 140 benchmark queries reproduced `140/140` exact top-5 chunk IDs for `BAAI/bge-reranker-base` (`v3_base`) relative to the CPU `v4` traces, and scored the identical top-20 hybrid RRF candidate pool with the 8,192-token `BAAI/bge-reranker-v2-m3` (`v3_m3`). [GPU comparison report](results/gpu_reranker_comparison.md) · [Source CSV](results/gpu_reranker_comparison.csv)

| Combined (140 queries) | Reranker / Hardware | Page R@5 | Page R@10 | MRR@5 | NDCG@5 | Rerank P50 (ms) | Retrieval P50 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v2` | None · Hybrid RRF (CPU) | 0.649 | 0.798 | 0.489 | 0.495 | N/A | 579.699 |
| `v3_base` | `bge-reranker-base` (RTX 4060, bs=16) | 0.569 | 0.758 | 0.422 | 0.426 | 445.407 | 1,118.405 |
| `v3_m3` | `bge-reranker-v2-m3` (RTX 4060, bs=16) | **0.677** | **0.819** | **0.547** | **0.548** | 2,120.714 | 2,868.908 |

- **Truncation hypothesis confirmed.** Replacing the 512-token `bge-reranker-base` with the 8,192-token `bge-reranker-v2-m3` raised Combined Page R@5 from **0.569** to **0.677** (+10.9 percentage points, also beating `v2`'s **0.649**), Page R@10 from **0.758** to **0.819**, MRR@5 from **0.422** to **0.547**, and NDCG@5 from **0.426** to **0.548**.
- **Numerical tables gain the most.** On `numerical_reasoning` (54 queries), Page R@5 rose from **0.435** (`v3_base`) to **0.639** (`v3_m3`), including a jump from **0.450** to **0.717** on FinanceBench numerical queries. On HKEX specifically, `v3_m3` raised MRR@5 (**0.502** → **0.571**) and NDCG@5 (**0.498** → **0.540**) over `v2`, while `v2` retained a slight Page R@5 edge on HKEX numerical tables (**0.667** vs **0.542**). Retrieval timings exclude query embedding and include query expansion + pool retrieval + reranking.

![GPU long-context reranker ablation and concurrent Redis 7 serving comparison](results/charts/gpu_followup_comparison.png)

### GPU Docker Compose + real Redis 7 serving

Deploying [docker-compose.yml](docker-compose.yml) with [docker-compose.gpu.yml](docker-compose.gpu.yml) (`RERANKER_MODEL=BAAI/bge-reranker-base`, `torch 2.14.1+cu126`, `redis:7-alpine`) passed end-to-end verification:
- `GET /health` reported `"ready": true` and `"cache_backend": "redis"` with both `redis` and `api` containers healthy.
- On `POST /v1/query` (`version="v4"`, `use_cache=true`), the cold HSBC FY2025 net interest income query returned `cache_hit: false`, `numeric_value: 34794.0` in `9,517.8 ms`, and its natural paraphrase (`"What was HSBC Holdings' consolidated net interest income for FY 2025, in US$ millions?"`) returned `cache_hit: true`, `numeric_value: 34794.0` in `3.23 ms` (`redis-cli DBSIZE = 2`).

Under the same `-u 10 -r 2 -t 60s` Locust concurrency workload against GPU Docker + Redis 7 (`FLUSHDB` before each run), `v4_gpu_uncached` used `LOAD_TEST_INCLUDE_PARAPHRASES=false` so all uncached replays stayed within the 140 cached completions (`0` API calls), while `v4_gpu_cached` ran the full default paraphrase mix against Redis 7. [Locust results](results/load_test_stats.csv)

| Mode | Hardware / Cache | Completed | Failures | HTTP 5xx | Cache hit rate | P50 (ms) | P95 (ms) | Mean (ms) | Requests/s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v4_uncached` | CPU · disabled | 12 | 0 | 0 | 0.0% | 136,000 | 194,000 | 121,914 | 0.049 |
| `v4_cached` | CPU · fakeredis | 14 | 0 | 0 | 28.6% | 114,000 | 142,896 | 92,653 | 0.074 |
| `v4_gpu_uncached` | RTX 4060 · disabled | 36 | 0 | 0 | 0.0% | 22,000 | 30,000 | 20,054 | 0.403 |
| `v4_gpu_cached` | RTX 4060 · Redis 7 | 44 | 0 | 0 | 29.5% | 15,000 | 33,000 | 16,105 | 0.476 |

Moving `v4` reranking to the RTX 4060 cut uncached median latency from **136,000 ms** to **22,000 ms** (**6.18x** lower) and raised throughput from **0.049** to **0.403 req/s** (**8.20x**). Enabling the Redis 7 semantic cache on GPU further reduced median latency by **31.8%** (**22,000 ms** → **15,000 ms**), reduced mean latency by **19.7%** (**20,054 ms** → **16,105 ms**), and raised throughput by **18.1%** (**0.403** → **0.476 req/s**, **0** failures / **0** HTTP 5xx, `redis-cli DBSIZE = 21`). `v4_gpu_cached` P95 (`33,000 ms`) was slightly above `v4_gpu_uncached` (`30,000 ms`) because `v4_gpu_uncached` disabled paraphrases to stay within cached completions and completed fewer requests (`36` vs `44`) under serialized cold inference, shifting tail composition even as median, mean, and throughput improved.

## Quickstart & reproducibility

From the repository root, install the locked environment and create a local configuration if needed.

```sh
uv sync --locked
test -f .env || cp .env.example .env
uv run pytest -v tests/ -W error
```

On CPU-only Linux hosts, install CPU PyTorch wheels (`uv pip install --torch-backend=cpu -e .`) and run commands with `uv run --no-sync ...` (or `.venv/bin/pytest ...`) so `uv` does not replace CPU `torch` with the default Linux CUDA wheels in `uv.lock`.

Set `OPENAI_API_KEY` and the model variables from **Measured configuration** in `.env`. Set `OPENAI_BASE_URL` if your provider requires it. The environment check verifies live model access and SQLite request replay.

```sh
uv run python scripts/check_env.py
```

For a fresh checkout, place the English HKEX annual reports in `data/raw_pdfs/hkex/` using the filenames in the verified benchmark (`doc_name` plus `.pdf`). Fetch the FinanceBench subset, parse both corpora and build the local indexes. A checkout with the prepared indexes can start at the ablation command.

```sh
uv run python eval/fetch_financebench.py --limit 60
uv run python -m src.ingestion.naive_parser --corpus all
uv run python -m src.ingestion.table_aware_parser --corpus all
uv run python -m src.retrieval.vector_store --build
uv run python eval/run_ablation.py --benchmark all --versions v1 v2 v3 v4
uv run python eval/error_analysis.py
uv run python eval/plot_results.py \
  --gpu-comparison-csv results/gpu_reranker_comparison.csv \
  --load-test-csv results/load_test_stats.csv
```

The runner resumes saved traces. To measure a fresh run, use `--overwrite` in a separate checkout with the prepared data. Run the ablation and API sequentially so each can own the local Qdrant directory.

```sh
MALLOC_ARENA_MAX=2 uv run uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

`GET /health` reports readiness, `POST /v1/query` accepts a question, and `GET /metrics` reports latency and cache hits. With the API ready, run both load modes from another terminal.

```sh
for cache in false true
do
  LOAD_TEST_USE_CACHE="$cache" uv run locust -f eval/load_test.py --headless \
    -u 10 -r 2 -t 60s --host http://localhost:8000
done
```

To serve the same prepared data with Redis 7, stop the local API and start Compose (add `-f docker-compose.gpu.yml` on NVIDIA hosts; both CPU and GPU Compose configs have been validated).

```sh
# CPU stack
docker compose up -d --build

# NVIDIA GPU stack (set RERANKER_MODEL=BAAI/bge-reranker-base for zero-cost cache replay, or auto for bge-reranker-v2-m3)
RERANKER_MODEL=BAAI/bge-reranker-base docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```
