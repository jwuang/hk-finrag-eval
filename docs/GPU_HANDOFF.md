# HK-FinRAG GPU 设备交接与后续实验指南

本文档面向在 **GPU 设备** 上接手 **HK-FinRAG** 的开发/评测 Agent，汇总当前最新基线状态（含已完成的 RTX 4060 检索对比、Redis 7 容器压测与 CPU 0-API 收口改造），并明确列出仅剩的、需要 GPU 算力或少量模型 API 调用的实验与优化任务。

---

## 1. 当前已完成基线

- **远程仓库**：`git@github.com:jwuang/hk-finrag-eval.git`（分支 `main`）
- **核心流水线与基准（Phase 0–7）**：
  - 完整实现 PDF 解析（v1 固定窗口 / v2+ 表结构感知 GFM Markdown）、混合检索（Qdrant Dense + Financial BM25 + RRF k=60 + 元数据路由）、Cross-Encoder 重排、AST 安全量化沙箱、Redis/fakeredis 语义缓存、FastAPI 服务与 3 层评测框架。
  - **140 题双轨基准**已锁定：60 题 FinanceBench（[financebench_eval.jsonl](../data/benchmarks/financebench_eval.jsonl)）+ 80 题 HKEX 已验证问题（[hkex_verified.jsonl](../data/benchmarks/hkex_verified.jsonl)）。
  - **CPU 全量消融（700 traces）**、错误分析（[error_analysis.md](../results/error_analysis.md)）与 3 张 CPU 基线图表（[ablation_progression.png](../results/charts/ablation_progression.png)、[category_breakdown.png](../results/charts/category_breakdown.png)、[latency_cache_comparison.png](../results/charts/latency_cache_comparison.png)）已落盘。
- **已在 RTX 4060 GPU 上完成的实验（无需重复返工）**：
  - **Layer 1 长上下文重排对比**（[compare_rerankers.py](../eval/compare_rerankers.py) → [gpu_reranker_comparison.csv](../results/gpu_reranker_comparison.csv) / [gpu_reranker_comparison.md](../results/gpu_reranker_comparison.md)）：
    - 在零新增 OpenAI API 调用的前提下验证 `BAAI/bge-reranker-base`（`v3_base`，`140/140` top-5 trace parity）vs `BAAI/bge-reranker-v2-m3`（`v3_m3`，8,192 tokens），Combined Page R@5 从 `0.569` 提升至 **`0.677`**（超越 `v2` 的 `0.649`），MRR@5 从 `0.422` 提升至 **`0.547`**。
  - **GPU Docker Compose + 真实 Redis 7 冒烟验证与 Locust 并发压测**（[load_test_stats.csv](../results/load_test_stats.csv)）：
    - `v4_gpu_uncached` P50 = `22,000 ms`（`0.403 req/s`），`v4_gpu_cached` P50 = `15,000 ms`（`0.476 req/s`），均 **0 失败 / 0 HTTP 5xx**。
- **最近一次 CPU 0-API 收口改造已完成**：
  - **架构与代码去重**：消除 `src/` → `eval/` 反向依赖（新增 [filings.py](../src/utils/filings.py) 与 [financial_text.py](../src/utils/financial_text.py)，并在 [test_phase0_core.py](../tests/test_phase0_core.py) 增加 AST 静态导入门禁）；统一 [validate_benchmark.py](../eval/validate_benchmark.py) 复用 [python_sandbox.py](../src/generation/python_sandbox.py) 的 `evaluate_expression`。
  - **Trace 数据对齐**：重新归一化回写 `results/traces/{financebench,hkex}_{v1,v2}.jsonl` 中的 22 处历史字段漂移，确保磁盘 JSONL 与 [ablation_summary.csv](../results/ablation_summary.csv) 完全一致（已加回归测试）。
  - **服务与缓存健壮性**：[semantic_cache.py](../src/generation/semantic_cache.py) 新增运行期 `RedisError`/`OSError` 降级、可选 `ttl_seconds` 与 `record_miss` 开关，[pipeline.py](../src/generation/pipeline.py) 消除竞争重查的 `misses` 重复计数；[main.py](../src/api/main.py) 为 `_QueryMetrics` 延迟采样设置 `deque(maxlen=10_000)` 上界并让 `/health` 在未就绪时返回 `503`。
  - **可视化与工程规范**：[plot_results.py](../eval/plot_results.py) 新增 300-DPI GPU 对比图 [gpu_followup_comparison.png](../results/charts/gpu_followup_comparison.png)；清理 [pyproject.toml](../pyproject.toml) / [uv.lock](../uv.lock)（移除未用的 `pandas`/`typer`，显式声明 `filelock`/`requests` 及 `dev` 依赖组）；补齐 MIT [LICENSE](../LICENSE)、[GitHub Actions CI](../.github/workflows/ci.yml)、[hkex .gitkeep](../data/raw_pdfs/hkex/.gitkeep) 与 [.gitignore](../.gitignore)（纳入 `PLAN.md`、`*.tar.gz`）；更新 [README.md](../README.md) 与 [.env.example](../.env.example)。
  - **全量单元测试**：`.venv/bin/pytest -v tests/ -W error` 实测 **`466 passed`**（0 failures，0 warnings）。

---

## 2. 本地非 Git 数据恢复说明

以下本地资产已被 `.gitignore` 排除，不会随 `git clone` 下载：

### 方式 A：解压已打包的数据压缩包（推荐，免重解析与免重建向量库）

- **文件名**：`hk-finrag-local-data-bundle.tar.gz`（约 `1.2 GB`，解压后约 `3.6 GB`）
- **SHA-256**：`6342a17d78d5c38040a36a96a3e78449cefcc2c7ea195d02096e31e5579a9af6`
- **包含路径**（已做 SQLite WAL checkpoint，不含 `.env` 与 `.lock`）：
  - `data/raw_pdfs/hkex/`（4 份 HKEX 年报 PDF：Alibaba / HSBC / Meituan / Tencent）
  - `data/raw_pdfs/financebench/`（22 份 FinanceBench SEC PDF）
  - `data/parsed/`（`v1` / `v2` 解析切片与 HKEX 核心页索引）
  - `data/qdrant_db/`（预建本地 Qdrant 向量库 `v1_naive` + `v2_table_aware`，38,004 条 3072 维向量）
  - `data/cache/openai_cache.db`（历史 Embedding / LLM 响应缓存）

在新 GPU 设备克隆仓库并把压缩包放到仓库根目录后执行：

```bash
git clone git@github.com:jwuang/hk-finrag-eval.git
cd hk-finrag-eval
tar -xzf hk-finrag-local-data-bundle.tar.gz
rm -f hk-finrag-local-data-bundle.tar.gz HANDOFF_BUNDLE_README.md
```

### 方式 B：最小化传输与全量重建（仅需拷贝 4 份 HKEX PDF）

将 4 份 HKEX PDF 放入 `data/raw_pdfs/hkex/` 后执行（`vector_store --build` 需调用 Embedding API 向量化 38,004 个切片）：

```bash
uv run python eval/fetch_financebench.py --limit 60
uv run python -m src.ingestion.naive_parser --corpus all
uv run python -m src.ingestion.table_aware_parser --corpus all
uv run python -m src.retrieval.vector_store --build
```

> **提示**：只要复用迁移的 `data/qdrant_db/` 与 `data/cache/openai_cache.db`，并在 `.env` 中保持 `OPENAI_EMBED_MODEL=text-embedding-3-large`（3072 维），140 道基准题的查询向量都会 **100% 命中本地 SQLite 缓存（0 Embedding 费用，免重建向量库）**。

---

## 3. 待 GPU 设备 Agent 接手完成的剩余任务清单

### 任务 1（高优先）：重构 `v4` 拒答机制与评测口径（去除指标泄漏、压低 28.2% 误拒率）

当前 `v4` 在 140 题上实现了 `100%` 不可答题拒答，但同时出现了 `28.2%` 误拒率（导致综合 Answer correctness `0.709` 低于 `v2` 的 `0.822`）。接手后应重点完成以下 4 点改造：

1. **移除输出模板强行覆盖逻辑**：[src/generation/pipeline.py](../src/generation/pipeline.py) 中当 `abstained=True` 时，目前会调用 `is_clean_refusal` 检查并在不满足时改写为固定模板 `_REFUSAL`（导致 HKEX 不可答题 14/16 被替换为同一固定句）。应去掉评测函数对生产输出的改写，保留模型结合上下文给出的真实拒答解释。
2. **重新校准/评估 `abstention_threshold`**：[src/generation/pipeline.py](../src/generation/pipeline.py) 默认 `abstention_threshold=0.05` 在 `bge-reranker-base` 下对 16 道 HKEX 不可答题仅拦截 `0/16`（它们的 `top_rerank_score` 在 `0.9851–1.0000`），反而在 FinanceBench 上误杀了 4 道可答题（`0.0234–0.049`）。切换到 `BAAI/bge-reranker-v2-m3` 后分数分布也会改变，建议在 held-out 验证集上重新校准或评估取消该硬阈值。
3. **放宽 `_QUANT` 提示词的过度保守规则**：[src/generation/pipeline.py](../src/generation/pipeline.py) 中的 `_QUANT` 提示词导致 29 次 LLM 误拒（其中 HKEX `multi_hop` 误拒率达 **50.0% = 10/20**），且 22/35 次误拒发生在 Top-5 已召回正确页面的情况下（如 Ulta Beauty `FY2023` vs 财报内的 `fiscal 2022`）。建议允许常见的财年口径别名映射与合理推理衔接，仅在确属缺页、缺主体或未披露指标时拒答。
4. **修正 `is_clean_refusal` 与 `false_refusal_rate_item` 口径**：[src/utils/financial_text.py](../src/utils/financial_text.py) 与 [eval/metrics.py](../eval/metrics.py) 目前只要文本出现任意数字就判定“非干净拒答”（导致 `v1–v3` 引用财报背景数字的正确拒答被判错，而裁判分高达 `0.994–1.000`），且 `false_refusal_rate_item` 会误伤带不确定声明的定性回答（如 `financebench_id_01981`）。需区分“引用背景数字说明缺失原因”与“编造目标答案数字”。

### 任务 2（可选消融）：多跳子查询密集检索对齐

- 在 [src/generation/pipeline.py](../src/generation/pipeline.py) 的 `_reranked` 中，多跳子查询目前复用了原问题的 `query_vector`（子查询仅影响 BM25 与元数据路由），而 [src/retrieval/reranker.py](../src/retrieval/reranker.py) 中的 `FinancialQueryExpander.retrieve` 会为子查询单独向量化。
- 在 GPU 上可做一组对照，评估为多跳子查询独立计算 embedding 对 `multi_hop` Recall@5 / 最终正确率的影响。
- **注意**：独立计算子查询向量若未命中本地缓存会产生新的 embedding 请求；如果采用下述“复用 `text-embedding-3-large` 本地缓存的 0-OpenAI 方案 A/C”，需先确认当前 `.env` 是否拥有对应 embedding 权限，否则建议跳过此项。

### 任务 3（核心实验）：GPU `BAAI/bge-reranker-v2-m3` 端到端 Layer 2 消融（3 套执行方案）

已在 GPU 上证实 `bge-reranker-v2-m3` 能显著提升 Layer 1 检索质量，下一步需要结合**任务 1** 完成端到端 Layer 2 生成与裁判消融。请在启动前向用户确认采用以下哪一套方案：

#### 方案 A：Gemini OpenAI 兼容 API（推荐低成本方案）

1. 配置 `.env` 使用 Gemini 的 OpenAI 兼容端点：
   ```dotenv
   OPENAI_API_KEY=<填入_GEMINI_API_KEY>
   OPENAI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/

   OPENAI_GEN_MODEL=<如 gemini-2.5-flash 或 gemini-3-flash-preview>
   OPENAI_JUDGE_MODEL=<如 gemini-2.5-pro 或 gemini-3-pro-preview>
   # 复用本地缓存，0 Embedding 费用、免重建 Qdrant
   OPENAI_EMBED_MODEL=text-embedding-3-large

   RERANKER_MODEL=auto
   REDIS_URL=redis://localhost:6379/0
   ```
2. **严格控制变量（严禁混表）**：保留原 OpenAI（`gpt-6.2-sol` / `gpt-6.2-astra`）消融结果作为基线；使用同一对 Gemini 生成/裁判模型**独立运行完整对照轨迹**（至少覆盖 `v2`、`v3_m3`、`v4_m3`，或完整 `v1`–`v4_m3`），保存到独立 trace/summary 目录或在 `README.md` 分表对比。
3. **切换到 Gemini 前需完成的 4 处代码适配**：
   - **`tools` 与 `response_format(json_schema)` 兼容**：[src/generation/pipeline.py](../src/generation/pipeline.py) 的 `_generate_quant` 当前在同一请求中同时传入 `tools` 和 `response_format`。若所选 Gemini 型号（如 Gemini 2.x）返回 `400` 不支持两者同传，请将 `_generate_quant` 改为两段式：工具调用循环阶段不传 `response_format`，待模型停止调用工具（或达到最大轮次）后，再发起最终一轮不带 `tools`、仅带 `response_format=_FORMAT` 的请求输出结构化 JSON（同时更新相关 mock 测试）。
   - **`check_env.py` 兼容**：[scripts/check_env.py](../scripts/check_env.py) 目前会用 `/models` 精确校验 `OPENAI_GEN_MODEL`、`OPENAI_JUDGE_MODEL` 和 `OPENAI_EMBED_MODEL`。Gemini `/models` 返回的 ID 常带 `models/` 前缀，且不会包含本地缓存的 `text-embedding-3-large`；需兼容 `models/` 前缀并在复用本地缓存时支持跳过 `OPENAI_EMBED_MODEL` 远端探测。
   - **费用估算单价**：在 [src/utils/openai_client.py](../src/utils/openai_client.py) 的 `self._prices` 中补充所选 Gemini 模型的 `(input_usd, output_usd)` / 1M tokens 单价，确保 `USD/100 queries` 正常统计。
   - **多跳查询改写范围**：140 题中有 **51 题**（FinanceBench 23 + HKEX 28）会触发 [src/retrieval/reranker.py](../src/retrieval/reranker.py) 中的 `OPENAI_GEN_MODEL` 查询改写，切换 Gemini 后这 51 条会重新生成并写入 `openai_cache.db`。

#### 方案 B：使用原 OpenAI 账号少量额度

1. 保持 `.env` 中的 `OPENAI_GEN_MODEL=gpt-6.2-sol`、`OPENAI_JUDGE_MODEL=gpt-6.2-astra`、`OPENAI_EMBED_MODEL=text-embedding-3-large`，并将 `RERANKER_MODEL=auto`（GPU 下自动升级为 8,192-token `BAAI/bge-reranker-v2-m3`）。
2. 若未修改 `v1`/`v2` 逻辑，可直接复用现有 `v1`/`v2` trace 仅重跑受重排与拒答改造影响的 `v3`/`v4`（若同时修改了任务 1 的评测口径，需先确认 `v1`/`v2` 是否重跑裁判或重新评分）。

#### 方案 C：本地开源 GPU 模型（Ollama / vLLM，0 API 费用）

1. 启动支持 Function Calling 与 JSON Schema 的本地 OpenAI 兼容端点（如 Qwen2.5 / Qwen3 Instruct）。
2. 保持 `OPENAI_EMBED_MODEL=text-embedding-3-large` 复用本地向量缓存（`OPENAI_BASE_URL=http://localhost:11434/v1`），设置 `RERANKER_MODEL=auto`，单独运行完整对照轨迹并与原 OpenAI 基线分表呈现。

### 任务 4（可选性能优化）：细粒度并发锁与 GPU Redis 7 重压测

- 当前 [src/generation/pipeline.py](../src/generation/pipeline.py) 的 `self._cold_lock` 覆盖了检索、重排以及远程 OpenAI HTTP 生成全过程，导致多个并发冷请求被完全串行化（这是此前 GPU 10 并发压测 `P50 = 22,000 ms` 的主要原因）。
- 若需进一步提升并发吞吐与尾延迟，可重构为“按 `(cache_key, normalized_query)` 做 singleflight 去重 + 仅对本地 Qdrant / CrossEncoder 推理加锁，释放远程 LLM HTTP 调用并行度”，同步更新 [tests/test_api.py](../tests/test_api.py) 中的锁状态断言，并在 GPU Docker Compose + Redis 7 栈上重跑 Locust 压测更新 [load_test_stats.csv](../results/load_test_stats.csv)。

---

## 4. 环境校验与收尾工程约束

### A. GPU 环境与基线校验

```bash
uv sync --locked   # 若需显式指定 CUDA 后端，可用 UV_HTTP_TIMEOUT=180 uv pip install --torch-backend=cu126 -e .
uv run --no-sync python -c "from src.utils.device import detect_device, resolve_reranker_model; d = detect_device(); print(d, resolve_reranker_model('auto', d))"
uv run --no-sync python scripts/check_env.py
uv run --no-sync pytest -v tests/ -W error
```

### B. 端到端实验与图表收尾

```bash
# 1. 运行消融（按所选方案调整参数与输出路径）
uv run --no-sync python eval/run_ablation.py --benchmark all --versions v1 v2 v3 v4 --overwrite

# 2. 重新生成错误分析与全部 4 张 300-DPI 图表
uv run --no-sync python eval/error_analysis.py
uv run --no-sync python eval/plot_results.py \
  --gpu-comparison-csv results/gpu_reranker_comparison.csv \
  --load-test-csv results/load_test_stats.csv

# 3. 若改动了服务并发或缓存逻辑，停止本地进程后再启动 GPU Docker Compose + Redis 7 验证与压测
RERANKER_MODEL=auto docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
for cache in false true; do
  LOAD_TEST_USE_CACHE="$cache" uv run --no-sync locust -f eval/load_test.py --headless \
    -u 10 -r 2 -t 60s --host http://localhost:8000
done
docker compose down
```

### C. 强制工程约束

- **严禁伪造或混写指标**：所有数字必须逐字来自实际运行产物；若采用方案 A（Gemini）或方案 C（本地开源模型）更换了生成/裁判模型，必须在 [README.md](../README.md) 中明确标明模型版本并与原 OpenAI 基线分表对比。
- **Qdrant 单进程文件锁**：任何时刻不要同时运行 `eval/run_ablation.py` 与本地 `uvicorn` / Docker `api` 容器。
- **Trace 一致性**：最终提交前运行 `.venv/bin/pytest -v tests/ -W error`（含 `test_committed_traces_match_recomputed_deterministic_scores` 与 `test_src_has_no_module_level_eval_imports`）确认全部通过。
- **Git 仓库洁净**：推送前检查 `git status`，严禁提交 `.env`、`.venv/`、PDF、`data/qdrant_db/*`、`data/cache/*.db*`、`PLAN.md` 或 `*.tar.gz`。

---

## 5. 发给 GPU 设备 Agent 的接手 Prompt

在新 GPU 设备打开仓库后，可直接复制以下内容发给 Agent：

```text
请接手仓库 `git@github.com:jwuang/hk-finrag-eval.git`（分支 `main`）在当前 GPU 设备上的收尾优化与端到端实验。

请先完整阅读 `docs/GPU_HANDOFF.md`，了解当前已完成的基线、本地数据恢复方式，以及第 3 节列出的 4 项剩余任务（特别是任务 1 的 v4 拒答机制重构与任务 3 的 `BAAI/bge-reranker-v2-m3` 端到端消融）。

开始执行任何代码修改或消耗 API 额度的实验前，请先：
1. 检查当前设备的 GPU 环境（`nvidia-smi` / CUDA / `detect_device()`）、`data/` 下本地数据（`qdrant_db/`、`openai_cache.db`、基准与 PDF）是否已就位，以及 `.env` 的当前模型与密钥配置。
2. 简要向我汇报本地检查结果，并请我确认本次：
   - 采用第 3 节任务 3 中的 **方案 A（Gemini）**、**方案 B（OpenAI）** 还是 **方案 C（本地开源模型）**；
   - 除了必做的 **任务 1 + 任务 3** 外，是否一并执行可选的 **任务 2（多跳子查询向量化）** 与 **任务 4（细粒度并发锁 + Redis 7 重压测）**。

在我确认具体方案后，严格按照 `docs/GPU_HANDOFF.md` 的步骤与第 4 节约束执行，最终基于真实产物更新 `README.md`、`results/error_analysis.md`、图表和 `results/cv_bullets_draft.md`，跑通 `pytest -v tests/ -W error`，关闭容器并将干净的改动提交推送到 `origin main`。
```
