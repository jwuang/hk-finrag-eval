# HK-FinRAG 跨设备 GPU 交接与执行方案指南

本文档用于指导在新的 GPU 设备上接续完成 **HK-FinRAG** 的容器化验证（Docker Compose + 真实 Redis 7）与 GPU 重跑实验，提供按 API 额度预算划分的 4 套执行方案，供在新设备上确认选择。

---

## 1. 当前仓库状态

- **远程仓库**：`git@github.com:jwuang/hk-finrag-eval.git`（分支 `main`，基于提交 `f7a56ab`）
- **已完成阶段（Phase 0–7）**：
  - 全部核心代码（PDF 解析、混合检索 + Cross-Encoder 重排、AST 数值沙箱、两阶段拒答守卫、Redis/fakeredis 语义缓存、FastAPI 服务与 3 层评测框架）均已实现。
  - **140 题双轨基准**（60 条 FinanceBench + 80 条验证通过的 HKEX 问题）已锁定。
  - **CPU 全量消融（700 traces）**、错误分析（`results/error_analysis.md`）、3 张图表（`results/charts/`）及 **Locust 并发压测**（`results/load_test_stats.csv`，0 失败 / 0 HTTP 5xx）均已实测落盘。
  - **全量单元测试**：`450 passed`（`-W error`，0 warnings）。
- **GPU 与容器化改造就绪（提交 `f7a56ab`）**：
  - `Dockerfile`：支持 `ARG TORCH_BACKEND=cpu`、`ARG TORCH_INDEX_URL=""`、`UV_HTTP_TIMEOUT=180`、非 root 用户缓存目录 `/home/finrag/.cache/huggingface` 以及 `HEALTHCHECK --start-period=300s`。
  - `docker-compose.yml`：配置 `redis:7-alpine` 与 `api`，新增命名卷 `hf_cache:/home/finrag/.cache/huggingface`。
  - `docker-compose.gpu.yml`：NVIDIA GPU 叠加配置，默认 `TORCH_BACKEND=${TORCH_BACKEND:-cu126}`、`RERANKER_MODEL=${RERANKER_MODEL:-auto}`，保留 1 块 NVIDIA GPU 资源。
  - `.dockerignore`：排除本地数据、缓存、`.env`、`.venv` 等非构建文件。
  - `src/retrieval/reranker.py`：设备自适应 `CrossEncoder` `batch_size`（CPU = `4`，CUDA / MPS = `16`）。

---

## 2. 本地非 Git 数据迁移说明

以下本地资产已被 `.gitignore` 排除，不会随 `git clone` 下载。

### 方式 A：解压已打包的数据压缩包（推荐，免重解析与免重建向量库）

- **文件名**：`hk-finrag-local-data-bundle.tar.gz`（约 `1.2 GB`，原数据约 `3.6 GB`）
- **SHA-256**：`6342a17d78d5c38040a36a96a3e78449cefcc2c7ea195d02096e31e5579a9af6`
- **包含路径**（均保持相对仓库根目录的路径，已做 SQLite WAL checkpoint，**不含 `.env` 与 `.lock`**）：
  - `data/raw_pdfs/hkex/`（4 份 HKEX 年报 PDF：Alibaba / HSBC / Meituan / Tencent）
  - `data/raw_pdfs/financebench/`（22 份 FinanceBench SEC PDF）
  - `data/parsed/`（`v1` / `v2` 解析切片与 HKEX 核心页索引）
  - `data/qdrant_db/`（预建本地 Qdrant 向量库 `v1_naive` + `v2_table_aware`，38,004 条 3072 维向量）
  - `data/cache/openai_cache.db`（39,372 条历史 Embedding / LLM 响应缓存）

在新 GPU 设备克隆仓库并把压缩包放到仓库根目录后执行：

```bash
git clone git@github.com:jwuang/hk-finrag-eval.git
cd hk-finrag-eval
tar -xzf hk-finrag-local-data-bundle.tar.gz
rm -f hk-finrag-local-data-bundle.tar.gz HANDOFF_BUNDLE_README.md
```

### 方式 B：最小化传输与全量重建（仅需拷贝 21 MB HKEX PDF）

若仅拷贝 4 份 HKEX PDF 到 `data/raw_pdfs/hkex/`，可在新设备上执行以下命令重建（`vector_store --build` 需调用 Embedding API 将 38,004 个切片向量化）：

```bash
uv run python eval/fetch_financebench.py --limit 60
uv run python -m src.ingestion.naive_parser --corpus all
uv run python -m src.ingestion.table_aware_parser --corpus all
uv run python -m src.retrieval.vector_store --build
```

### `.env` 配置模板（切勿提交至 Git）

在仓库根目录创建 `.env`（模型配置请依据你选择的下述方案填写）：

```dotenv
OPENAI_API_KEY=<填入对应平台的API_KEY>
OPENAI_BASE_URL=

OPENAI_GEN_MODEL=gpt-6.2-sol
OPENAI_JUDGE_MODEL=gpt-6.2-astra
OPENAI_EMBED_MODEL=text-embedding-3-large

# 方案 1 保持 BAAI/bge-reranker-base；方案 2/3/4 使用 GPU 升级重排时设为 auto
RERANKER_MODEL=auto
REDIS_URL=redis://localhost:6379/0
```

> **提示**：只要复用迁移过去的 `data/qdrant_db/`，就必须保持 `OPENAI_EMBED_MODEL=text-embedding-3-large`（3072 维）不变；更换 Embedding 模型需运行 `uv run python -m src.retrieval.vector_store --build` 重建索引。

---

## 3. 四套待决策执行方案（按 API 额度预算划分）

### 方案 1：0 API 额度 — 复用历史缓存完成容器验证与 GPU 提速验证

适合 **没有剩余 API 额度、希望零费用完成 Docker+Redis 7 验证及 GPU 算力对比** 的场景：

1. 解压 `hk-finrag-local-data-bundle.tar.gz`，`.env` 保持与历史缓存完全一致的模型配置：
   ```dotenv
   OPENAI_GEN_MODEL=gpt-6.2-sol
   OPENAI_JUDGE_MODEL=gpt-6.2-astra
   OPENAI_EMBED_MODEL=text-embedding-3-large
   RERANKER_MODEL=BAAI/bge-reranker-base
   ```
2. **Docker + 真实 Redis 7 冒烟验证（0 新增 API 调用）**：
   - 预置的 2 条 HSBC 冷查询与改写查询已存在于 `data/cache/openai_cache.db` 中，保持上述模型不变即可 0 新增费用完成容器就绪、真实 Redis 7 写入与热命中验证。
3. **GPU 延迟与 Locust 并发压测（0 新增 API 调用）**：
   - 将 `BAAI/bge-reranker-base` 运行在 GPU（`cuda` / `mps`，`batch_size=16`）上，140 道基准原题及 `eval/load_test.py` 中的 6 组真实改写句均 100% 命中 `openai_cache.db`，可直接测得 GPU 相比 CPU 的重排延迟下降与 Locust 吞吐提升。
4. **纯检索指标对比（0 LLM 费用）**：
   - 140 条查询的 Embedding 向量均已缓存在 `openai_cache.db`，无需调用任何生成或裁判 LLM，即可在 GPU 上单独评测 8,192-token `BAAI/bge-reranker-v2-m3` 相对 512-token `BAAI/bge-reranker-base` 的 `Page Recall@5/@10` 与 `MRR` 变化。

---

### 方案 2：0 API 费用 — GPU 本地开源模型（Ollama / vLLM）

适合 **GPU 显存充足、希望用本地开源模型完全替代付费 API 重跑全量生成与评测** 的场景：

1. 在本机 GPU 启动支持 Function Calling 的开源模型（如通过 Ollama 或 vLLM 提供 Qwen2.5 / Qwen3 Instruct 系列的 OpenAI 兼容端点）。
2. 修改 `.env`（利用 [src/config.py](../src/config.py) 原生支持的 `OPENAI_BASE_URL`）：
   ```dotenv
   OPENAI_API_KEY=local
   OPENAI_BASE_URL=http://localhost:11434/v1   # 或 vLLM 地址
   OPENAI_GEN_MODEL=<本地模型名>
   OPENAI_JUDGE_MODEL=<本地模型名>
   # 保留下方两项并拷贝 data/qdrant_db + openai_cache.db，可让 140 题查询向量继续命中本地缓存
   OPENAI_EMBED_MODEL=text-embedding-3-large
   RERANKER_MODEL=auto
   ```
   - *(如需 100% 离线支持任意全新提问的向量化，可同步将 `OPENAI_EMBED_MODEL` 改为本地 Embedding 模型如 `bge-m3`，并执行 `uv run python -m src.retrieval.vector_store --build` 重建索引。)*
3. 运行 `uv sync --locked` 后重跑消融（`uv run python eval/run_ablation.py --benchmark all --versions v1 v2 v3 v4 --overwrite`）、错误分析、图表与 GPU + Redis 7 Locust 压测。

---

### 方案 3：极低成本 — 切换 OpenAI 兼容廉价 API

适合 **愿花费极低成本（通常几元人民币 / <$1）接入云端支持 tool calling 的模型重跑 GPU 消融** 的场景：

1. 修改 `.env` 中的 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`OPENAI_GEN_MODEL`、`OPENAI_JUDGE_MODEL` 为 DeepSeek、通义千问（DashScope）、OpenRouter 等支持函数调用的兼容端点。
2. 保留拷贝的 `data/qdrant_db/` 与 `data/cache/openai_cache.db`（维持 `OPENAI_EMBED_MODEL=text-embedding-3-large` 免去建库与查询向量调用），并将 `RERANKER_MODEL=auto`。
3. 仅重跑受 GPU 长上下文重排影响的 `v3` 与 `v4`（`v1`/`v2` 不调用 reranker）：
   ```bash
   uv run python eval/run_ablation.py --benchmark all --versions v3 v4 --overwrite
   ```
4. 接着执行 `eval/error_analysis.py`、`eval/plot_results.py` 与 Docker + Redis 7 + Locust 压测。

---

### 方案 4：少量原 OpenAI 额度 — 最小化消耗重跑关键版本

适合 **仍有少量原账号额度、希望沿用同系列模型直接获得 `bge-reranker-v2-m3` 对比结果** 的场景：

1. 解压 `hk-finrag-local-data-bundle.tar.gz`，直接省去 38,004 条建库 Embedding 以及 `v1`/`v2` 的历史缓存消耗。
2. `.env` 保持 `OPENAI_GEN_MODEL=gpt-6.2-sol`、`OPENAI_JUDGE_MODEL=gpt-6.2-astra`、`OPENAI_EMBED_MODEL=text-embedding-3-large`，并将 `RERANKER_MODEL=auto`（GPU 下自动升级为 8,192-token `BAAI/bge-reranker-v2-m3`）。
3. 仅对用到 reranker 的版本执行重跑（或按需只跑 `v4` 140 题）：
   ```bash
   uv run python eval/run_ablation.py --benchmark all --versions v3 v4 --overwrite
   ```
4. 重新生成 `eval/error_analysis.py`、`eval/plot_results.py`，再完成 Docker + Redis 7 冒烟与 Locust 压测。

---

## 4. 通用收尾步骤与工程约束

### A. 环境与基线校验

```bash
uv sync --locked   # 若需指定 CUDA 版本，可用 uv pip install --torch-backend=cu126 -e .
uv run python -c "from src.utils.device import detect_device, resolve_reranker_model; print(detect_device(), resolve_reranker_model('auto'))"
uv run python scripts/check_env.py
uv run pytest -q -W error
```

### B. Docker Compose + 真实 Redis 7 端到端冒烟验证

*(启动容器前请先关闭本地 `uvicorn` 或 `eval/run_ablation.py`，避免争抢本地 `data/qdrant_db/` 文件锁。)*

```bash
# GPU 容器启动（需宿主机已安装 NVIDIA Container Toolkit；CPU 验证可去掉 -f docker-compose.gpu.yml）
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
# 若网络访问 download-r2.pytorch.org 较慢或超时，可附加镜像构建参数，例如：
# docker compose -f docker-compose.yml -f docker-compose.gpu.yml build --build-arg TORCH_INDEX_URL=https://mirrors.nju.edu.cn/pytorch/whl/cu126
# docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d
```

等待容器就绪后执行以下核验：

1. `curl -sf http://127.0.0.1:8000/health` 返回 `"ready": true` 且 `"cache_backend": "redis"`；`docker compose ps` 显示 `redis` 与 `api` 均为 `healthy`。
2. 向 `POST /v1/query` 发送验证请求（`version="v4"`, `use_cache=true`）：
   - **冷查询**：`"What was HSBC Holdings’ consolidated net interest income for fiscal year 2025, in millions of US dollars?"` → 确认 `cache_hit: false`、`numeric_value: 34794.0`。
   - **自然改写命中**：`"What was HSBC Holdings' consolidated net interest income for FY 2025, in US$ millions?"` → 确认 `cache_hit: true` 且毫秒级返回。
3. 核查 Redis 键数量与指标：
   ```bash
   docker compose exec -T redis redis-cli DBSIZE   # 预期 >= 1
   curl -s http://127.0.0.1:8000/metrics
   ```
4. 若后续要运行本地消融脚本，先停止容器释放 Qdrant 锁：
   ```bash
   docker compose down
   ```

### C. Locust 并发压测与文档更新

启动带真实 Redis 7 的 API（推荐直接用验证通过的 GPU Docker Compose 栈）后运行：

```bash
for cache in false true; do
  LOAD_TEST_USE_CACHE="$cache" uv run locust -f eval/load_test.py --headless \
    -u 10 -r 2 -t 60s --host http://localhost:8000
done
```

随后依据真实脚本输出更新 `README.md` 与 `results/cv_bullets_draft.md`，运行 `uv run pytest -q -W error` 确认全绿，最后提交并推送到 `main`。

### D. 强制工程约束

- **严禁伪造或混写指标**：所有数字必须逐字来自实际运行产物；若方案 2 / 方案 3 更换了生成或裁判模型，必须在 `README.md` 中如实标明实际使用的模型名称，并与 `git show dcc15ed:results/ablation_summary.csv` 中的原 CPU 基线分列对比，不得混在同一模型名下。
- **Qdrant 单进程文件锁**：任何时刻不要同时运行 `eval/run_ablation.py` 与 `uvicorn` / Docker `api` 容器。
- **Git 仓库洁净**：提交推送前检查 `git status`，严禁将 `.env`、`.venv/`、PDF、`data/qdrant_db/*`、`data/cache/*.db*`、`PLAN.md` 或 `*.tar.gz` 提交到远程仓库。

---

## 5. 发给新设备 Agent 的通用接手 Prompt

在新设备上打开仓库后，可直接复制以下内容发给 Agent：

```text
请接手仓库 `git@github.com:jwuang/hk-finrag-eval.git`（分支 `main`）在当前 GPU 设备上的收尾验证与后续实验。

请先完整阅读仓库中的 `docs/GPU_HANDOFF.md`，了解当前完成进度、本地数据资产恢复方式、Docker+Redis 7 验证流程与四套按 API 额度划分的执行方案（方案 1–4）。

开始执行任何消耗 API 额度或重跑消融的步骤前，请先：
1. 检查当前设备的 GPU 环境（`nvidia-smi` / CUDA / MPS）、`data/` 下本地数据是否已解压就位，以及 `.env` 的当前模型与密钥配置。
2. 简要向我汇报本地检查结果，并请我确认本次采用 `docs/GPU_HANDOFF.md` 中的**方案 1、方案 2、方案 3 还是方案 4**。

在我确认具体方案后，严格按照 `docs/GPU_HANDOFF.md` 中对应方案的步骤与第 4 节通用收尾约束执行：完成环境校验、Docker Compose + 真实 Redis 7 端到端冒烟测试、对应范围的 GPU 重跑 / 压测，最后严格基于真实脚本输出更新 `README.md` 与 `results/cv_bullets_draft.md`，运行 `uv run pytest -q -W error` 确认全绿，关闭容器并将最终改动推送至 `origin main`。
```
