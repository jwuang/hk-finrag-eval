"""Gate 7 Locust workload. All users in the headless run share one query sampler."""

import csv
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from filelock import FileLock
from locust import HttpUser, between, events, task
from locust.env import Environment
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from eval.validate_benchmark import atomic_text, read_samples
from src.config import Settings
from src.schemas import PipelineVersion

logger = logging.getLogger(__name__)

# Fallback originals from each file. The six with paraphrases form the hot set.
BENCHMARK_EXAMPLES: dict[str, dict[str, str | None]] = {
    "hkex_verified.jsonl": {
        "What was HSBC Holdings’ consolidated net interest income for fiscal year 2025, in millions of US dollars?":
            "What was HSBC Holdings' consolidated net interest income for FY 2025, in US$ millions?",
        "What interest revenue did Meituan include in consolidated revenues for fiscal year 2025, in RMB thousands?":
            "What interest revenue did Meituan include in its consolidated revenues for FY 2025, in RMB thousands?",
        "What was Tencent Holdings’ non-IFRS operating profit for fiscal year 2025, in RMB million?":
            "What was Tencent Holdings' non-IFRS operating profit for FY 2025, in RMB millions?",
        "How many ordinary shares did HSBC Holdings issue under its employee share plans in fiscal year 2025?": None,
        "What was Meituan’s consolidated gross profit margin for fiscal 2025, rounded to one decimal place?": None,
    },
    "financebench_eval.jsonl": {
        "Did AMD report customer concentration in FY22?":
            "Did AMD report any customer concentration in FY 2022?",
        "Who are the primary customers of Boeing as of FY2022?":
            "Who were Boeing's primary customers as of FY 2022?",
        "What was the largest liability in American Express's Balance Sheet in 2022?":
            "What was the largest liability on American Express's 2022 balance sheet?",
        "Is Boeing's business subject to cyclicality?": None,
        "What drove the increase in Ulta Beauty's merchandise inventories balance at end of FY2023?": None,
    },
}


def load_questions(directory: Path = Settings.benchmarks_dir) -> list[str]:
    questions: list[str] = []
    for filename, fallback in BENCHMARK_EXAMPLES.items():
        path = directory / filename
        if path.is_file():
            questions.extend(sample.question for sample in read_samples(path))
        else:
            logger.warning("Using embedded questions for missing benchmark %s", path)
            questions.extend(fallback)
    return list(dict.fromkeys(questions))


class QuerySampler:
    def __init__(self, questions: Sequence[str], *, include_paraphrases: bool = True) -> None:
        if not questions:
            raise ValueError("The benchmark contains no questions")
        self._random = random.Random(42)  # Comparable request sequences in both cache modes.
        self._questions = list(questions)
        self._hot = {
            question: (paraphrase if include_paraphrases else question)
            for pairs in BENCHMARK_EXAMPLES.values()
            for question, paraphrase in pairs.items()
            if paraphrase and question in questions
        } or {question: question for question in questions[:6]}
        self._remaining = self._random.sample(self._questions, len(self._questions))
        # Introduce the hot originals in measured traffic before offering their replays.
        self._remaining.sort(key=lambda question: question in self._hot)
        self._replays: list[str] = []
        self._unique_slots: list[bool] = []

    def next_question(self) -> str:
        if not self._unique_slots:
            self._unique_slots = [True] * 6 + [False] * 3
            self._random.shuffle(self._unique_slots)
            self._unique_slots.append(True)
        if not self._unique_slots.pop():
            return self._random.choice(self._replays)
        if not self._remaining:
            self._remaining = self._random.sample(self._questions, len(self._questions))
        question = self._remaining.pop()
        if question in self._hot and question not in self._replays:
            self._replays.extend(dict.fromkeys((question, self._hot[question])))
        return question


class LoadSettings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LOAD_TEST_")

    version: PipelineVersion = PipelineVersion.V4
    use_cache: bool = True
    include_paraphrases: bool = True
    mode_label: str | None = None
    output_csv: Path = Settings.results_dir / "load_test_stats.csv"
    request_timeout: float = Field(default=360.0, gt=0, allow_inf_nan=False)

    @property
    def mode(self) -> str:
        return self.mode_label or f"{self.version.value}_{'cached' if self.use_cache else 'uncached'}"


@dataclass
class LoadRun:
    settings: LoadSettings
    sampler: QuerySampler
    cache_hits: int = 0
    server_5xx_count: int = 0


@events.test_start.add_listener
def start_run(environment: Environment, **_: Any) -> None:
    settings = LoadSettings()
    environment.finrag = LoadRun(
        settings, QuerySampler(load_questions(), include_paraphrases=settings.include_paraphrases)
    )
    # Locust otherwise kills in-flight cold queries at the 60s cutoff, censoring the tail.
    if not environment.stop_timeout:
        environment.stop_timeout = settings.request_timeout


class FinancialUser(HttpUser):
    wait_time = between(0.2, 0.8)

    @task
    def query(self) -> None:
        run: LoadRun = self.environment.finrag
        payload = {
            "question": run.sampler.next_question(),
            "version": run.settings.version.value,
            "use_cache": run.settings.use_cache,
        }
        with self.client.post(
            "/v1/query", json=payload, timeout=run.settings.request_timeout,
            catch_response=True, allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                if 500 <= response.status_code < 600:
                    run.server_5xx_count += 1
                if response.status_code:  # Locust preserves the transport error on status 0.
                    response.failure(f"HTTP {response.status_code}")
                return
            try:
                hit = response.json()["cache_hit"]
            except (ValueError, KeyError, TypeError):
                hit = None
            if isinstance(hit, bool):
                run.cache_hits += hit
            else:
                response.failure("Query response is missing a boolean cache_hit")


CSV_COLUMNS = (
    "mode", "version", "use_cache", "total_requests", "failure_count", "error_rate",
    "server_5xx_count", "cache_hit_rate", "rps", "p50_ms", "p95_ms", "mean_ms", "max_ms",
    "duration_s",
)


def write_summary(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_name(f".{path.name}.lock")):
        rows = {}
        if path.exists():
            with path.open(encoding="utf-8", newline="") as source:
                reader = csv.DictReader(source)
                if reader.fieldnames and tuple(reader.fieldnames) != CSV_COLUMNS:
                    raise ValueError(f"Unexpected load test CSV header in {path}")
                rows = {old["mode"]: old for old in reader}
        rows[row["mode"]] = row
        with atomic_text(path) as out:
            writer = csv.DictWriter(out, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(rows.values())


@events.quitting.add_listener
def finish_run(environment: Environment, **_: Any) -> None:
    """Record completed client requests, taking cache flags from successful replies only."""
    stats = environment.stats.total
    if not stats.num_requests:
        return
    run: LoadRun = environment.finrag
    settings = run.settings
    successes = stats.num_requests - stats.num_failures
    write_summary(settings.output_csv, {
        "mode": settings.mode,
        "version": settings.version.value,
        "use_cache": str(settings.use_cache).lower(),
        "total_requests": stats.num_requests,
        "failure_count": stats.num_failures,
        "error_rate": stats.fail_ratio,
        "server_5xx_count": run.server_5xx_count,
        "cache_hit_rate": run.cache_hits / successes if successes else None,
        "rps": stats.total_rps,
        "p50_ms": stats.get_response_time_percentile(0.5),
        "p95_ms": stats.get_response_time_percentile(0.95),
        "mean_ms": stats.avg_response_time,
        "max_ms": stats.max_response_time,
        "duration_s": stats.last_request_timestamp - stats.start_time,
    })
    # This process-wide diagnostic must not contribute to query timings or the run's hit rate.
    try:
        response = requests.get(f"{environment.host.rstrip('/')}/metrics", timeout=5)
        response.raise_for_status()
        logger.info("Server /metrics cache_hit_ratio=%s", response.json()["cache_hit_ratio"])
    except (requests.RequestException, ValueError, TypeError, KeyError) as exc:
        logger.warning("Could not read server cache_hit_ratio: %s", exc)
