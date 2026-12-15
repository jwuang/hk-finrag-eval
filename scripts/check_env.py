"""Check Phase 0 dependencies, live model access and persistent cache replays."""

from __future__ import annotations

import argparse
import importlib
import os
import sqlite3
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam

    from src.config import Settings
    from src.utils.openai_client import OpenAIClient


CORE_IMPORTS = (
    "openai",
    "pydantic",
    "pydantic_settings",
    "dotenv",
    "pymupdf",
    "pdfplumber",
    "qdrant_client",
    "rank_bm25",
    "sentence_transformers",
    "redis",
    "fakeredis",
    "fastapi",
    "uvicorn",
    "tenacity",
    "matplotlib",
    "locust",
    "filelock",
    "requests",
    "pytest",
    "httpx",
    "tqdm",
    "numpy",
)


def _check_imports() -> bool:
    # Locust normally patches the HTTP and threading modules at import time.
    os.environ["LOCUST_SKIP_MONKEY_PATCH"] = "1"
    failures = []
    for name in CORE_IMPORTS:
        try:
            importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001 -- report all broken dependencies in one run.
            failures.append(f"{name} ({type(exc).__name__}: {exc})")
    if failures:
        print("FAIL dependency imports\n  " + "\n  ".join(failures), file=sys.stderr)
        return False
    print(f"Core imports passed ({len(CORE_IMPORTS)} packages)")
    return True


def _check_api(client: OpenAIClient, settings: Settings) -> bool:
    available = client.list_models()
    print(f"Account catalog contains {len(available)} models")
    accessible = True
    for key, model in (
        ("OPENAI_GEN_MODEL", settings.openai_gen_model),
        ("OPENAI_JUDGE_MODEL", settings.openai_judge_model),
        ("OPENAI_EMBED_MODEL", settings.openai_embed_model),
    ):
        if model in available:
            print(f"{key}={model} [available]")
            continue
        accessible = False
        family = model.rsplit("/", 1)[-1].split("-", 1)[0].casefold()
        matches = [
            m
            for m in available
            if m.rsplit("/", 1)[-1].casefold().startswith(family)
            or (key == "OPENAI_EMBED_MODEL" and "embed" in m.casefold())
        ]
        print(f"FAIL {key}={model} is unavailable. Update {key} in .env.", file=sys.stderr)
        print(f"  Available matching models: {', '.join(matches) or '(none)'}", file=sys.stderr)
        if not matches:
            print(f"  Account model IDs: {', '.join(available) or '(none)'}", file=sys.stderr)
    if not accessible:
        return False

    # Stable probes let a previously verified checkout replay both calls at zero cost.
    texts = ["HK-FinRAG environment check"]
    first_embedding = client.embed_texts(texts)
    second_embedding = client.embed_texts(texts)
    if not (
        second_embedding.cache_hit and first_embedding.embeddings == second_embedding.embeddings
    ):
        raise ValueError("Embedding SQLite replay failed")
    print(
        f"Embedding: first cache_hit={first_embedding.cache_hit}, repeat cache_hit={second_embedding.cache_hit}"
    )

    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": "Reply with OK."}]
    first_chat = client.chat_completion(messages, max_tokens=128)
    second_chat = client.chat_completion(messages, max_tokens=128)
    if not (
        first_chat.content and second_chat.cache_hit and first_chat.content == second_chat.content
    ):
        raise ValueError("Completion content or SQLite replay failed")
    print(
        f"Completion: first cache_hit={first_chat.cache_hit}, repeat cache_hit={second_chat.cache_hit}"
    )
    print(f"Session usage {client.session_usage.model_dump_json()}")
    return True


def main() -> int:
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(f"Python {sys.version.split()[0]}")
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        print("FAIL Python >=3.11,<3.14 is required", file=sys.stderr)
        return 1
    try:
        from src.config import configure_logging, get_settings

        settings = get_settings()
    except ImportError as exc:
        print(f"FAIL loading settings dependency ({exc})", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"FAIL loading project settings ({type(exc).__name__})", file=sys.stderr)
        return 1
    if settings.openai_api_key is None:
        print("FAIL OPENAI_API_KEY is unset. Set it in .env or the environment.", file=sys.stderr)
        return 1
    configure_logging("WARNING")
    if not _check_imports():
        return 1

    from openai import APIConnectionError, APIStatusError, OpenAIError

    from src.utils.device import detect_device, resolve_reranker_model
    from src.utils.openai_client import OpenAIClient

    device = detect_device()
    print(f"Device {device} | reranker {resolve_reranker_model(settings.reranker_model, device)}")
    try:
        with OpenAIClient(settings) as client:
            if not _check_api(client, settings):
                return 1
    except APIStatusError as exc:
        print(
            f"FAIL OpenAI HTTP {exc.status_code} ({exc.code or type(exc).__name__})",
            file=sys.stderr,
        )
        return 1
    except APIConnectionError:
        print("FAIL connecting to OpenAI. Check OPENAI_BASE_URL and connectivity.", file=sys.stderr)
        return 1
    except (OpenAIError, sqlite3.Error, OSError, ValueError) as exc:
        print(f"FAIL {exc}", file=sys.stderr)
        return 1
    print("Phase 0 environment check passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
