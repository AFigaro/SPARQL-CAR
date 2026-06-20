"""Configuration loading for the paper version of the Text2SPARQL pipeline."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class RuntimeConfig(BaseModel):
    """Runtime configuration for the paper-oriented pipeline."""

    # LLM backend
    llm_backend: str = "vllm"

    # LLM model names
    generation_model: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
    judge_model: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"
    repair_model: str = "Qwen/Qwen2.5-Coder-32B-Instruct-AWQ"

    # LLM temperatures
    temperature_generation: float = 0.0
    temperature_judges: float = 0.0
    temperature_repair: float = 0.0

    # vLLM-specific settings
    gpu_memory_utilization: float = 0.85
    max_model_len: int = 8192
    enforce_eager: bool = True
    max_tokens: int = 4096
    tensor_parallel_size: int = 1
    disable_custom_all_reduce: bool = False

    # Pipeline parameters
    max_syntax_attempts: int = 10
    max_semantic_attempts: int = 10
    judge_mode: str = "single_judge"  # single_judge | parallel_judges | sequential_judges
    stop_judges_on_ok: bool = False

    # Fixed context settings
    entity_top_k: int = 5
    relation_top_k: int = 3
    class_top_k: int = 3
    dbpedia_spotlight_base_url: str = "https://api.dbpedia-spotlight.org"

    # Prompt-bank overrides (key -> relative or absolute file path)
    prompt_files: dict[str, str] = Field(default_factory=dict)

    # Validation parameters
    request_timeout_sec: int = 30

    # Dataset configs (dataset_id -> dict of settings)
    datasets: dict[str, dict] = Field(default_factory=dict)

    @property
    def syntax_attempt_limit(self) -> int:
        return self.max_syntax_attempts

    @property
    def semantic_attempt_limit(self) -> int:
        return self.max_semantic_attempts


def _load_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if (
            key in merged
            and isinstance(merged[key], dict)
            and isinstance(value, dict)
        ):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(path: str, base_path: str | None = None) -> RuntimeConfig:
    """Load a YAML config file and return a merged RuntimeConfig."""
    raw = _load_yaml(path)
    if base_path:
        raw = _deep_merge(_load_yaml(base_path), raw)
    return RuntimeConfig(**raw)
