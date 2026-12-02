"""Central, environment-driven configuration. No secrets are hardcoded."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
VALID_LLM_PROVIDERS = ("hf_inference", "hf_local")


class ConfigError(ValueError):
    """Raised when configuration values are invalid."""


def _env(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


@dataclass(frozen=True)
class Settings:
    """Immutable application settings. Build with :meth:`from_env`."""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    llm_provider: str = "hf_inference"
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    hf_token: str | None = field(default=None, repr=False)  # hidden from repr/logs
    chunk_size: int = 1000
    chunk_overlap: int = 150
    top_k: int = 5
    min_score: float = 0.30
    embedding_batch_size: int = 32
    max_new_tokens: int = 512
    temperature: float = 0.1
    log_level: str = "INFO"
    papers_dir: Path = ROOT_DIR / "data" / "papers"
    index_dir: Path = ROOT_DIR / "data" / "index"
    log_dir: Path = ROOT_DIR / "logs"

    @classmethod
    def from_env(cls, env_file: Path | None = None) -> "Settings":
        """Load settings from the environment (and optional .env), then validate."""
        load_dotenv(env_file or ROOT_DIR / ".env")
        try:
            settings = cls(
                embedding_model=_env("RPIS_EMBEDDING_MODEL", cls.embedding_model),
                llm_provider=_env("RPIS_LLM_PROVIDER", cls.llm_provider),
                llm_model=_env("RPIS_LLM_MODEL", cls.llm_model),
                hf_token=os.getenv("HF_TOKEN") or None,
                chunk_size=int(_env("RPIS_CHUNK_SIZE", str(cls.chunk_size))),
                chunk_overlap=int(_env("RPIS_CHUNK_OVERLAP", str(cls.chunk_overlap))),
                top_k=int(_env("RPIS_TOP_K", str(cls.top_k))),
                min_score=float(_env("RPIS_MIN_SCORE", str(cls.min_score))),
                log_level=_env("RPIS_LOG_LEVEL", cls.log_level).upper(),
            )
        except ValueError as exc:
            raise ConfigError(f"Invalid numeric value in environment: {exc}") from exc
        settings.validate()
        return settings

    def validate(self) -> None:
        """Raise :class:`ConfigError` if any value is out of range."""
        if self.chunk_size < 100:
            raise ConfigError("chunk_size must be >= 100")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ConfigError("chunk_overlap must be >= 0 and < chunk_size")
        if self.top_k < 1:
            raise ConfigError("top_k must be >= 1")
        if not -1.0 <= self.min_score <= 1.0:
            raise ConfigError("min_score must be within [-1, 1]")
        if self.llm_provider not in VALID_LLM_PROVIDERS:
            raise ConfigError(f"llm_provider must be one of {VALID_LLM_PROVIDERS}, got {self.llm_provider!r}")

    def ensure_dirs(self) -> None:
        """Create data/log directories if missing."""
        for path in (self.papers_dir, self.index_dir, self.log_dir):
            path.mkdir(parents=True, exist_ok=True)

    @property
    def has_hf_token(self) -> bool:
        return bool(self.hf_token)
