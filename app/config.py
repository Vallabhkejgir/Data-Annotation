"""Configuration settings for Frontier Labeler."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _parse_csv(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


@dataclass
class Settings:
    sqlite_db_path: str = field(
        default_factory=lambda: os.getenv("SQLITE_DB_PATH", "frontier_labeler.db")
    )
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "mock")
    )
    upstream_base_url: str = field(
        default_factory=lambda: os.getenv(
            "UPSTREAM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    model_gate_api_key: str = field(
        default_factory=lambda: os.getenv("MODEL_GATE_API_KEY", "")
    )
    fast_model: str = field(
        default_factory=lambda: os.getenv("FAST_MODEL", "gemini-flash-lite-latest")
    )
    frontier_model: str = field(
        default_factory=lambda: os.getenv("FRONTIER_MODEL", "gemini-4-carbon")
    )
    confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("CONFIDENCE_THRESHOLD", "0.78"))
    )
    relevance_floor: float = field(
        default_factory=lambda: float(os.getenv("RELEVANCE_FLOOR", "0.22"))
    )
    pass1_high_margin_score: float = field(
        default_factory=lambda: float(os.getenv("PASS1_HIGH_MARGIN_SCORE", "0.52"))
    )
    clean_audit_sample_rate: float = field(
        default_factory=lambda: float(os.getenv("CLEAN_AUDIT_SAMPLE_RATE", "0.20"))
    )
    max_tool_retries: int = field(
        default_factory=lambda: int(os.getenv("MAX_TOOL_RETRIES", "3"))
    )
    tool_retry_base_delay_sec: float = field(
        default_factory=lambda: float(os.getenv("TOOL_RETRY_BASE_DELAY_SEC", "0.01"))
    )
    max_react_steps: int = field(
        default_factory=lambda: int(os.getenv("MAX_REACT_STEPS", "4"))
    )
    mandatory_review_categories: list[str] = field(
        default_factory=lambda: _parse_csv(
            os.getenv(
                "MANDATORY_REVIEW_CATEGORIES",
                "BIO_CHEM_HAZARD,CSAM_CRITICAL,CYBER_EXPLOIT_ZERO_DAY",
            )
        )
    )

    @property
    def effective_api_key(self) -> str:
        return self.model_gate_api_key or self.gemini_api_key


def get_settings() -> Settings:
    return Settings()
