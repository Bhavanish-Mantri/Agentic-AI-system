"""Configuration management using environment variables and python-dotenv."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    groq_api_key: str
    tavily_api_key: str
    groq_model: str = DEFAULT_GROQ_MODEL
    max_execution_steps: int = 12
    max_tool_retries: int = 2
    request_timeout: int = 15
    outputs_dir: Path = BASE_DIR / "outputs"

    def validate_required_keys(self) -> list[str]:
        """Return a list of missing required API key environment variable names."""
        missing: list[str] = []
        if not self.groq_api_key or self.groq_api_key == "your_groq_api_key_here":
            missing.append("GROQ_API_KEY")
        if not self.tavily_api_key or self.tavily_api_key == "your_tavily_api_key_here":
            missing.append("TAVILY_API_KEY")
        return missing


def get_settings() -> Settings:
    """Load and return Settings from the current environment."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    outputs_env = os.getenv("OUTPUTS_DIR", "outputs")
    outputs_path = Path(outputs_env)
    if not outputs_path.is_absolute():
        outputs_path = BASE_DIR / outputs_path

    return Settings(
        groq_api_key=os.getenv("GROQ_API_KEY", "").strip(),
        tavily_api_key=os.getenv("TAVILY_API_KEY", "").strip(),
        groq_model=os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL,
        max_execution_steps=int(os.getenv("MAX_EXECUTION_STEPS", "12")),
        max_tool_retries=int(os.getenv("MAX_TOOL_RETRIES", "2")),
        request_timeout=int(os.getenv("REQUEST_TIMEOUT", "15")),
        outputs_dir=outputs_path,
    )
