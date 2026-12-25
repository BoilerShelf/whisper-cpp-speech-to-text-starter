from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .errors import ConfigError

_BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(_BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    STT_ENGINE: Literal["whisper", "mock"] = Field(default="whisper")
    WHISPER_MODEL: str = Field(default="base.en")
    MODELS_DIR: str = Field(default=str(_BACKEND_DIR / "models"))
    WHISPER_THREADS: int = Field(default=4)
    MAX_AUDIO_SECONDS: int = Field(default=30)
    MAX_AUDIO_SIZE_MB: int = Field(default=10)
    LLM_PROVIDER: Literal["auto", "mock", "groq"] = Field(default="auto")
    GROQ_API_KEY: str = Field(default="")
    # Groq model options (set GROQ_MODEL in .env):
    # - openai/gpt-oss-120b (default): larger model
    # - openai/gpt-oss-20b: faster and cheaper
    # - qwen/qwen3.8-27b: preview model, may be changed or removed by Groq
    GROQ_MODEL: str = Field(default="openai/gpt-oss-120b")
    LLM_TIMEOUT_SECONDS: int = Field(default=30)

    @field_validator(
        "WHISPER_THREADS",
        "MAX_AUDIO_SECONDS",
        "MAX_AUDIO_SIZE_MB",
        "LLM_TIMEOUT_SECONDS",
    )
    @classmethod
    def validate_positive(cls, v: int) -> int:
        if v <= 0:
            raise ValueError("Value must be greater than 0")
        return v

    @property
    def models_path(self) -> Path:
        p = Path(self.MODELS_DIR)
        if not p.is_absolute():
            return (_BACKEND_DIR / p).resolve()
        return p.resolve()


def load_settings() -> Settings:
    """Load settings from the environment and .env, with a readable error when one is wrong."""
    try:
        return Settings()
    except ValidationError as e:
        # Name the setting and the problem, but never print its value (it could be a key)
        problems = [
            f"{'.'.join(str(part) for part in error['loc'])}: "
            f"{error['msg'].removeprefix('Value error, ')}"
            for error in e.errors()
        ]
        raise ConfigError(
            f"{'; '.join(problems)}. Check backend/.env and your environment variables."
        ) from e
