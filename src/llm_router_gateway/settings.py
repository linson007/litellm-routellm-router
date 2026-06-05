from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from .types import RoutingMode


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    default_model: str = "gpt-4o-mini"
    request_timeout_seconds: int = 60
    routing_mode: RoutingMode = RoutingMode.BALANCED
    model_subset: list[str] = []

    @field_validator("model_subset", mode="before")
    @classmethod
    def parse_model_subset(cls, value):
        if value in (None, ""):
            return []
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        return value


def get_settings() -> Settings:
    return Settings()
