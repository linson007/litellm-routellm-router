from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    default_model: str = "gpt-4o-mini"
    request_timeout_seconds: int = 60


def get_settings() -> Settings:
    return Settings()
