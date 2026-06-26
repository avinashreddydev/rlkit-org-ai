"""Application settings, loaded from environment / .env."""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PLAYGROUND_", env_file=".env", extra="ignore")

    # CORS: comma-separated list of allowed frontend origins. "*" allows all.
    cors_origins: str = "*"

    # SQLite file where *user* data (saved playgrounds) is persisted. This is the
    # "other instance" — separate from the in-memory live training state.
    database_url: str = "sqlite:///./playground.db"

    # Safety limits for in-memory training so a single request can't hog the box.
    max_samples: int = 10_000
    max_features: int = 64
    max_epochs_per_call: int = 10_000

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()
