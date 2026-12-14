from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR / ".env",
        extra="ignore"
    )

    database_url: str = f"sqlite:///{BACKEND_DIR / 'skinsense.db'}"
    secret_key: str = "change-me"
    access_token_expire_minutes: int = 60 * 24
    cors_origins: str = "http://localhost:5173"
    upload_dir: str = "uploads"
    max_images: int = 5
    max_image_bytes: int = 8 * 1024 * 1024

    model_path: str = "models/skin_type_model.pth"
    concerns_model_path: str = "models/skin_problem_classifier.pth"
    class_names: str = "dry,normal,oily"
    img_size: int = 224
    preprocess: str = "rescale"  # rescale | none

    # Optional: set GEMINI_API_KEY in backend/.env to enable LLM reranking.
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.5-flash"

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def classes(self) -> list[str]:
        return [c.strip() for c in self.class_names.split(",") if c.strip()]


settings = Settings()
