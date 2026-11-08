from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = "sqlite:///./skinsense.db"
    secret_key: str = "change-me"
    access_token_expire_minutes: int = 60 * 24
    cors_origins: str = "http://localhost:5173"
    upload_dir: str = "uploads"
    max_images: int = 5
    max_image_bytes: int = 8 * 1024 * 1024

    model_path: str = "models/skin_type.keras"
    concerns_model_path: str = "models/concerns.keras"
    class_names: str = "dry,normal,oily"
    img_size: int = 224
    preprocess: str = "rescale"  # rescale | none

    @property
    def origins(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def classes(self) -> list[str]:
        return [c.strip() for c in self.class_names.split(",") if c.strip()]


settings = Settings()
