from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    data_dir: Path = Field(default=Path("data/raw"), alias="RSNA_DATA_DIR")
    model_path: Path = Field(default=Path("models/cnn_embedding_baseline.joblib"), alias="RSNA_MODEL_PATH")
    allowed_origins: str = Field(default="http://localhost:5173", alias="RSNA_ALLOWED_ORIGINS")
    elevenlabs_api_key: str = Field(default="", alias="ELEVENLABS_API_KEY")
    elevenlabs_voice_id: str = Field(default="JBFqnCBsd6RMkjVDRZzb", alias="ELEVENLABS_VOICE_ID")
    elevenlabs_model_id: str = Field(default="eleven_multilingual_v2", alias="ELEVENLABS_MODEL_ID")


@lru_cache
def get_settings() -> Settings:
    return Settings()
