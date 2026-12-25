from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    gateway_provider_name: str = "groq"
    gateway_base_url: str = "https://api.groq.com/openai/v1"
    gateway_api_key: str = ""
    gateway_client_api_key: str = ""
    gateway_default_model: str = "llama-3.3-70b-versatile"
    gateway_timeout_seconds: float = 60.0
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
