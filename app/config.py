from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = ""
    gateway_provider_name: str = "groq"
    gateway_base_url: str = "https://api.groq.com/openai/v1"
    gateway_api_key: str = ""
    gateway_client_api_key: str = ""
    gateway_default_model: str = "openai/gpt-oss-120b"
    gateway_timeout_seconds: float = 60.0
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_api_key: str = ""
    gemini_default_model: str = "gemini-3.5-flash-lite"
    gateway_eval_enabled: bool = False
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
