from decimal import Decimal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    database_url: str = ""
    gateway_provider_name: str = "groq"
    gateway_base_url: str = "https://api.groq.com/openai/v1"
    gateway_api_key: str = ""
    gateway_client_api_key: str = ""
    upstash_redis_rest_url: str = ""
    upstash_redis_rest_token: str = ""
    gateway_default_model: str = "openai/gpt-oss-120b"
    gateway_timeout_seconds: float = 60.0
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_api_key: str = ""
    gemini_default_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_base_url: str = "https://generativelanguage.googleapis.com/v1beta"
    gemini_embedding_model: str = "gemini-embedding-001"
    gemini_embedding_dimensions: int = Field(default=768, ge=1, le=3072)
    gateway_embedding_input_price_per_million_usd: Decimal = Field(
        default=Decimal("0.15"), ge=0
    )
    gateway_semantic_cache_enabled: bool = True
    gateway_semantic_cache_threshold: float = Field(default=0.95, ge=-1, le=1)
    gateway_semantic_cache_ttl_seconds: int = Field(default=3600, ge=1)
    gateway_eval_enabled: bool = False
    gateway_model_metadata_json: str = ""
    gateway_max_retries: int = Field(default=2, ge=0)
    gateway_retry_base_seconds: float = Field(default=0.2, ge=0)
    gateway_retry_max_seconds: float = Field(default=2.0, ge=0)
    gateway_request_deadline_seconds: float = Field(default=60.0, gt=0)
    gateway_eval_rate_limit_deadline_seconds: float = Field(
        default=300.0, gt=0, le=3600
    )
    gateway_trace_queue_name: str = "tomato:request-traces"
    gateway_trace_buffer_size: int = Field(default=1000, ge=1, le=100_000)
    gateway_trace_batch_size: int = Field(default=100, ge=1, le=1000)
    gateway_trace_publish_retries: int = Field(default=3, ge=0, le=10)
    gateway_trace_retry_base_seconds: float = Field(default=0.25, ge=0, le=30)
    gateway_trace_worker_poll_seconds: float = Field(default=1.0, gt=0, le=60)
    gateway_trace_worker_retry_max_seconds: float = Field(default=30.0, gt=0, le=300)
    gateway_circuit_failure_threshold: int = Field(default=3, ge=1)
    gateway_circuit_cooldown_seconds: float = Field(default=30.0, gt=0)
    gateway_circuit_half_open_probes: int = Field(default=1, ge=1)
    gateway_latency_ewma_alpha: float = Field(default=0.25, gt=0, le=1)
    gateway_usd_to_inr: Decimal = Field(default=Decimal("83.00"), gt=0)
    gateway_budget_max_output_tokens: int = Field(default=4096, ge=1)
    refund_agent_url: str = ""
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
