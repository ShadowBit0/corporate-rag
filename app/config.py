from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    data_dir: Path = Path("data")
    model_dir: Path = Path("models")
    llm_url: str = "http://127.0.0.1:8081"
    llm_provider: Literal["local", "api", "disabled"] = "local"
    llm_api_format: Literal["json_schema", "json_object"] = "json_schema"
    llm_api_token_field: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    llm_api_send_temperature: bool = True
    llm_allow_insecure_http: bool = False
    llm_model: str = "qwen3.5-4b"
    llm_api_key: SecretStr = SecretStr("")
    llm_context: int = Field(8192, ge=2048)
    llm_threads: int = Field(4, ge=1)
    llm_mtp: bool = True
    llm_max_output: int = Field(512, ge=128)
    llm_timeout: float = Field(180, gt=0)
    embedding_threads: int = Field(2, ge=1)
    embedding_batch: int = Field(16, ge=1, le=64)
    ocr_enabled: bool = False
    ocr_threads: int = Field(2, ge=1, le=8)
    ocr_confidence: float = Field(0.90, ge=0, le=1)
    parse_timeout: int = Field(240, ge=10, le=900)
    max_pages: int = Field(300, ge=1, le=1000)
    upload_limit: int = Field(25 * 1024 * 1024, ge=1024, le=100 * 1024 * 1024)
    batch_upload_limit: int = Field(100 * 1024 * 1024, ge=1024, le=500 * 1024 * 1024)
    archive_limit: int = Field(256 * 1024 * 1024, ge=1024 * 1024, le=1024 * 1024 * 1024)
    widget_origins: list[str] = Field(default_factory=list, max_length=20)
    port: int = Field(8000, ge=1024, le=65535)
    bind_host: str = "127.0.0.1"
    lan_employee_email: str = ""
    child_tokens: int = Field(300, ge=80, le=400)
    parent_tokens: int = Field(800, ge=200, le=1500)
    overlap_tokens: int = Field(40, ge=0, le=79)
    dense_top: int = Field(20, ge=1, le=100)
    sparse_top: int = Field(20, ge=1, le=100)
    final_top: int = Field(6, ge=1, le=12)
    rrf_k: int = Field(60, ge=1)
    worker_interval: float = Field(2, gt=0)
    mail_interval: float = Field(20, ge=1)
    quality_email: str = ""
    smtp_host: str = ""
    smtp_port: int = 465
    smtp_starttls: bool = False
    smtp_user: str = ""
    smtp_password: SecretStr = SecretStr("")
    smtp_from: str = ""
    imap_host: str = ""
    imap_port: int = 993
    imap_user: str = ""
    imap_password: SecretStr = SecretStr("")
    imap_folder: str = "INBOX"
    mail_authserv_id: str = ""
    expert_addresses: set[str] = set()
    final_marker: str = "Финальный ответ:"
    mail_max_bytes: int = Field(256 * 1024, ge=4096)

    @model_validator(mode="after")
    def check_limits(self) -> "Settings":
        if self.parent_tokens < self.child_tokens or self.llm_max_output >= self.llm_context:
            raise ValueError("Invalid token budgets")
        if not self.final_marker.strip() or "\n" in self.final_marker:
            raise ValueError("Invalid final marker")
        endpoint = urlsplit(self.llm_url)
        if self.llm_provider != "disabled":
            if (
                endpoint.scheme not in {"http", "https"}
                or not endpoint.hostname
                or endpoint.username is not None
                or endpoint.query
                or endpoint.fragment
            ):
                raise ValueError("Invalid LLM endpoint")
            local_hosts = {"127.0.0.1", "localhost", "::1", "llm"}
            if self.llm_provider == "local" and (
                endpoint.hostname not in local_hosts or endpoint.path not in {"", "/"}
            ):
                raise ValueError("The local LLM endpoint must be local")
            if self.llm_provider == "api" and (
                not self.llm_api_key.get_secret_value()
                or (
                    endpoint.scheme == "http"
                    and endpoint.hostname not in local_hosts
                    and not self.llm_allow_insecure_http
                )
            ):
                raise ValueError("API mode requires a key and HTTPS for remote providers")
        for origin in self.widget_origins:
            host = urlsplit(origin)
            if (
                any(character.isspace() or character in "';\\,*" for character in origin)
                or host.scheme not in {"http", "https"}
                or not host.hostname
                or host.username is not None
                or origin != f"{host.scheme}://{host.netloc}"
                or not 0 < (host.port or 443) <= 65535
            ):
                raise ValueError("Widget origins must be explicit HTTP or HTTPS origins")
        return self

    @property
    def database(self) -> Path:
        return self.data_dir / "rag.sqlite3"

    @property
    def smtp_ready(self) -> bool:
        return bool(
            self.smtp_host and self.smtp_from and self.quality_email and self.lan_employee_email
        )

    @property
    def imap_ready(self) -> bool:
        return bool(
            self.imap_host and self.imap_user and self.mail_authserv_id and self.expert_addresses
        )


@lru_cache
def get_settings() -> Settings:
    return Settings()
