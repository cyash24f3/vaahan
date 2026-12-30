from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from vaahan.manifest import ReleaseManifest, RuntimeConfig


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _parse_optional_int(name: str) -> int | None:
    raw = os.getenv(name)
    return int(raw) if raw is not None and raw.strip() != "" else None


def _parse_optional_bool(name: str) -> bool | None:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean value, got {raw!r}")


@dataclass(frozen=True)
class Settings:
    manifest_path: Path
    llama_binary: str
    backend_host: str
    backend_port: int
    model_cache: Path
    api_key: str | None
    rate_limit_per_minute: int
    queue_timeout_seconds: float
    startup_timeout_seconds: float
    parallel: int | None = None
    threads: int | None = None
    context_size: int | None = None
    constrained_decoding: bool | None = None

    def resolve_runtime(self, manifest: ReleaseManifest) -> RuntimeConfig:
        overrides: dict[str, object] = {}
        if self.parallel is not None:
            overrides["parallel"] = self.parallel
        if self.threads is not None:
            overrides["threads"] = self.threads
        if self.context_size is not None:
            overrides["context_size"] = self.context_size
        if self.constrained_decoding is not None:
            overrides["constrained_decoding"] = self.constrained_decoding
        if not overrides:
            return manifest.runtime
        return RuntimeConfig.model_validate({**manifest.runtime.model_dump(), **overrides})

    @classmethod
    def from_env(cls) -> Settings:
        root = _repository_root()
        return cls(
            manifest_path=Path(
                os.getenv("VAHAAN_MANIFEST", str(root / "release" / "manifest.yaml"))
            ),
            llama_binary=os.getenv("VAHAAN_LLAMA_BINARY", "llama-server"),
            backend_host="127.0.0.1",
            backend_port=int(os.getenv("VAHAAN_BACKEND_PORT", "8082")),
            model_cache=Path(os.getenv("VAHAAN_MODEL_CACHE", str(root / "artifacts" / "models"))),
            api_key=os.getenv("VAHAAN_API_KEY") or None,
            rate_limit_per_minute=int(os.getenv("VAHAAN_RATE_LIMIT", "120")),
            queue_timeout_seconds=float(os.getenv("VAHAAN_QUEUE_TIMEOUT", "15.0")),
            startup_timeout_seconds=float(os.getenv("VAHAAN_STARTUP_TIMEOUT", "180")),
            parallel=_parse_optional_int("VAHAAN_PARALLEL"),
            threads=_parse_optional_int("VAHAAN_THREADS"),
            context_size=_parse_optional_int("VAHAAN_CONTEXT_SIZE"),
            constrained_decoding=_parse_optional_bool("VAHAAN_CONSTRAINED_DECODING"),
        )
