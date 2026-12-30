from __future__ import annotations

import asyncio
import json
import time
import uuid

from pydantic import ValidationError

from vaahan.backends.base import InferenceBackend
from vaahan.manifest import ReleaseManifest, RuntimeConfig
from vaahan.metrics import RuntimeMetrics
from vaahan.prompting import build_prompt
from vaahan.schema import AnalyzeRequest, AnalyzeResponse, ResponseMetadata, SetuOutput


class QueueFullError(RuntimeError):
    pass


class InvalidModelOutputError(RuntimeError):
    pass


class AnalysisService:
    def __init__(
        self,
        backend: InferenceBackend,
        manifest: ReleaseManifest,
        metrics: RuntimeMetrics,
        queue_timeout_seconds: float,
        runtime: RuntimeConfig | None = None,
    ) -> None:
        self.backend = backend
        self.manifest = manifest
        self.runtime = runtime or manifest.runtime
        self.metrics = metrics
        self.queue_timeout_seconds = queue_timeout_seconds
        self._semaphore = asyncio.Semaphore(self.runtime.parallel)
        self.metrics.parallel_slots.set(self.runtime.parallel)
        self.metrics.constrained_decoding.set(1 if self.runtime.constrained_decoding else 0)

    async def analyze(self, request: AnalyzeRequest) -> AnalyzeResponse:
        request_id = request.request_id or str(uuid.uuid4())
        queued_at = time.perf_counter()
        try:
            await asyncio.wait_for(
                self._semaphore.acquire(),
                timeout=self.queue_timeout_seconds,
            )
        except TimeoutError as exc:
            self.metrics.requests.labels(outcome="queue_full").inc()
            raise QueueFullError("model queue is full") from exc

        started = time.perf_counter()
        self.metrics.queue_wait.observe(started - queued_at)
        self.metrics.inflight.inc()
        try:
            raw = await self.backend.complete(
                build_prompt(request.message),
                self.runtime.max_output_tokens,
            )
            try:
                payload = json.loads(raw)
                result = SetuOutput.model_validate(payload)
            except (json.JSONDecodeError, ValidationError) as exc:
                self.metrics.requests.labels(outcome="invalid_model_output").inc()
                raise InvalidModelOutputError("model output failed strict validation") from exc
            latency_ms = (time.perf_counter() - queued_at) * 1000
            self.metrics.requests.labels(outcome="ok").inc()
            self.metrics.latency.observe(latency_ms / 1000)
            return AnalyzeResponse(
                result=result,
                metadata=ResponseMetadata(
                    request_id=request_id,
                    release=self.manifest.release,
                    model=self.manifest.model_id,
                    quantization=self.manifest.quantization,
                    schema_version=self.manifest.schema_version,
                    prompt_version=self.manifest.prompt_version,
                    latency_ms=round(latency_ms, 1),
                    constrained_decoding=self.runtime.constrained_decoding,
                ),
            )
        finally:
            self.metrics.inflight.dec()
            self._semaphore.release()
