from __future__ import annotations

import asyncio

import pytest
from conftest import FakeBackend

from vaahan.manifest import ReleaseManifest
from vaahan.metrics import RuntimeMetrics
from vaahan.schema import AnalyzeRequest
from vaahan.service import AnalysisService, InvalidModelOutputError, QueueFullError


async def test_service_returns_release_metadata(
    manifest: ReleaseManifest, valid_output: str
) -> None:
    backend = FakeBackend(valid_output)
    service = AnalysisService(backend, manifest, RuntimeMetrics(), 0.05)
    response = await service.analyze(AnalyzeRequest(message="UPI se payment fail hai"))
    assert response.result.issue_type == "upi_failed"
    assert response.metadata.release == "setu-2b-v1.0.0"
    assert response.metadata.constrained_decoding is True
    assert len(backend.prompts) == 1


async def test_service_rejects_invalid_model_output(manifest: ReleaseManifest) -> None:
    service = AnalysisService(FakeBackend("not-json"), manifest, RuntimeMetrics(), 0.05)
    with pytest.raises(InvalidModelOutputError):
        await service.analyze(AnalyzeRequest(message="UPI se payment fail hai"))


async def test_service_executes_concurrent_requests_up_to_parallel_slots(
    manifest: ReleaseManifest,
    valid_output: str,
) -> None:
    active = 0
    peak = 0
    barrier = asyncio.Event()

    class ConcurrentBackend(FakeBackend):
        async def complete(self, prompt: str, max_tokens: int) -> str:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            if peak >= 4:
                barrier.set()
            await asyncio.wait_for(barrier.wait(), timeout=1.0)
            active -= 1
            return await super().complete(prompt, max_tokens)

    runtime = manifest.runtime.model_copy(update={"parallel": 4})
    service = AnalysisService(
        ConcurrentBackend(valid_output),
        manifest,
        RuntimeMetrics(),
        queue_timeout_seconds=1.0,
        runtime=runtime,
    )
    results = await asyncio.gather(
        *(service.analyze(AnalyzeRequest(message=f"UPI payment fail {i}")) for i in range(4))
    )
    assert len(results) == 4
    assert peak == 4


async def test_service_sheds_load_when_queue_times_out(
    manifest: ReleaseManifest,
    valid_output: str,
) -> None:
    gate = asyncio.Event()

    class BlockingBackend(FakeBackend):
        async def complete(self, prompt: str, max_tokens: int) -> str:
            await gate.wait()
            return await super().complete(prompt, max_tokens)

    runtime = manifest.runtime.model_copy(update={"parallel": 1})
    service = AnalysisService(
        BlockingBackend(valid_output),
        manifest,
        RuntimeMetrics(),
        queue_timeout_seconds=0.05,
        runtime=runtime,
    )
    first = asyncio.create_task(service.analyze(AnalyzeRequest(message="UPI payment fail 1")))
    await asyncio.sleep(0.01)
    with pytest.raises(QueueFullError):
        await service.analyze(AnalyzeRequest(message="UPI payment fail 2"))
    gate.set()
    await first
