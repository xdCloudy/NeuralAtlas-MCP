import asyncio
import sys
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from neuralatlas.schema import Limits
from neuralatlas.service import Service


@asynccontextmanager
async def held_by_process(path):
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys; from pathlib import Path; from neuralatlas.lease import Lease\n"
        "with Lease(Path(sys.argv[1])) as lease:\n"
        "    if not lease.acquire(): raise RuntimeError('lease unavailable')\n"
        "    print('locked', flush=True)\n"
        "    sys.stdin.buffer.read()\n",
        str(path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )
    try:
        assert (await asyncio.wait_for(child.stdout.readline(), 15)).strip() == b"locked"
        yield
    finally:
        await child.communicate()
        assert child.returncode == 0


@pytest.mark.parametrize("filename", ["admission.lock", "execution.lock"])
async def test_shared_lease_waits_without_consuming_approval(settings, filename):
    short = Service(replace(settings, limits=Limits(timeout_seconds=2)))
    admitted = []
    async with held_by_process(settings.state / filename):
        with pytest.raises(ValueError, match="deadline"):
            await short.scheduler.run("inspect", model="fixture", admit=lambda: admitted.append(1))
    assert admitted == []
    assert short.scheduler.pending == 0
    assert not list(settings.state.glob("worker-*"))
    recovered = Service(settings)
    result = await recovered.scheduler.run(
        "inspect", model="fixture", admit=lambda: admitted.append(1)
    )
    assert result["fingerprint"] and admitted == [1]


async def test_timeout_and_worker_recovery(settings):
    app = Service(replace(settings, limits=Limits(timeout_seconds=1)))
    # Force queue expiry without relying on process startup timings.
    async with app.scheduler.lock:
        with pytest.raises(ValueError, match="deadline"):
            await app.inspect("inspect", "fixture")
    assert app.scheduler.pending == 0
    recovered = Service(settings)
    assert (await recovered.inspect("inspect", "fixture")).fingerprint


async def test_running_worker_cancellation_reaps_process(settings, monkeypatch):
    app = Service(settings)
    spawned = asyncio.Event()
    real = asyncio.create_subprocess_exec
    children = []

    async def observe(*args, **kwargs):
        process = await real(*args, **kwargs)
        children.append(process)
        spawned.set()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", observe)
    job = asyncio.create_task(app.hardware())
    await asyncio.wait_for(spawned.wait(), 10)
    job.cancel()
    with pytest.raises(asyncio.CancelledError):
        await job
    assert children[0].returncode is not None
    assert app.scheduler.pending == 0
    assert not list(settings.state.glob("worker-*"))


async def test_capture_limit_oom_and_recovery(settings):
    app = Service(replace(settings, limits=Limits(capture_elements=64, tokens=32)))
    trace = {"tokens": [1] * 20, "layer": 0}
    with pytest.raises(ValueError, match="element budget"):
        await app.inspect("capture", "fixture", trace=trace)
    with pytest.raises(ValueError, match="element budget"):
        await app.inspect("attention", "fixture", trace=trace, head=0)
    result = await app.inspect("capture", "fixture", trace={**trace, "coordinates": [0]})
    assert result.summary["statistics"]["elements"] == 20


async def test_resident_memory_budget_terminates_and_recovers(settings, monkeypatch):
    from types import SimpleNamespace

    import psutil

    from neuralatlas import scheduler

    limited = Service(replace(settings, limits=Limits(memory_mib=128)))
    process = SimpleNamespace(memory_info=lambda: SimpleNamespace(rss=129 * 2**20))
    with monkeypatch.context() as patch:
        patch.setattr(
            scheduler,
            "psutil",
            SimpleNamespace(
                Process=lambda _: process,
                NoSuchProcess=psutil.NoSuchProcess,
                virtual_memory=psutil.virtual_memory,
            ),
        )
        with pytest.raises(ValueError, match="memory budget"):
            await limited.inspect("capture", "fixture", trace={"tokens": [1], "layer": 0})
    assert not list(settings.state.glob("worker-*"))
    assert (await limited.inspect("inspect", "fixture")).fingerprint
