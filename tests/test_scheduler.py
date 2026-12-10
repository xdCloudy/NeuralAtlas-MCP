import asyncio
import sys
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest

from neuralatlas.lease import WORKER_READY, Lease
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
        child.stdin.close()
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


async def test_worker_stops_when_its_supervisor_pipe_closes(tmp_path):
    lease_path = tmp_path / "execution.lock"
    worker = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        "import sys, time; from neuralatlas import worker\n"
        "def long_operation(_request):\n"
        "    print('running', file=sys.stderr, flush=True)\n"
        "    time.sleep(120)\n"
        "worker.execute = long_operation\n"
        "worker.main()\n",
        str(lease_path),
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        assert await asyncio.wait_for(worker.stdout.readline(), 15) == WORKER_READY
        # 26 is the DOS text-mode EOF byte. The frame length must be read as binary.
        payload = b"{}" + b" " * 24
        worker.stdin.write(len(payload).to_bytes(4, "big") + payload)
        await worker.stdin.drain()
        assert (await asyncio.wait_for(worker.stderr.readline(), 15)).strip() == b"running"
        with Lease(lease_path) as probe:
            assert not probe.acquire()
        worker.stdin.close()
        assert await asyncio.wait_for(worker.wait(), 10) != 0
        with Lease(lease_path) as probe:
            assert probe.acquire()
    finally:
        worker.stdin.close()
        if worker.returncode is None:
            worker.kill()
            await worker.wait()


async def test_worker_response_is_bounded_even_when_its_pipe_is_full(settings, monkeypatch):
    real_spawn = asyncio.create_subprocess_exec
    app = Service(settings)
    children = []

    async def noisy_worker(executable, *_args, **kwargs):
        child = await real_spawn(
            executable,
            "-c",
            "import sys, time\n"
            "sys.stdout.buffer.write(b'ready\\n'); sys.stdout.buffer.flush()\n"
            "sys.stdin.buffer.read(4)\n"
            "sys.stdout.buffer.write(b'x' * (2 * 1024 * 1024)); sys.stdout.buffer.flush()\n"
            "time.sleep(120)\n",
            **kwargs,
        )
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", noisy_worker)
    with pytest.raises(ValueError, match="valid result"):
        await asyncio.wait_for(app.inspect("inspect", "fixture"), 10)
    assert children[0].returncode is not None
    assert app.scheduler.pending == 0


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
