"""Single-worker admission with native-process timeout and cancellation."""

import asyncio
import json
import os
import sys
import tempfile
from contextlib import suppress
from pathlib import Path

import psutil
from anyio import CancelScope

from .lease import RETRY_SECONDS, WORKER_READY, Lease
from .resources import effective_memory_headroom
from .worker import MAX_REQUEST, MAX_RESPONSE, canonical

SAFE_ENV = {
    "SYSTEMROOT",
    "WINDIR",
    "SYSTEMDRIVE",
    "COMSPEC",
    "PATH",
    "PATHEXT",
    "LD_LIBRARY_PATH",
    "CUDA_PATH",
    "CUDA_VISIBLE_DEVICES",
    "LANG",
    "LC_ALL",
}


class Scheduler:
    def __init__(self, settings):
        self.settings = settings
        self.lock = asyncio.Lock()
        self.pending = 0

    async def run(self, operation, *, model=None, args=None, fingerprint=None, admit=None):
        limits = self.settings.limits
        if self.pending >= limits.max_pending:
            raise ValueError("Worker queue is full")
        self.pending += 1
        try:
            async with asyncio.timeout(limits.timeout_seconds):
                async with self.lock:
                    with Lease(self.settings.state / "admission.lock") as lease:
                        while not lease.acquire():
                            await asyncio.sleep(RETRY_SECONDS)
                        payload = {
                            "operation": operation,
                            "limits": limits.model_dump(),
                            "root": str(self.settings.root),
                            "args": args or {},
                            "fingerprint": fingerprint,
                        }
                        if model is not None:
                            payload["spec"] = self.settings.models[model].model_dump()
                        return await self._process(canonical(payload), admit)
        except TimeoutError:
            raise ValueError("Worker deadline exceeded") from None
        finally:
            self.pending -= 1

    async def _process(self, payload, admit):
        if effective_memory_headroom(psutil.virtual_memory().available) < 128 * 2**20:
            raise ValueError("Insufficient available system memory")
        state = self.settings.state
        with tempfile.TemporaryDirectory(prefix="worker-", dir=state) as work:
            env = {key: value for key, value in os.environ.items() if key.upper() in SAFE_ENV}
            env.update(
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_TELEMETRY="1",
                HF_HOME=work,
                XDG_CACHE_HOME=work,
                TMP=work,
                TEMP=work,
                TMPDIR=work,
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                TOKENIZERS_PARALLELISM="false",
                CUBLAS_WORKSPACE_CONFIG=":4096:8",
            )
            executable = sys.executable
            if sys.platform == "win32" and sys._base_executable != executable:
                # The Windows venv launcher spawns a second process. Invoke CPython
                # directly with the same venv marker so the monitored PID owns the work.
                env["__PYVENV_LAUNCHER__"] = executable
                executable = sys._base_executable
            # No shell. The executable and fixed module name come from the server installation.
            spawning = asyncio.create_task(
                asyncio.create_subprocess_exec(
                    executable,
                    "-I",
                    "-B",
                    "-m",
                    "neuralatlas.worker",
                    str(state / "execution.lock"),
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.DEVNULL,
                    env=env,
                    cwd=Path(work),
                )
            )
            try:
                proc = await asyncio.shield(spawning)
            except asyncio.CancelledError:
                with CancelScope(shield=True):
                    proc = await spawning
                    with suppress(ProcessLookupError):
                        proc.kill()
                    await proc.communicate()
                raise
            task = asyncio.create_task(self._exchange(proc, payload, admit))
            peak = 0
            try:
                while not task.done():
                    with suppress(psutil.NoSuchProcess):
                        peak = max(peak, psutil.Process(proc.pid).memory_info().rss)
                        if peak > self.settings.limits.memory_mib * 2**20:
                            raise ValueError("Worker exceeded its resident memory budget")
                    await asyncio.wait({task}, timeout=0.05)
                stdout = await task
                if proc.returncode or not stdout or len(stdout) > MAX_RESPONSE:
                    raise ValueError("Worker terminated without a valid result")
                response = json.loads(stdout)
                if "error" in response:
                    raise ValueError(response["error"])
                response["result"]["worker_sampled_peak_rss_mib"] = round(peak / 2**20, 2)
                return response["result"]
            finally:
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        proc.kill()
                with CancelScope(shield=True):
                    await asyncio.gather(task, return_exceptions=True)
                    proc.stdin.close()
                    # A failed protocol can leave stdout paused at its buffer limit.
                    while await proc.stdout.read(64 * 1024):
                        pass
                    await proc.wait()

    @staticmethod
    async def _exchange(proc, payload, admit):
        if await proc.stdout.readline() != WORKER_READY:
            raise ValueError("Worker could not acquire its execution lease")
        if not 0 < len(payload) <= MAX_REQUEST:
            raise ValueError("Worker request exceeds the framing limit")
        if admit is not None:
            admit()
        try:
            proc.stdin.write(len(payload).to_bytes(4, "big") + payload)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            raise ValueError("Worker closed its request stream") from None
        # Keep stdin open until the worker exits. The worker watches for EOF to detect owner exit.
        try:
            return await proc.stdout.readexactly(MAX_RESPONSE + 1)
        except asyncio.IncompleteReadError as exc:
            proc.stdin.close()
            await proc.wait()
            return exc.partial
