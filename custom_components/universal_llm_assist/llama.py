"""The intent model runs as a bundled llama-server child process.

Same pattern as the bundled speech engines: no add-on, no published port, no cloud.
The binary sits in `bin/<arch>/llama-server`, the GGUF is downloaded into
`config/local_voice/` on first start, the server listens on 127.0.0.1 inside the
Home Assistant container only.
"""

from __future__ import annotations

import asyncio
import os
import logging
import socket
from pathlib import Path

import aiohttp

LOGGER = logging.getLogger(__name__)

START_TIMEOUT = 90
HEALTH_POLL = 0.5


class LlamaError(Exception):
    """The local model server failed."""


def free_port() -> int:
    """A free loopback port, so several restarts never collide."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class LlamaServer:
    """Long-running llama-server holding the intent model in memory."""

    def __init__(
        self,
        binary: Path,
        model: Path,
        threads: int = 4,
        context: int = 16384,
        parallel: int = 1,
        pin_memory: bool = True,
        ubatch: int = 1024,
        gpu_layers: int = 0,
        extra_env: dict[str, str] | None = None,
    ) -> None:
        self._binary = binary
        self._model = model
        self._threads = threads
        self._context = context
        self._parallel = parallel
        self._pin_memory = pin_memory
        self._ubatch = ubatch
        self._gpu_layers = gpu_layers
        self._extra_env = extra_env or {}
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._stderr_task: asyncio.Task | None = None
        self.port: int | None = None

    @property
    def url(self) -> str:
        if self.port is None:
            raise LlamaError("model server is not running")
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> str:
        """Start the process and wait until it answers /health."""
        async with self._lock:
            await self._start()
            return self.url

    async def ensure(self) -> str:
        """Start the server if it died, return its address."""
        async with self._lock:
            if self._proc is None or self._proc.returncode is not None:
                await self._kill()
                await self._start()
            return self.url

    async def _start(self) -> None:
        self.port = free_port()
        args = [
            str(self._binary),
            "--model", str(self._model),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--ctx-size", str(self._context),
            "--threads", str(self._threads),
            # Разбор промпта идёт батчами: на слабом CPU крупный батч заметно быстрее.
            "--threads-batch", str(self._threads),
            "--ubatch-size", str(self._ubatch),
            # Держим веса в оперативной памяти: модель не выгружается и не уходит в своп.
            *(["--load-mode", "mlock"] if self._pin_memory else []),
            "--parallel", str(self._parallel),
            # -ngl 0 — чисто процессорный режим того же бинаря с Vulkan.
            "--n-gpu-layers", str(self._gpu_layers),
            "--jinja",
            # У Gemma 3 скользящее окно внимания: без полного кэша llama-server не может
            # взять из кэша общее начало промпта и каждый раз разбирает его заново
            # (на N5095 это 8-9 с на фразу вместо 2-3).
            "--swa-full",
            "--no-webui",
            "--log-colors", "off",
        ]
        LOGGER.info("Starting intent model on %s", self.port)
        env = {**os.environ, **self._extra_env} if self._extra_env else None
        self._proc = await asyncio.create_subprocess_exec(
            *args,
            env=env,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.DEVNULL,
        )
        self._stderr_task = asyncio.create_task(self._log_stderr(self._proc))
        try:
            await self._wait_healthy()
        except asyncio.CancelledError:
            await self._kill()
            raise
        except (TimeoutError, LlamaError) as err:
            await self._kill()
            raise LlamaError(str(err)) from err

    async def _wait_healthy(self) -> None:
        deadline = asyncio.get_running_loop().time() + START_TIMEOUT
        url = f"{self.url}/health"
        async with aiohttp.ClientSession() as session:
            while asyncio.get_running_loop().time() < deadline:
                if self._proc is not None and self._proc.returncode is not None:
                    raise LlamaError("model process exited during start")
                try:
                    async with session.get(url, timeout=aiohttp.ClientTimeout(total=2)) as resp:
                        if resp.status == 200:
                            return
                except (aiohttp.ClientError, TimeoutError):
                    pass
                await asyncio.sleep(HEALTH_POLL)
        raise TimeoutError("model did not become ready in time")

    @staticmethod
    async def _log_stderr(proc: asyncio.subprocess.Process) -> None:
        if proc.stderr is None:
            return
        while line := await proc.stderr.readline():
            LOGGER.debug("%s", line.decode("utf-8", "replace").rstrip())

    async def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is not None and proc.returncode is None:
            proc.kill()
            try:
                await proc.wait()
            except ProcessLookupError:
                pass
        if self._stderr_task:
            self._stderr_task.cancel()
            self._stderr_task = None

    async def stop(self) -> None:
        """Stop the model server."""
        async with self._lock:
            await self._kill()
