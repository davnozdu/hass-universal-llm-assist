"""Speech engines: the bundled lvasr (recognition) and xrealtts (synthesis) executables.

This module does not import Home Assistant so it can be tested on its own.
"""

from __future__ import annotations

import asyncio
import logging
import os
import platform
import tempfile
from pathlib import Path

LOGGER = logging.getLogger(__name__)

BIN_DIR = Path(__file__).parent / "bin"
# Второй движок и драйвер живут вне каталога плагина: обновление плагина
# распаковывает его целиком и стёрло бы их.
EXTRA_DIRS = (Path("/config/local_voice"),)
ARCHES = {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}
ASR_START_TIMEOUT = 60
ASR_TIMEOUT = 120
TTS_TIMEOUT = 120


class EngineError(Exception):
    """A speech engine failed."""


def optional_binary(name: str, machine: str | None = None) -> Path | None:
    """Bundled executable if it exists — for engines shipped outside the release."""
    arch = ARCHES.get((machine or platform.machine()).lower())
    if arch is None:
        return None
    candidates = [BIN_DIR / arch / name, *(directory / name for directory in EXTRA_DIRS)]
    path = next((item for item in candidates if item.is_file()), None)
    if path is None:
        return None
    if not os.access(path, os.X_OK):
        path.chmod(0o755)
    return path


def vulkan_env(machine: str | None = None) -> dict[str, str]:
    """Environment for the Vulkan build: Mesa's Intel driver, if we shipped it.

    Home Assistant's image has the Vulkan loader but no ICD for the host GPU, so the
    driver travels with the integration. Without it the binary silently stays on CPU.
    """
    arch = ARCHES.get((machine or platform.machine()).lower()) or "x86_64"
    for base in (BIN_DIR / arch / "vulkan", *(directory / "vulkan" for directory in EXTRA_DIRS)):
        icd = base / "intel_icd.x86_64.json"
        if icd.is_file():
            return {
                "VK_ICD_FILENAMES": str(icd),
                "VK_DRIVER_FILES": str(icd),
                "LD_LIBRARY_PATH": str(base),
            }
    return {}


def binary_path(name: str, machine: str | None = None) -> Path:
    """Return the bundled executable for this CPU and make sure it can run."""
    arch = ARCHES.get((machine or platform.machine()).lower())
    if arch is None:
        raise EngineError(f"Unsupported CPU architecture: {machine or platform.machine()}")
    path = BIN_DIR / arch / name
    if not path.is_file():
        raise EngineError(f"Missing engine executable: {path}")
    if not os.access(path, os.X_OK):
        # HACS and zip extraction can drop the executable bit.
        path.chmod(0o755)
    return path


class AsrServer:
    """A long-running lvasr process holding the recognition model in memory."""

    def __init__(
        self, binary: Path, model: Path, vad: Path, threads: int,
        *, clean: str | None = None,
    ) -> None:
        self._args = [str(binary), f"--model={model}", f"--vad={vad}", f"--threads={threads}"]
        if clean is not None:
            if clean not in ("dpdfnet", "gain"):
                raise ValueError(f"Unknown native cleaning mode: {clean}")
            self._args.append(f"--clean={clean}")
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()
        self._stderr_task: asyncio.Task | None = None
        self.languages: list[str] = []

    async def start(self) -> None:
        """Start the process and wait until the model is loaded."""
        async with self._lock:
            await self._start()

    async def _start(self) -> None:
        self._proc = await asyncio.create_subprocess_exec(
            *self._args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._stderr_task = asyncio.create_task(self._log_stderr(self._proc))
        try:
            async with asyncio.timeout(ASR_START_TIMEOUT):
                line = (await self._proc.stdout.readline()).decode("utf-8", "replace").strip()
        except TimeoutError as err:
            await self._kill()
            raise EngineError("Speech recognition model did not load in time") from err
        if not line.startswith("READY"):
            await self._kill()
            raise EngineError(f"Speech recognition did not start: {line or 'no output'}")
        self.languages = [lang for lang in line[5:].strip().split(",") if lang]

    @staticmethod
    async def _log_stderr(proc: asyncio.subprocess.Process) -> None:
        while line := await proc.stderr.readline():
            message = line.decode("utf-8", "replace").rstrip()
            if message.startswith("[lvasr] warning:"):
                LOGGER.warning("%s", message)
            else:
                LOGGER.debug("%s", message)

    async def _kill(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if proc.returncode is None:
            proc.kill()
        try:
            await proc.wait()
        except ProcessLookupError:
            pass
        if self._stderr_task:
            self._stderr_task.cancel()
            self._stderr_task = None

    async def stop(self) -> None:
        """Stop the process."""
        async with self._lock:
            proc = self._proc
            if proc is not None and proc.returncode is None and proc.stdin:
                proc.stdin.close()
                try:
                    async with asyncio.timeout(5):
                        await proc.wait()
                except TimeoutError:
                    pass
            await self._kill()

    async def recognize(self, pcm: bytes, languages: str, beam: int) -> str:
        """Recognize s16le mono 16 kHz audio. languages: "ru" or "ru,en,uk"."""
        if len(pcm) % 2:
            pcm = pcm[:-1]
        async with self._lock:
            # One restart if the process died (for example after running out of memory).
            for attempt in (1, 2):
                try:
                    if self._proc is None or self._proc.returncode is not None:
                        await self._kill()
                        await self._start()
                    return await self._request(pcm, languages, beam)
                except asyncio.CancelledError:
                    # Discard the pending reply before another request reuses stdin/stdout.
                    await self._kill()
                    raise
                except (BrokenPipeError, ConnectionResetError, EngineError) as err:
                    await self._kill()
                    if attempt == 2:
                        raise EngineError(f"Speech recognition failed: {err}") from err
                    LOGGER.warning("Restarting speech recognition after error: %s", err)
        raise EngineError("Speech recognition failed")

    async def _request(self, pcm: bytes, languages: str, beam: int) -> str:
        proc = self._proc
        assert proc is not None and proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(f"ASR {languages} {beam} {len(pcm)}\n".encode() + pcm)
        try:
            async with asyncio.timeout(ASR_TIMEOUT):
                await proc.stdin.drain()
                raw = await proc.stdout.readline()
        except TimeoutError as err:
            raise EngineError("timed out") from err
        if not raw:
            raise EngineError("process exited")
        line = raw.decode("utf-8", "replace").rstrip("\n")
        if line.startswith("OK"):
            return line[3:].strip()
        raise EngineError(line[4:] if line.startswith("ERR ") else line)


async def synthesize(
    binary: Path, model: Path, text: str, voice: str, speed: float, threads: int
) -> bytes:
    """Return a 48 kHz mono 16-bit WAV for the text."""
    text = " ".join(text.split())
    if not text:
        raise EngineError("Nothing to say")
    fd, out = tempfile.mkstemp(prefix="local_voice_", suffix=".wav")
    os.close(fd)
    try:
        proc = await asyncio.create_subprocess_exec(
            str(binary),
            f"--model={model}",
            f"--voice={voice}",
            f"--speed={speed:g}",
            f"--threads={threads}",
            "--freq=0",
            f"--out={out}",
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            async with asyncio.timeout(TTS_TIMEOUT):
                _, err = await proc.communicate(text.encode("utf-8"))
        except (TimeoutError, asyncio.CancelledError) as exc:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            await proc.wait()
            if isinstance(exc, asyncio.CancelledError):
                raise
            raise EngineError("Speech synthesis timed out") from exc
        if proc.returncode != 0:
            tail = err.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no output"]
            raise EngineError(f"Speech synthesis failed: {tail[0]}")
        data = await asyncio.get_running_loop().run_in_executor(None, Path(out).read_bytes)
        if len(data) <= 44:
            raise EngineError("Speech synthesis returned no audio")
        return data
    finally:
        try:
            os.unlink(out)
        except OSError:
            pass
