"""Download and verify the speech models on first setup."""

from __future__ import annotations

import gzip
import hashlib
import logging
import os
import shutil
from pathlib import Path

import aiohttp

from .local_voice_const import RELEASE_URL, ModelFile

LOGGER = logging.getLogger(__name__)
CHUNK = 1 << 20


class ModelError(Exception):
    """A model could not be downloaded or verified."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(CHUNK):
            digest.update(block)
    return digest.hexdigest()


def model_ready(directory: Path, model: ModelFile) -> bool:
    """True if the unpacked model is present and intact (blocking)."""
    path = directory / model.name
    return path.is_file() and _sha256(path) == model.sha256


def _unpack(gz_path: Path, model: ModelFile, target: Path) -> None:
    """Verify the download, unpack it next to the target, verify, then move into place."""
    if _sha256(gz_path) != model.gz_sha256:
        raise ModelError(f"{model.name}: checksum of the download does not match")
    tmp = target.with_name(target.name + ".part")
    with gzip.open(gz_path, "rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst, CHUNK)
    if _sha256(tmp) != model.sha256:
        tmp.unlink(missing_ok=True)
        raise ModelError(f"{model.name}: checksum of the unpacked model does not match")
    os.replace(tmp, target)


async def _download(session, hass, url: str, path: Path) -> None:
    """Скачать файл потоком на диск."""
    async with session.get(url, timeout=aiohttp.ClientTimeout(total=900)) as resp:
        if resp.status != 200:
            raise ModelError(f"download failed (HTTP {resp.status})")
        fh = await hass.async_add_executor_job(path.open, "wb")
        try:
            async for block in resp.content.iter_chunked(CHUNK):
                await hass.async_add_executor_job(fh.write, block)
        finally:
            await hass.async_add_executor_job(fh.close)


def _direct(url_part: Path, model: ModelFile, target: Path) -> None:
    """Готовый файл без архива: сверяем хэш и ставим на место."""
    if _sha256(url_part) != model.sha256:
        url_part.unlink(missing_ok=True)
        raise ModelError(f"{model.name}: checksum of the download does not match")
    os.replace(url_part, target)


def direct_urls(model: ModelFile) -> list[str]:
    """Прямые адреса файла по порядку: сначала основной, потом зеркало на GitHub."""
    return [url for url in (model.url, model.mirror) if url]


async def _try_direct(session, hass, model: ModelFile, part: Path, target: Path) -> bool:
    """Скачать готовый файл по прямым адресам; True, если он встал на место."""
    for url in direct_urls(model):
        LOGGER.info("Downloading %s", url)
        try:
            await _download(session, hass, url, part)
            await hass.async_add_executor_job(_direct, part, model, target)
            return True
        except (aiohttp.ClientError, TimeoutError, ModelError) as err:
            LOGGER.warning("Ссылка %s не сработала (%s), пробую следующий источник", url, err)
            await hass.async_add_executor_job(lambda: part.unlink(missing_ok=True))
    return False


async def ensure_models(
    hass, session: aiohttp.ClientSession, directory: Path, models: tuple[ModelFile, ...]
) -> None:
    """Download any missing or damaged model into directory."""
    await hass.async_add_executor_job(lambda: directory.mkdir(parents=True, exist_ok=True))
    for model in models:
        if await hass.async_add_executor_job(model_ready, directory, model):
            continue
        target = directory / model.name
        part = target.with_name(target.name + ".part")
        if await _try_direct(session, hass, model, part, target):
            continue
        if not model.gz_sha256:
            raise ModelError(
                f"{model.name}: no published archive yet, put the file into {directory}"
            )
        # Запасной путь: gzip из релиза.
        url = f"{RELEASE_URL}{model.name}.gz"
        gz_path = directory / f"{model.name}.gz.part"
        LOGGER.info("Downloading %s", url)
        try:
            await _download(session, hass, url, gz_path)
            await hass.async_add_executor_job(_unpack, gz_path, model, target)
        except (aiohttp.ClientError, TimeoutError) as err:
            raise ModelError(f"{model.name}: download failed ({err})") from err
        finally:
            await hass.async_add_executor_job(lambda: gz_path.unlink(missing_ok=True))
