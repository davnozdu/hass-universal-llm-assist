"""Короткий сигнал «слушаю» в конце вопроса ассистента.

Когда ассистент спрашивает («…Верно?», «Уточните: …?»), колонка после ответа
сама начинает слушать без слова активации. Сама она при этом не звучит — только
светится (у Voice PE звук активации играет лишь после слова активации). Поэтому
в конец такого ответа мы дописываем тихий двойной сигнал: услышал его — можно
отвечать.

Сигнал добавляется только к ответам, после которых разговор действительно
продолжается: агент отмечает их здесь (`mark_expecting`), а синтез речи спрашивает
(`expects_answer`). Обычное «Включил свет.» звучит как раньше.
"""

from __future__ import annotations

import io
import math
import struct
import time
import wave

# Ответ, после которого ждём человека, и когда мы его отметили. Синтез речи
# приходит сразу после ответа агента, так что минуты хватает с запасом.
_EXPECTING: dict[str, float] = {}
TTL = 60.0
LIMIT = 64

# Две короткие ноты вверх (ми и си второй октавы), мягкие края, без щелчков.
NOTES = ((659.25, 0.075), (987.77, 0.11))
GAP = 0.035
LEAD = 0.12
VOLUME = 0.22


def _key(text: str) -> str:
    return " ".join(str(text or "").split())


def mark_expecting(text: str, now: float | None = None) -> None:
    """Агент задал вопрос и держит разговор открытым."""
    now = time.monotonic() if now is None else now
    for key in [k for k, at in _EXPECTING.items() if now - at > TTL]:
        _EXPECTING.pop(key, None)
    while len(_EXPECTING) >= LIMIT:
        _EXPECTING.pop(min(_EXPECTING, key=_EXPECTING.__getitem__), None)
    key = _key(text)
    if key:
        _EXPECTING[key] = now


def expects_answer(text: str, now: float | None = None) -> bool:
    """После этой фразы колонка будет слушать ответ."""
    now = time.monotonic() if now is None else now
    at = _EXPECTING.get(_key(text))
    return at is not None and now - at <= TTL


def _tone(rate: int, channels: int, width: int) -> bytes:
    peak = (1 << (8 * width - 1)) - 1
    samples: list[int] = [0] * int(rate * LEAD)
    for index, (freq, seconds) in enumerate(NOTES):
        count = int(rate * seconds)
        fade = max(1, int(rate * 0.012))
        for i in range(count):
            edge = min(1.0, i / fade, (count - 1 - i) / fade)
            envelope = 0.5 - 0.5 * math.cos(math.pi * edge)
            samples.append(int(peak * VOLUME * envelope * math.sin(2 * math.pi * freq * i / rate)))
        if index < len(NOTES) - 1:
            samples.extend([0] * int(rate * GAP))
    samples.extend([0] * int(rate * 0.05))
    if width == 2:
        frame = struct.Struct("<" + "h" * channels)
        return b"".join(frame.pack(*([value] * channels)) for value in samples)
    if width == 1:
        return bytes(((value >> 8) + 128) & 0xFF for value in samples for _ in range(channels))
    raise ValueError(f"unsupported sample width {width}")


def append_cue(wav_bytes: bytes) -> bytes:
    """WAV с сигналом в конце; при любом непонятном формате — исходный WAV."""
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as src:
            params = src.getparams()
            frames = src.readframes(src.getnframes())
        cue = _tone(params.framerate, params.nchannels, params.sampwidth)
    except (wave.Error, EOFError, ValueError, struct.error):
        return wav_bytes
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(params.nchannels)
        dst.setsampwidth(params.sampwidth)
        dst.setframerate(params.framerate)
        dst.writeframes(frames + cue)
    return out.getvalue()
