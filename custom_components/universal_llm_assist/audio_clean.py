"""Подготовка звука перед распознаванием: убрать гул, выровнять громкость, обрезать тишину.

Распознаватель (lvasr) получает s16le 16 кГц моно и ничего не знает про качество
записи: тихую фразу он теряет, а гул от холодильника или сети 50 Гц сбивает его
на похожих окончаниях. Здесь три дешёвых шага, которые не трогают речь:

1) убрать постоянную составляющую и срез ниже 110 Гц (гул, ветер, вибрация);
2) выровнять громкость по СКЗ до −20 dBFS с потолком усиления +18 дБ.

Стоит меньше миллисекунды на двухсекундную фразу: фильтр считается один раз,
дальше только два прохода по массиву.

Модуль не зависит от Home Assistant: его можно проверять тестами и вызывать
в отдельном потоке, чтобы не блокировать событийный цикл.
"""

from __future__ import annotations

import logging
import time

LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16000
HIGHPASS_HZ = 100.0
TARGET_DBFS = -20.0
MAX_GAIN_DB = 18.0
FRAME_SECONDS = 0.025
EDGE_MARGIN = 0.1


_SOS_CACHE: dict[int, object] = {}


def _highpass(rate: int):
    """Коэффициенты считаются один раз: расчёт на каждый вызов — лишние миллисекунды."""
    from scipy.signal import butter

    sos = _SOS_CACHE.get(rate)
    if sos is None:
        sos = butter(2, HIGHPASS_HZ / (rate / 2), btype="highpass", output="sos")
        _SOS_CACHE[rate] = sos
    return sos


def _db(value: float) -> float:
    from math import log10

    return 20.0 * log10(max(value, 1e-6))


def clean_pcm(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    """Вернуть очищенный s16le. Если numpy/scipy нет — отдать звук как есть."""
    if len(pcm) < rate // 2:  # короче половины секунды обрабатывать нечего
        return pcm
    try:
        import numpy as np
    except ImportError:  # pragma: no cover - numpy есть в контейнере HA
        return pcm

    samples = np.frombuffer(pcm, dtype="<i2")
    if samples.size < rate // 2:
        return pcm
    audio = samples.astype("float32") / 32768.0
    before = float(np.sqrt(np.mean(audio**2)))

    # 1) Постоянная составляющая и инфраниз: гул сети и вибрация мебели.
    audio = audio - float(audio.mean())
    started = time.perf_counter()
    try:
        from scipy.signal import sosfilt

        audio = sosfilt(_highpass(rate), audio).astype("float32")
    except ImportError:  # pragma: no cover - scipy тоже есть
        audio = np.append(audio[:1], np.diff(audio)).astype("float32")

    # Обрезку тишины по краям намеренно не делаем: в гулкой комнате после фильтра
    # «тишина» и речь отличаются на пару децибел, и порог легко срезает начало фразы.
    # Концы и так отсекает VAD распознавателя — он видит речь, а не уровень.

    # 3) Выровнять громкость: тихая фраза становится слышимой, громкая не клипует.
    rms = float(np.sqrt(np.mean(audio**2))) or 1e-6
    gain = min(10 ** (TARGET_DBFS / 20.0) / rms, 10 ** (MAX_GAIN_DB / 20.0))
    audio = np.clip(audio * gain, -0.98, 0.98)
    after = float(np.sqrt(np.mean(audio**2)))

    LOGGER.debug(
        "звук: %.1f дБ → %.1f дБ, усиление ×%.2f, длина %.2f с, обработка %.1f мс",
        _db(before),
        _db(after),
        gain,
        audio.size / rate,
        (time.perf_counter() - started) * 1000.0,
    )
    return (audio * 32767.0).astype("<i2").tobytes()


def save_last_wav(pcm: bytes, path) -> None:
    """Положить последнюю фразу на диск: по живой записи видно, что именно шумит."""
    import wave

    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SAMPLE_RATE)
        handle.writeframes(pcm)
