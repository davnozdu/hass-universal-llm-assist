"""Подготовка звука: гул убран, громкость выровнена, речь и длина не тронуты."""

import importlib.util
import math
import pathlib
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
path = ROOT / "custom_components" / "universal_llm_assist" / "audio_clean.py"
spec = importlib.util.spec_from_file_location("audio_clean", path)
audio_clean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audio_clean)

RATE = 16000


def build(seconds: float, hum: float = 0.3, speech: float = 0.05) -> bytes:
    t = np.arange(int(RATE * seconds)) / RATE
    signal = speech * np.sin(2 * math.pi * 440 * t) + hum * np.sin(2 * math.pi * 50 * t) + 0.1
    return (np.clip(signal, -1, 0.99) * 32767).astype("<i2").tobytes()


def spectrum(pcm: bytes) -> tuple[np.ndarray, np.ndarray]:
    data = np.frombuffer(pcm, dtype="<i2").astype("float32")
    return np.abs(np.fft.rfft(data)), np.fft.rfftfreq(data.size, 1 / RATE)


def band(values: np.ndarray, freqs: np.ndarray, low: float, high: float) -> float:
    return float(values[(freqs >= low) & (freqs <= high)].max())


def test_hum_is_removed():
    pcm = build(2.0)
    before, freqs = spectrum(pcm)
    after, _ = spectrum(audio_clean.clean_pcm(pcm))
    # Двухполосный фильтр ниже 100 Гц: гул падает в разы, а не в сотни раз.
    assert band(after, freqs, 45, 55) < band(before, freqs, 45, 55) / 2


def test_speech_band_survives():
    pcm = build(2.0)
    before, freqs = spectrum(pcm)
    after, _ = spectrum(audio_clean.clean_pcm(pcm))
    # Речь не глушим: после выравнивания громкости она остаётся в сигнале.
    assert band(after, freqs, 435, 445) > 0


def test_level_is_normalized():
    for hum in (0.02, 0.3, 0.8):
        data = np.frombuffer(audio_clean.clean_pcm(build(2.0, hum=hum)), dtype="<i2") / 32768.0
        rms = float(np.sqrt(np.mean(data**2)))
        assert 0.05 < rms <= 0.12, rms


def test_length_is_unchanged():
    pcm = build(3.0)
    assert len(audio_clean.clean_pcm(pcm)) == len(pcm)


def test_short_and_empty_input_are_returned_as_is():
    assert audio_clean.clean_pcm(b"") == b""
    short = b"\x00\x01" * 800
    assert audio_clean.clean_pcm(short) == short


def test_processing_is_fast_enough():
    pcm = build(5.0)
    audio_clean.clean_pcm(pcm)  # прогрев кэша фильтра
    started = time.perf_counter()
    audio_clean.clean_pcm(pcm)
    elapsed = (time.perf_counter() - started) * 1000
    # Распознавание занимает сотни миллисекунд: обработка не должна быть заметной.
    assert elapsed < 30, f"{elapsed:.1f} мс"
