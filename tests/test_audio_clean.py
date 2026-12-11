"""Подготовка звука: шум убран, тихая речь усилена, речь и длина не тронуты."""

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
rng = np.random.default_rng(5)


def build(seconds: float, hum: float = 0.3, speech: float = 0.05) -> bytes:
    t = np.arange(int(RATE * seconds)) / RATE
    signal = speech * np.sin(2 * math.pi * 440 * t) + hum * np.sin(2 * math.pi * 50 * t) + 0.1
    return (np.clip(signal, -1, 0.99) * 32767).astype("<i2").tobytes()


def speech_like(seconds: float, level: float = 1.0) -> np.ndarray:
    """Похоже на речь: слоги 3,5 Гц и три форманты — иначе чистка примет тон за шум."""
    t = np.arange(int(RATE * seconds)) / RATE
    syllable = np.clip(np.sin(2 * math.pi * 3.5 * t), 0, None)
    formants = (
        0.5 * np.sin(2 * math.pi * 220 * t)
        + 0.3 * np.sin(2 * math.pi * 900 * t)
        + 0.2 * np.sin(2 * math.pi * 2400 * t)
    )
    return level * syllable * formants


def noisy(seconds: float, level: float, noise: float = 0.02) -> bytes:
    t = np.arange(int(RATE * seconds)) / RATE
    signal = speech_like(seconds, level) + noise * rng.normal(size=t.size)
    signal += 0.02 * np.sin(2 * math.pi * 50 * t)
    return (np.clip(signal, -0.99, 0.99) * 32767).astype("<i2").tobytes()


def as_float(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0


def rms(pcm: bytes) -> float:
    return float(np.sqrt(np.mean(as_float(pcm) ** 2)))


def band(pcm: bytes, low: float, high: float) -> float:
    data = as_float(pcm)
    values = np.abs(np.fft.rfft(data)) ** 2
    freqs = np.fft.rfftfreq(data.size, 1 / RATE)
    return float(values[(freqs >= low) & (freqs <= high)].sum())


def test_hum_is_removed():
    pcm = build(2.0)
    assert band(audio_clean.clean_pcm(pcm), 45, 55) < band(pcm, 45, 55) / 2


def test_level_is_normalized():
    for hum in (0.02, 0.3, 0.8):
        level = rms(audio_clean.clean_pcm(build(2.0, hum=hum)))
        assert 0.05 < level <= 0.12, level


def test_far_speech_is_amplified():
    quiet = noisy(3.0, 0.04)
    before, after = rms(quiet), rms(audio_clean.clean_pcm(quiet))
    assert after > before * 2, (before, after)
    assert after > 0.05, after


def test_noise_floor_drops_more_than_speech():
    pcm = noisy(3.0, 0.2)
    cleaned = audio_clean.clean_pcm(pcm)
    speech_ratio = band(cleaned, 200, 3000) / band(pcm, 200, 3000)
    noise_ratio = band(cleaned, 4000, 7500) / band(pcm, 4000, 7500)
    assert noise_ratio < speech_ratio, (speech_ratio, noise_ratio)


def test_denoise_can_be_switched_off():
    pcm = noisy(2.0, 0.2)
    plain = audio_clean.clean_pcm(pcm, denoise=False)
    assert len(plain) == len(pcm)
    assert rms(plain) > 0  # звук не пропал
    # Без шумоподавления шумовая полка остаётся на месте.
    assert band(plain, 4000, 7500) > band(audio_clean.clean_pcm(pcm), 4000, 7500)


def test_length_is_unchanged():
    pcm = build(3.0)
    assert len(audio_clean.clean_pcm(pcm)) == len(pcm)


def test_short_and_empty_input_are_returned_as_is():
    assert audio_clean.clean_pcm(b"") == b""
    short = b"\x00\x01" * 800
    assert audio_clean.clean_pcm(short) == short


def test_processing_is_fast_enough():
    pcm = noisy(5.0, 0.3)
    audio_clean.clean_pcm(pcm)  # прогрев кэшей фильтра и окна
    started = time.perf_counter()
    audio_clean.clean_pcm(pcm)
    elapsed = (time.perf_counter() - started) * 1000
    # Распознавание занимает сотни миллисекунд: обработка не должна быть заметной.
    assert elapsed < 40, f"{elapsed:.1f} мс"
