"""Шумоподавление и усиление перед распознаванием.

Распознаватель (lvasr) получает s16le 16 кГц моно и ничего не знает про качество
записи: тихую фразу из дальнего угла он теряет, а гул холодильника и сети сбивает
его на похожих окончаниях — отсюда «масвад24» вместо «москва 24».

Порядок шагов:

1) постоянная составляющая и срез ниже 100 Гц — гул сети, ветер, вибрация;
2) спектральное вычитание шума: шумовая полка оценивается по самым тихим кадрам
   (15-й процентиль), из каждого кадра вычитается она же с запасом, остаток
   подрезается снизу — речь не «выбеливается» до свиста;
3) усиление: выравнивание по СКЗ до −20 dBFS с запасом до +30 дБ (дальняя речь),
   у громкой — только уменьшение, мягкий лимитер вместо жёсткого клипа.

Двухсекундная фраза — единицы миллисекунд, десятисекундная — десятки: на фоне
распознавания (0,6–1,8 с) это доли процента. Всё считается в том же потоке
исполнителя, событийный цикл Home Assistant не трогается.

Модуль не зависит от Home Assistant: проверяется тестами напрямую.
"""

from __future__ import annotations

import logging
import time

LOGGER = logging.getLogger(__name__)

SAMPLE_RATE = 16000
HIGHPASS_HZ = 100.0
TARGET_DBFS = -20.0
MAX_GAIN_DB = 30.0
MIN_GAIN_DB = -12.0

# Спектральное вычитание.
FRAME = 512
HOP = 128
NOISE_PERCENTILE = 15.0
OVER_SUBTRACTION = 1.2
GAIN_FLOOR = 0.25  # −12 дБ: ниже не опускаем — иначе срезаются и гласные
GAIN_SMOOTH = 0.6

_SOS_CACHE: dict[int, object] = {}
_WINDOW_CACHE: dict[int, object] = {}


def _highpass(rate: int):
    """Коэффициенты считаются один раз: расчёт на каждый вызов — лишние миллисекунды."""
    from scipy.signal import butter

    sos = _SOS_CACHE.get(rate)
    if sos is None:
        sos = butter(2, HIGHPASS_HZ / (rate / 2), btype="highpass", output="sos")
        _SOS_CACHE[rate] = sos
    return sos


def _window(size: int):
    from numpy import hanning

    window = _WINDOW_CACHE.get(size)
    if window is None:
        window = hanning(size).astype("float32")
        _WINDOW_CACHE[size] = window
    return window


def _db(value: float) -> float:
    from math import log10

    return 20.0 * log10(max(value, 1e-6))


def spectral_gate(audio, rate: int = SAMPLE_RATE):
    """Вычесть шумовую полку из спектра речи и собрать звук обратно."""
    import numpy as np

    if audio.size < FRAME * 4:
        return audio
    window = _window(FRAME)
    frames_count = 1 + (audio.size - FRAME) // HOP
    offsets = np.arange(FRAME)[None, :] + HOP * np.arange(frames_count)[:, None]
    frames = audio[offsets] * window

    spectrum = np.fft.rfft(frames, axis=1)
    magnitude = np.abs(spectrum)
    phase = spectrum / (magnitude + 1e-9)

    # Шумовая полка: самые тихие кадры. Речь занимает меньшую часть фразы,
    # поэтому процентиль ниже медианы и не зависит от громких слов.
    floor = np.percentile(magnitude, NOISE_PERCENTILE, axis=0)
    gain = 1.0 - OVER_SUBTRACTION * floor[None, :] / (magnitude + 1e-9)
    gain = np.clip(gain, GAIN_FLOOR, 1.0)

    # Сглаживание по времени: без него на границах кадров слышно «дребезг»,
    # и распознаватель принимает его за согласные. Один проход фильтра по столбцам —
    # цикл на Python здесь стоил бы сотни миллисекунд.
    from scipy.signal import lfilter

    smoothed = lfilter(
        [1.0 - GAIN_SMOOTH], [1.0, -GAIN_SMOOTH], gain, axis=0
    ).astype("float32")

    restored = np.fft.irfft(spectrum * smoothed, n=FRAME, axis=1) * window

    # Перекрытие с суммированием окон, нормировка на сумму квадратов окна.
    # Кадры режутся на куски по HOP и складываются срезом — без медленного np.add.at.
    stride = FRAME // HOP
    total = np.zeros(audio.size + FRAME, dtype="float32")
    weight = np.zeros(audio.size + FRAME, dtype="float32")
    square = (window * window).astype("float32")
    restored = restored.astype("float32")
    for k in range(stride):
        left = k * HOP
        span = left + frames_count * HOP
        total[left:span] += restored[:, left : left + HOP].ravel()
        weight[left:span] += np.tile(square[left : left + HOP], frames_count)
    total /= np.maximum(weight, 1e-6)
    return total[: audio.size].astype("float32")


def amplify(audio, rate: int = SAMPLE_RATE):
    """Выровнять громкость: дальнюю речь поднять, близкую не загнать в клип."""
    import numpy as np

    rms = float(np.sqrt(np.mean(audio**2))) or 1e-6
    gain = 10 ** (TARGET_DBFS / 20.0) / rms
    gain = min(max(gain, 10 ** (MIN_GAIN_DB / 20.0)), 10 ** (MAX_GAIN_DB / 20.0))
    audio = audio * gain
    # Мягкий лимитер: тихое пропускает как есть, громкие пики поджимает плавно —
    # согласные не превращаются в треск, а тело фразы не теряет громкость.
    import numpy as np

    audio = np.tanh(audio) * 0.98
    return audio.astype("float32"), gain


def clean_pcm(pcm: bytes, rate: int = SAMPLE_RATE, denoise: bool = True) -> bytes:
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
    started = time.perf_counter()

    # 1) Постоянная составляющая и инфраниз.
    audio = audio - float(audio.mean())
    try:
        from scipy.signal import sosfilt

        audio = sosfilt(_highpass(rate), audio).astype("float32")
    except ImportError:  # pragma: no cover - scipy тоже есть
        audio = np.append(audio[:1], np.diff(audio)).astype("float32")

    # 2) Шумоподавление — по желанию, выключается в настройках плагина.
    if denoise:
        audio = spectral_gate(audio, rate)

    # 3) Усиление и мягкий лимитер.
    audio, gain = amplify(audio, rate)
    after = float(np.sqrt(np.mean(audio**2)))

    LOGGER.debug(
        "звук: %.1f дБ → %.1f дБ, усиление ×%.2f, шумоподавление %s, длина %.2f с, %.1f мс",
        _db(before),
        _db(after),
        gain,
        "вкл" if denoise else "выкл",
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
