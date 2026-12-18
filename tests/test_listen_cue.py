"""Сигнал «слушаю» в конце вопроса агента."""

from __future__ import annotations

import io
import struct
import wave

from custom_components.universal_llm_assist import listen_cue


def _wav(seconds: float = 0.5, rate: int = 48000, width: int = 2) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as dst:
        dst.setnchannels(1)
        dst.setsampwidth(width)
        dst.setframerate(rate)
        dst.writeframes(b"\x00" * int(rate * seconds) * width)
    return out.getvalue()


def _frames(data: bytes) -> tuple[wave._wave_params, bytes]:
    with wave.open(io.BytesIO(data), "rb") as src:
        return src.getparams(), src.readframes(src.getnframes())


def test_cue_appended_after_speech():
    speech = _wav()
    params_in, frames_in = _frames(speech)
    params, frames = _frames(listen_cue.append_cue(speech))
    assert (params.nchannels, params.sampwidth, params.framerate) == (1, 2, 48000)
    assert frames.startswith(frames_in)
    tail = frames[len(frames_in):]
    seconds = len(tail) / 2 / 48000
    assert 0.3 < seconds < 0.5, seconds
    peak = max(abs(v) for (v,) in struct.iter_unpack("<h", tail))
    assert 0.15 * 32767 < peak <= 0.25 * 32767  # тихо, без перегруза


def test_cue_for_8_bit_and_stereo():
    for width in (1, 2):
        out = io.BytesIO()
        with wave.open(out, "wb") as dst:
            dst.setnchannels(2)
            dst.setsampwidth(width)
            dst.setframerate(22050)
            dst.writeframes(b"\x80" * 200 * 2 * width)
        params, frames = _frames(listen_cue.append_cue(out.getvalue()))
        assert params.nchannels == 2 and params.sampwidth == width
        assert len(frames) > 200 * 2 * width


def test_unknown_audio_left_as_is():
    for data in (b"", b"ID3 not a wav", b"RIFF\x00\x00"):
        assert listen_cue.append_cue(data) == data


def test_only_marked_answers_get_cue():
    listen_cue._EXPECTING.clear()
    listen_cue.mark_expecting("Включил свет на кухне.  Верно?", now=100.0)
    assert listen_cue.expects_answer("Включил свет на кухне. Верно?", now=101.0)
    assert not listen_cue.expects_answer("Включил свет на кухне.", now=101.0)
    assert not listen_cue.expects_answer("Включил свет на кухне. Верно?", now=100.0 + listen_cue.TTL + 1)


def test_marks_are_bounded():
    listen_cue._EXPECTING.clear()
    for i in range(listen_cue.LIMIT * 3):
        listen_cue.mark_expecting(f"вопрос {i}?", now=float(i))
    assert len(listen_cue._EXPECTING) <= listen_cue.LIMIT
    assert listen_cue.expects_answer(f"вопрос {listen_cue.LIMIT * 3 - 1}?", now=float(listen_cue.LIMIT * 3))


def test_agent_marks_questions_not_plain_answers():
    """Ответ, после которого колонка слушает, отмечен; обычный «Включил.» — нет."""
    from types import SimpleNamespace

    from custom_components.universal_llm_assist import intent_agent

    agent_cls = next(
        obj for obj in vars(intent_agent).values()
        if isinstance(obj, type) and "_result" in vars(obj)
    )
    user_input = SimpleNamespace(language="ru", conversation_id="c1")
    listen_cue._EXPECTING.clear()
    asked = agent_cls._result(user_input, "Включил свет на кухне. Верно?", keep=True)
    done = agent_cls._result(user_input, "Включил свет на кухне.", keep=False)
    assert asked.continue_conversation and not done.continue_conversation
    assert listen_cue.expects_answer("Включил свет на кухне. Верно?")
    assert not listen_cue.expects_answer("Включил свет на кухне.")


def test_tts_adds_cue_only_to_questions_and_only_when_on():
    import asyncio
    from types import SimpleNamespace

    import pytest

    pytest.importorskip("mutagen")  # нужны модулю tts самого Home Assistant
    pytest.importorskip("haffmpeg")
    from custom_components.universal_llm_assist import tts as tts_module

    plain = _wav(0.2)

    class Runtime:
        def __init__(self, cue: bool):
            self.settings = {"local_voice": "xenia", "local_speed": 1.0, "local_listen_cue": cue}

        async def speak(self, *_args):
            return plain

    def say(cue: bool, text: str) -> bytes:
        entity = tts_module.LocalVoiceTTS(SimpleNamespace(entry_id="e1"), Runtime(cue))
        ext, audio = asyncio.run(entity.async_get_tts_audio(text, "ru", {}))
        assert ext == "wav"
        return audio

    listen_cue._EXPECTING.clear()
    listen_cue.mark_expecting("Уточните: кухня или зал?")
    assert len(say(True, "Уточните: кухня или зал?")) > len(plain)
    assert say(False, "Уточните: кухня или зал?") == plain
    assert say(True, "Включил свет.") == plain
