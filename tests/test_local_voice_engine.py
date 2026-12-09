"""Local speech engines against the real executables.

Needs host builds of lvasr and xrealtts in $LOCAL_VOICE_BIN and unpacked models
(en-ru-uk.tzf, silero_vad.onnx, silero_v56_q8.bin) in $LOCAL_VOICE_MODELS; skipped otherwise.
"""

import array
import asyncio
import importlib.util
import io
import os
from pathlib import Path
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
SPEC = importlib.util.spec_from_file_location("universal_llm_engine", ROOT / "engine.py")
engine = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(engine)

BIN = Path(os.environ.get("LOCAL_VOICE_BIN", "/nonexistent"))
MODELS = Path(os.environ.get("LOCAL_VOICE_MODELS", "/nonexistent"))
READY = all((BIN / b).is_file() for b in ("lvasr", "xrealtts")) and all(
    (MODELS / m).is_file() for m in ("en-ru-uk.tzf", "silero_vad.onnx", "silero_v56_q8.bin")
)


def to_pcm16k(wav_bytes: bytes) -> bytes:
    """48 kHz s16 mono WAV -> 16 kHz s16 mono PCM."""
    with wave.open(io.BytesIO(wav_bytes)) as w:
        s = array.array("h", w.readframes(w.getnframes()))
    return array.array(
        "h", ((s[i] + s[i + 1] + s[i + 2]) // 3 for i in range(0, len(s) - 2, 3))
    ).tobytes()


class BinaryPathTests(unittest.TestCase):
    def test_bundled_executables_per_arch(self):
        for machine, arch in (("x86_64", "x86_64"), ("AMD64", "x86_64"), ("aarch64", "aarch64")):
            for name in ("lvasr", "xrealtts"):
                path = engine.binary_path(name, machine)
                self.assertEqual(path.parts[-2:], (arch, name))
        with self.assertRaises(engine.EngineError):
            engine.binary_path("lvasr", "armv7l")


@unittest.skipUnless(READY, "host engine builds or models missing")
class EngineTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.asr = engine.AsrServer(
            BIN / "lvasr", MODELS / "en-ru-uk.tzf", MODELS / "silero_vad.onnx", 4
        )
        await self.asr.start()

    async def asyncTearDown(self):
        await self.asr.stop()

    async def say(self, text, voice="xenia", speed=1.0):
        return await engine.synthesize(
            BIN / "xrealtts", MODELS / "silero_v56_q8.bin", text, voice, speed, 4
        )

    async def test_speak_then_recognize(self):
        phrase = "Включи свет в гостиной и выключи телевизор."
        wav = await self.say(phrase)
        self.assertEqual(wav[:4], b"RIFF")
        self.assertEqual(self.asr.languages, ["en", "ru", "uk"])
        for beam in (4, 1):
            text = await self.asr.recognize(to_pcm16k(wav), "ru", beam)
            self.assertEqual(text.lower().rstrip("."), phrase.lower().rstrip("."))
        self.assertEqual(await self.asr.recognize(b"", "ru", 4), "")

    async def test_restarts_after_crash(self):
        wav = await self.say("Привет", "aidar", 1.2)
        self.asr._proc.kill()
        await self.asr._proc.wait()
        self.assertIn("привет", (await self.asr.recognize(to_pcm16k(wav), "ru", 1)).lower())

    async def test_concurrent_requests(self):
        pcm = to_pcm16k(await self.say("Открой шторы", "baya"))
        results = await asyncio.gather(*(self.asr.recognize(pcm, "ru", 1) for _ in range(3)))
        self.assertTrue(all("шторы" in r.lower() for r in results))

    async def test_empty_text_is_rejected(self):
        with self.assertRaises(engine.EngineError):
            await self.say(" \n ")


if __name__ == "__main__":
    unittest.main()
