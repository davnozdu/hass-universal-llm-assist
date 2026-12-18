"""Скачивание моделей: основной путь (прямой файл) и запасной (архив из релиза)."""

import hashlib
import importlib.util
import pathlib
import sys
import tempfile
import types
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULE = ROOT / "custom_components" / "universal_llm_assist" / "models.py"


def _load():
    """aiohttp нужен только внутри функций — подставляем заглушку для импорта."""
    if "aiohttp" not in sys.modules:
        stub = types.ModuleType("aiohttp")
        stub.ClientError = type("ClientError", (Exception,), {})
        stub.ClientTimeout = lambda **kwargs: None
        sys.modules["aiohttp"] = stub
    package = sys.modules.setdefault("ula_models_pkg", types.ModuleType("ula_models_pkg"))
    package.__path__ = [str(MODULE.parent)]
    spec = importlib.util.spec_from_file_location("ula_models_pkg.models", MODULE)
    module = importlib.util.module_from_spec(spec)
    sys.modules["ula_models_pkg.models"] = module
    spec.loader.exec_module(module)
    return module


models = _load()
const = _load.__globals__.get("const")  # noqa: F841  (для читателя: константы грузятся отдельно)


class DirectDownloadTest(unittest.TestCase):
    """Прямой файл с HuggingFace: хэш самого файла, без распаковки."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.payload = b"model-bytes" * 1024
        self.sha = hashlib.sha256(self.payload).hexdigest()

    def make_model(self, sha: str):
        from ula_models_pkg.local_voice_const import ModelFile

        return ModelFile("test.gguf", "", sha, "https://example.invalid/test.gguf")

    def test_matching_file_is_put_in_place(self):
        part = pathlib.Path(self.dir.name) / "test.gguf.part"
        target = pathlib.Path(self.dir.name) / "test.gguf"
        part.write_bytes(self.payload)
        models._direct(part, self.make_model(self.sha), target)
        self.assertTrue(target.is_file())
        self.assertEqual(target.read_bytes(), self.payload)
        self.assertFalse(part.exists())

    def test_wrong_checksum_is_rejected_and_removed(self):
        part = pathlib.Path(self.dir.name) / "test.gguf.part"
        target = pathlib.Path(self.dir.name) / "test.gguf"
        part.write_bytes(self.payload)
        with self.assertRaises(models.ModelError):
            models._direct(part, self.make_model("0" * 64), target)
        self.assertFalse(target.exists())
        self.assertFalse(part.exists())

    def test_model_ready_checks_the_hash(self):
        target = pathlib.Path(self.dir.name) / "test.gguf"
        target.write_bytes(self.payload)
        self.assertTrue(models.model_ready(pathlib.Path(self.dir.name), self.make_model(self.sha)))
        self.assertFalse(models.model_ready(pathlib.Path(self.dir.name), self.make_model("0" * 64)))


class _Hass:
    """Минимальная замена hass: задачи исполнителя выполняются сразу."""

    async def async_add_executor_job(self, func, *args):
        return func(*args)


class MirrorFallbackTest(unittest.TestCase):
    """HuggingFace не ответил — тот же файл берётся из релиза на GitHub."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.payload = b"model-bytes" * 1024
        self.sha = hashlib.sha256(self.payload).hexdigest()

    def make_model(self, mirror: str = "https://example.invalid/mirror/test.gguf"):
        from ula_models_pkg.local_voice_const import ModelFile

        return ModelFile("test.gguf", "", self.sha, "https://example.invalid/hf/test.gguf", mirror)

    def run_ensure(self, model, answers):
        import asyncio

        tried = []

        async def fake_download(session, hass, url, path):
            tried.append(url)
            body = answers.get(url)
            if body is None:
                raise models.ModelError("download failed (HTTP 404)")
            path.write_bytes(body)

        original = models._download
        models._download = fake_download
        try:
            asyncio.run(
                models.ensure_models(_Hass(), None, pathlib.Path(self.dir.name), (model,))
            )
        finally:
            models._download = original
        return tried

    def test_order_is_main_then_mirror(self):
        model = self.make_model()
        self.assertEqual(
            models.direct_urls(model),
            ["https://example.invalid/hf/test.gguf", "https://example.invalid/mirror/test.gguf"],
        )

    def test_mirror_used_when_main_fails(self):
        model = self.make_model()
        tried = self.run_ensure(model, {model.mirror: self.payload})
        self.assertEqual(tried, [model.url, model.mirror])
        target = pathlib.Path(self.dir.name) / "test.gguf"
        self.assertEqual(target.read_bytes(), self.payload)
        self.assertFalse(target.with_name("test.gguf.part").exists())

    def test_mirror_with_wrong_file_is_rejected(self):
        model = self.make_model()
        with self.assertRaises(models.ModelError):
            self.run_ensure(model, {model.mirror: b"broken"})
        self.assertFalse((pathlib.Path(self.dir.name) / "test.gguf").exists())

    def test_main_success_skips_mirror(self):
        model = self.make_model()
        tried = self.run_ensure(model, {model.url: self.payload})
        self.assertEqual(tried, [model.url])

    def test_intent_model_has_github_mirror(self):
        from ula_models_pkg.local_voice_const import MODEL_INTENT

        self.assertTrue(
            MODEL_INTENT.mirror.startswith(
                "https://github.com/davnozdu/hass-universal-llm-assist/releases/download/models-v2/"
            )
        )
        self.assertTrue(MODEL_INTENT.mirror.endswith(MODEL_INTENT.name))
