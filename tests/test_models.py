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
