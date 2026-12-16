"""Журнал для обучения: лимит размера, ротация, память об отказе."""

import tempfile
import unittest
from pathlib import Path

from custom_components.universal_llm_assist import confirm
from custom_components.universal_llm_assist.history import HISTORY_MAX_BYTES, HistoryLog


class HistoryLogTest(unittest.TestCase):
    def test_default_limit_is_500_mb(self):
        self.assertEqual(HISTORY_MAX_BYTES, 500 * 1024 * 1024)

    def test_total_size_never_exceeds_the_limit_for_long(self):
        with tempfile.TemporaryDirectory() as folder:
            log = HistoryLog(folder, max_bytes=20_000, segment_bytes=2_000)
            for index in range(2_000):
                log.append({"event": "executed", "phrase": f"включи ленту {index}", "n": index})
            # Лимит + один незаконченный сегмент.
            self.assertLessEqual(log.size(), 20_000 + 2_000 + 200)
            records = list(log.read())
            self.assertEqual(records[-1]["n"], 1_999)  # свежее сохранилось
            self.assertGreater(records[0]["n"], 0)  # старое вытеснено

    def test_records_are_json_lines_with_cyrillic(self):
        with tempfile.TemporaryDirectory() as folder:
            log = HistoryLog(folder)
            self.assertTrue(log.append({"event": "rejected", "phrase": "включи ленту 1"}))
            text = next(Path(folder).glob("history-*.jsonl")).read_text(encoding="utf-8")
            self.assertIn("включи ленту 1", text)

    def test_unwritable_folder_does_not_raise(self):
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "file"
            blocker.write_text("x")
            self.assertFalse(HistoryLog(blocker / "sub").append({"event": "x"}))


class RejectionMemoryTest(unittest.TestCase):
    def test_entity_ids_of_actions(self):
        actions = [("set_device_state", {"entity_ids": ["light.a", "light.b"], "service": "turn_on", "fallback_ids": ["light.c"]})]
        self.assertEqual(confirm.entity_ids_of(actions), {"light.a", "light.b", "light.c"})
        self.assertEqual(confirm.entity_ids_of([("set_device_state", {"entity_id": "all"})]), set())

    def test_related_phrases_share_the_device_word_not_the_verb(self):
        stems = confirm.phrase_stems("Включи ленту 1")
        self.assertTrue(confirm.is_related(stems, "включи ленту один"))
        self.assertFalse(confirm.is_related(stems, "включи телевизор"))
        self.assertFalse(confirm.is_related(stems, "выключи свет"))


if __name__ == "__main__":
    unittest.main()
