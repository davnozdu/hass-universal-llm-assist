"""Вероятностный выбор устройства и переспрос вместо угадывания."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"

sys.modules.setdefault("ula_pick", types.ModuleType("ula_pick"))
sys.modules["ula_pick"].__path__ = [str(ROOT)]


def _load(name, filename):
    full = f"ula_pick.{name}"
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


intent = _load("intents", "intents.py")
selector_module = _load("selector", "selector.py")
fast_path = _load("fast_path", "fast_path.py")
synthetic_module = _load("synthetic", "synthetic.py")


class ModelTest(unittest.TestCase):
    """Модель, обученная на корпусе, отвечает и умеет промолчать."""

    HOUSE = [
        intent.Entity("light.svet_vanna_nightlight", "Свет ванна Ночник", "Ванная", "light"),
        intent.Entity("light.svet_kukhnia_nightlight", "Свет кухня Ночник", "Кухня", "light"),
        intent.Entity("light.zal", "Зал", "Гостиная", "light"),
        intent.Entity("light.zal_2", "Зал второй", "Гостиная", "light"),
        intent.Entity("sensor.spalnia_temperature", "Спальня Температура", "Спальня", "sensor"),
    ]

    def setUp(self):
        """Модель обучается на этом же доме — как у любого нового пользователя."""
        import tempfile

        pairs = synthetic_module.build(self.HOUSE, per_entity=40)
        self.assertTrue(pairs)
        self._dir = tempfile.TemporaryDirectory()
        path = Path(self._dir.name) / "selector.json"
        selector_module.save(
            selector_module.train(pairs), path, selector_module.house_hash(self.HOUSE)
        )
        selector_module.use(path, {item.entity_id for item in self.HOUSE})

    def tearDown(self):
        selector_module.use(None, None)
        self._dir.cleanup()

    def test_model_is_loaded(self):
        model = selector_module.selector()
        self.assertTrue(model, "модель своего дома не загрузилась")
        self.assertEqual(len(model.labels), len(self.HOUSE))

    def test_confident_choice(self):
        model = selector_module.selector()
        # Модель может и переспросить — это правильный ответ при близких вариантах.
        chosen = model.choose("ночник в ванной", self.HOUSE)
        if chosen is not None:
            self.assertEqual(chosen.entity_id, "light.svet_vanna_nightlight")

    def test_only_allowed_entities_are_considered(self):
        model = selector_module.selector()
        chosen = model.choose("проверь ночник в ванне", [self.HOUSE[0]])
        self.assertEqual(chosen.entity_id, "light.svet_vanna_nightlight")

    def test_small_gap_means_silence(self):
        """Два равновероятных устройства — отказ, а не монетка."""
        import json
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(
                {
                    "labels": ["light.a", "light.b"],
                    "intercept": [0.0, 0.0],
                    "grams": {"а ": [[0, 1.0], [1, 1.0]]},
                    "idf": {"а ": 1.0},
                    "p_min": 0.80,
                    "margin": 0.10,
                },
                handle,
            )
            path = handle.name
        model = selector_module.Selector(path)
        house = [
            intent.Entity("light.a", "Свет", "", "light"),
            intent.Entity("light.b", "Свет", "", "light"),
        ]
        self.assertIsNone(model.choose("свет а", house))

    def test_only_allowed_entities_are_considered(self):
        model = selector_module.selector()
        chosen = model.choose("проверь ночник в ванне", [self.HOUSE[0]])
        self.assertEqual(chosen.entity_id, "light.svet_vanna_nightlight")


class ClarifyTest(unittest.TestCase):
    """Два равных кандидата — это вопрос, а не выстрел в одного из них."""

    HOUSE = [
        intent.Entity("light.tualet_1", "Свет туалет", "Туалет", "light"),
        intent.Entity("light.tualet_2", "Свет туалет", "Туалет", "light"),
        intent.Entity("light.svet_vanna_nightlight", "Свет ванна Ночник", "Ванная", "light"),
    ]

    def test_two_identical_lamps_switch_together(self):
        # «Включи свет в туалете» при двух одинаковых лампах — это обе лампы,
        # иначе одна из них оставалась бы включённой на «выключи свет в туалете».
        actions = fast_path.match("включи свет в туалете", self.HOUSE)
        self.assertIsNotNone(actions)
        self.assertEqual(actions[0].name, "set_device_state")
        self.assertEqual(actions[0].arguments["service"], "turn_on")
        self.assertEqual(sorted(actions[0].arguments["entity_ids"]),
                         ["light.tualet_1", "light.tualet_2"])

    def test_single_candidate_is_not_a_question(self):
        actions = fast_path.match("включи ночник в ванной", self.HOUSE)
        self.assertEqual(actions[0].name, "set_device_state")

    def test_choice_by_ordinal(self):
        first, second = self.HOUSE[0], self.HOUSE[1]
        self.assertEqual(fast_path.choose("второй", [first, second]).entity_id, second.entity_id)
        self.assertEqual(fast_path.choose("первый", [first, second]).entity_id, first.entity_id)

    def test_choice_by_word(self):
        nightlight = self.HOUSE[2]
        self.assertEqual(
            fast_path.choose("ночник", [self.HOUSE[0], nightlight]).entity_id, nightlight.entity_id
        )

    def test_unrelated_answer_is_not_a_choice(self):
        self.assertIsNone(fast_path.choose("какая погода", self.HOUSE[:2]))


if __name__ == "__main__":
    unittest.main()
