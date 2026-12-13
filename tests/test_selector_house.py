"""Первый шаг должен работать на любом доме: модель обучается на месте, чужих весов нет."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
sys.modules.setdefault("ula_house", types.ModuleType("ula_house"))
sys.modules["ula_house"].__path__ = [str(ROOT)]


def _load(name: str, filename: str):
    full = f"ula_house.{name}"
    spec = importlib.util.spec_from_file_location(full, ROOT / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[full] = module
    spec.loader.exec_module(module)
    return module


intent = _load("intents", "intents.py")
fast_path = _load("fast_path", "fast_path.py")
selector = _load("selector", "selector.py")
synthetic = _load("synthetic", "synthetic.py")


def house_a() -> list:
    return [
        intent.Entity("light.kitchen_ceiling", "Потолок кухня", "Кухня", "light"),
        intent.Entity("light.living_floor_lamp", "Торшер гостиная", "Гостиная", "light"),
        intent.Entity("media_player.tv_living", "Телевизор гостиная", "Гостиная", "media_player"),
        intent.Entity("sensor.bedroom_temperature", "Температура спальня", "Спальня", "sensor"),
        intent.Entity("switch.boiler", "Бойлер ванная", "Ванная", "switch"),
    ]


def house_b() -> list:
    """Другой дом: другие id, имена и комнаты — ни одной метки из первого."""
    return [
        intent.Entity("light.dining_chandelier", "Люстра столовая", "Столовая", "light"),
        intent.Entity("light.desk_lamp_office", "Лампа кабинет", "Кабинет", "light"),
        intent.Entity("fan.office_fan", "Вентилятор кабинет", "Кабинет", "fan"),
        intent.Entity("sensor.hall_humidity", "Влажность прихожая", "Прихожая", "sensor"),
    ]


class HouseModelTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "selector.json"

    def tearDown(self) -> None:
        selector.use(None, None)
        self.dir.cleanup()

    def _train(self, entities: list) -> None:
        pairs = synthetic.build(entities)
        self.assertTrue(pairs, "генератор должен давать фразы для любого дома")
        house = selector.house_hash(entities)
        selector.save(selector.train(pairs), self.path, house)
        selector.use(self.path, {item.entity_id for item in entities})

    def _chosen(self, phrase: str, entities: list) -> str | None:
        """Что ответит весь конвейер: правила плюс модель этого дома."""
        got = fast_path.match(phrase, entities)
        if not got:
            return None
        return got[0].arguments.get("entity_id") or got[0].arguments.get("script_id")

    def test_trains_on_its_own_house(self):
        entities = house_a()
        self._train(entities)
        model = selector.selector()
        self.assertTrue(model, "модель должна загрузиться")
        self.assertEqual(
            self._chosen("выключи потолок на кухне", entities), "light.kitchen_ceiling"
        )

    def test_second_house_trains_itself(self):
        self._train(house_b())
        entities = house_b()
        self.assertTrue(selector.selector())
        self.assertEqual(
            self._chosen("включи вентилятор в кабинете", entities), "fan.office_fan"
        )

    def test_foreign_model_is_ignored(self):
        self._train(house_a())
        other = house_b()
        selector.use(self.path, {item.entity_id for item in other})
        self.assertFalse(
            selector.selector(),
            "веса чужого дома не должны применяться — их место занимает обучение на месте",
        )

    def test_pipeline_works_without_model(self):
        selector.use(None, None)
        got = fast_path.match("выключи потолок на кухне", house_a())
        self.assertTrue(got, "правила должны разбирать фразу и без модели")
        self.assertEqual(got[0].arguments.get("entity_id"), "light.kitchen_ceiling")


if __name__ == "__main__":
    unittest.main()


def test_literal_numbered_id_never_matches_its_neighbor():
    devices = [intent.Entity("light.unknown", "Без имени", None, "light"),
               intent.Entity("light.unknown_2", "Без имени 2", None, "light")]
    model = selector.Selector()
    assert model.choose("вруби light unknown_2", devices) == devices[1]
    assert model.choose("погаси light.unknown_2", devices[:1]) is None


def test_centroid_counts_all_plausible_competitors():
    devices = [
        intent.Entity(f"light.device_{n}", f"Лампа {n}", "Гостиная", "light")
        for n in range(3)
    ]
    model = selector.Selector()
    model.min_score = 0.1
    model.rank_raw = lambda text, allowed: [(0.8, devices[0].entity_id),
                                           (0.15, devices[1].entity_id),
                                           (0.15, devices[2].entity_id)]
    assert model.choose("включи лампу", devices) is None
