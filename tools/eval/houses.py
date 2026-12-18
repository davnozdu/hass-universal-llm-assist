"""Дома для прогона корпуса команд.

`ilya` повторяет дом из тестов интеграции (зал = Гостиная, близнецы «Свет туалет»,
«Увлажнитель Зал» с доменом light, ночники и Ambilight). `big` — большая квартира
на 50+ сущностей: в ней несколько ламп в одной комнате, комнаты без нужного прибора,
шторы, климат, медиа и сцены; список длиннее 30, поэтому работает и отбор приборов
для промпта модели.

У каждой комнаты записано, что человек считает «светом» в ней: `main` — то, что
гасит «выключи свет на кухне», `extra` — ночники и ленты, которые добавляются
только к «весь свет на кухне». Ожидания корпуса строятся из этих списков, а не из
кода интеграции, иначе прогон проверял бы код сам на себе.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Dev:
    entity_id: str
    name: str
    area: str | None
    state: str = "on"
    attrs: tuple[tuple[str, object], ...] = ()
    aliases: tuple[str, ...] = ()
    appliance: bool = False  # домен light, но это техника: «весь свет» её не трогает

    @property
    def domain(self) -> str:
        return self.entity_id.split(".", 1)[0]


@dataclass(frozen=True)
class Room:
    area: str
    loc: tuple[str, ...]  # «в зале», «в гостиной»
    nom: tuple[str, ...]  # «зал», «гостиная»: «свет зал», «зал свет»
    main: tuple[str, ...]
    extra: tuple[str, ...] = ()
    temperature: str | None = None
    humidity: str | None = None


@dataclass(frozen=True)
class Thing:
    """Прибор, который называют словом: «телевизор», «ночник в зале»."""

    ids: tuple[str, ...]
    kind: str  # light switch media vacuum cover climate fan humidifier lock script scene
    acc: tuple[str, ...]  # винительный: «включи ___»
    nom: tuple[str, ...] = ()  # именительный: «___ включён?»
    room: str | None = None  # комната, если имя её называет


@dataclass
class House:
    key: str
    devices: list[Dev]
    rooms: list[Room]
    things: list[Thing]
    area_aliases: dict[str, str] = field(default_factory=dict)

    def lights(self) -> list[str]:
        """Что гасит «выключи весь свет»: все лампы дома, кроме техники с доменом light."""
        return [d.entity_id for d in self.devices if d.domain == "light" and not d.appliance]

    def room(self, area: str) -> Room:
        return next(r for r in self.rooms if r.area == area)


LIT = (("brightness", 128), ("color_mode", "brightness"), ("supported_color_modes", ["brightness", "hs"]))


def _l(eid, name, area, **kw):
    return Dev(eid, name, area, "on", LIT, **kw)


ILYA = House(
    key="ilya",
    area_aliases={"зал": "Гостиная"},
    devices=[
        _l("light.svet_zal", "Свет в зале", "Гостиная"),
        _l("light.svet_zal_nightlight", "Свет в зале Ночник", "Гостиная"),
        _l("light.svet_zal_ambilight", "Свет в зале Ambilight", "Гостиная"),
        _l("light.zal", "Зал", "Гостиная"),
        _l("light.zal_2", "Увлажнитель Зал", "Гостиная", appliance=True),
        _l("light.svet_kukhnia", "Свет кухня", "Кухня"),
        _l("light.svet_kukhnia_nightlight", "Свет кухня Ночник", "Кухня"),
        _l("light.svet_spalnia", "Свет спальня", "Спальня"),
        _l("light.tualet_1", "Свет туалет", "Туалет"),
        _l("light.tualet_2", "Свет туалет", "Туалет"),
        _l("light.svet_tualet_nightlight", "Свет туалет Ночник", "Туалет"),
        _l("light.svet_vanna", "Свет ванна", "Ванная"),
        _l("light.svet_vanna_nightlight", "Свет ванна Ночник", "Ванная"),
        Dev("media_player.televizor", "Телевизор", "Гостиная", "playing",
            (("volume_level", 0.3), ("is_volume_muted", False))),
        Dev("script.google_zal_24", "Москва 24 в зале", None, "off", aliases=("Москва 24",)),
        Dev("script.stop_zal", "Выключить плеер в зале", None, "off"),
        Dev("vacuum.x20", "Xiaomi Robot Vacuum X20 Max", "Гостиная", "docked"),
        Dev("switch.boiler", "Бойлер", "Ванная", "on"),
        Dev("sensor.zal_temperature", "Зал Температура", "Гостиная", "23.1",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.zal_humidity", "Зал Влажность", "Гостиная", "41",
            (("device_class", "humidity"), ("unit_of_measurement", "%"))),
        Dev("sensor.spalnia_temperature", "Спальня Температура", "Спальня", "21.4",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.spalnia_humidity", "Спальня Влажность", "Спальня", "47",
            (("device_class", "humidity"), ("unit_of_measurement", "%"))),
        Dev("sensor.kukhnia_temperature", "Кухня Температура", "Кухня", "24.0",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.nas702ac4_system_temperature", "NAS702AC4 Температура системы", "Кухня", "48",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("weather.home", "Forecast Home", None, "cloudy", (("temperature", 3.0),)),
    ],
    rooms=[
        Room("Гостиная", ("в зале", "в гостиной"), ("зал", "гостиная"),
             ("light.svet_zal",), ("light.svet_zal_nightlight", "light.svet_zal_ambilight"),
             "sensor.zal_temperature", "sensor.zal_humidity"),
        Room("Кухня", ("на кухне",), ("кухня",), ("light.svet_kukhnia",),
             ("light.svet_kukhnia_nightlight",), "sensor.kukhnia_temperature"),
        Room("Спальня", ("в спальне",), ("спальня",), ("light.svet_spalnia",), (),
             "sensor.spalnia_temperature", "sensor.spalnia_humidity"),
        Room("Туалет", ("в туалете",), ("туалет",), ("light.tualet_1", "light.tualet_2"),
             ("light.svet_tualet_nightlight",)),
        Room("Ванная", ("в ванной",), ("ванная",), ("light.svet_vanna",), ("light.svet_vanna_nightlight",)),
    ],
    things=[
        Thing(("light.svet_zal_nightlight",), "light", ("ночник в зале", "ночник в гостиной"),
              ("ночник в зале",), "Гостиная"),
        Thing(("light.svet_kukhnia_nightlight",), "light", ("ночник на кухне",), ("ночник на кухне",), "Кухня"),
        Thing(("light.svet_vanna_nightlight",), "light", ("ночник в ванной",), ("ночник в ванной",), "Ванная"),
        Thing(("light.svet_tualet_nightlight",), "light", ("ночник в туалете",), ("ночник в туалете",), "Туалет"),
        Thing(("light.svet_zal_ambilight",), "light", ("амбилайт", "ambilight"), ("амбилайт",), "Гостиная"),
        Thing(("light.zal_2",), "light", ("увлажнитель", "увлажнитель в зале"), ("увлажнитель",), "Гостиная"),
        Thing(("media_player.televizor",), "media", ("телевизор", "телик", "телевизор в зале"),
              ("телевизор",), "Гостиная"),
        Thing(("switch.boiler",), "switch", ("бойлер", "водонагреватель"), ("бойлер",), "Ванная"),
        Thing(("vacuum.x20",), "vacuum", ("пылесос", "робот пылесос", "уборку"), ("пылесос",), "Гостиная"),
        Thing(("script.google_zal_24",), "script", ("москва 24", "москву 24", "москва 24 в зале",
                                                     "канал москва 24"), (), "Гостиная"),
    ],
)


BIG = House(
    key="big",
    area_aliases={"зал": "Гостиная"},
    devices=[
        _l("light.gostinaia_liustra", "Люстра", "Гостиная"),
        _l("light.gostinaia_torsher", "Торшер", "Гостиная"),
        _l("light.gostinaia_lenta", "Лента гостиная", "Гостиная"),
        _l("light.kukhnia_svet", "Свет на кухне", "Кухня"),
        _l("light.kukhnia_podsvetka", "Подсветка рабочей зоны", "Кухня"),
        _l("light.spalnia_liustra", "Люстра спальня", "Спальня"),
        _l("light.spalnia_bra", "Бра", "Спальня"),
        _l("light.spalnia_nightlight", "Ночник спальня", "Спальня"),
        _l("light.detskaia_svet", "Свет детская", "Детская"),
        _l("light.detskaia_nightlight", "Ночник детская", "Детская"),
        _l("light.kabinet_svet", "Свет кабинет", "Кабинет"),
        _l("light.kabinet_lampa", "Настольная лампа", "Кабинет"),
        _l("light.koridor_svet", "Свет коридор", "Коридор"),
        _l("light.koridor_svet_2", "Свет коридор 2", "Коридор"),
        _l("light.vannaia_svet", "Свет ванная", "Ванная"),
        _l("light.vannaia_zerkalo", "Подсветка зеркала", "Ванная"),
        _l("light.balkon_svet", "Свет балкон", "Балкон"),
        Dev("switch.kukhnia_chainik", "Чайник", "Кухня", "off"),
        Dev("switch.detskaia_girlianda", "Гирлянда", "Детская", "off"),
        Dev("switch.kabinet_kompiuter", "Компьютер", "Кабинет", "on"),
        Dev("switch.vannaia_teplyi_pol", "Тёплый пол", "Ванная", "off"),
        Dev("fan.kukhnia_vytiazhka", "Вытяжка", "Кухня", "off", (("percentage", 0),)),
        Dev("fan.vannaia_ventiliator", "Вентилятор ванная", "Ванная", "off", (("percentage", 0),)),
        Dev("humidifier.spalnia", "Увлажнитель спальня", "Спальня", "on", (("humidity", 45),)),
        Dev("climate.gostinaia", "Кондиционер гостиная", "Гостиная", "cool",
            (("temperature", 23.0), ("hvac_modes", ["off", "cool", "heat", "auto", "dry", "fan_only"]))),
        Dev("climate.spalnia", "Кондиционер спальня", "Спальня", "off",
            (("temperature", 22.0), ("hvac_modes", ["off", "cool", "heat", "auto", "dry", "fan_only"]))),
        Dev("cover.gostinaia_shtory", "Шторы гостиная", "Гостиная", "open", (("current_position", 100),)),
        Dev("cover.spalnia_shtory", "Шторы спальня", "Спальня", "closed", (("current_position", 0),)),
        Dev("lock.vkhodnaia_dver", "Входная дверь", "Коридор", "locked"),
        Dev("media_player.gostinaia_tv", "Телевизор", "Гостиная", "playing",
            (("volume_level", 0.3), ("is_volume_muted", False))),
        Dev("media_player.kukhnia_kolonka", "Колонка кухня", "Кухня", "idle",
            (("volume_level", 0.5), ("is_volume_muted", False))),
        Dev("media_player.spalnia_kolonka", "Колонка спальня", "Спальня", "idle",
            (("volume_level", 0.5), ("is_volume_muted", False))),
        Dev("vacuum.robot", "Робот-пылесос", "Гостиная", "docked"),
        Dev("scene.kino", "Кино", None, "unknown"),
        Dev("scene.spokoinoi_nochi", "Спокойной ночи", None, "unknown"),
        Dev("script.dobroe_utro", "Доброе утро", None, "off"),
        Dev("sensor.gostinaia_temperature", "Гостиная Температура", "Гостиная", "22.8",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.spalnia_temperature", "Спальня Температура", "Спальня", "21.0",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.spalnia_humidity", "Спальня Влажность", "Спальня", "44",
            (("device_class", "humidity"), ("unit_of_measurement", "%"))),
        Dev("sensor.detskaia_temperature", "Детская Температура", "Детская", "22.2",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.detskaia_humidity", "Детская Влажность", "Детская", "50",
            (("device_class", "humidity"), ("unit_of_measurement", "%"))),
        Dev("sensor.kukhnia_temperature", "Кухня Температура", "Кухня", "24.5",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.kabinet_co2", "Кабинет CO2", "Кабинет", "720",
            (("device_class", "carbon_dioxide"), ("unit_of_measurement", "ppm"))),
        Dev("sensor.balkon_temperature", "Балкон Температура", "Балкон", "4.0",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("weather.home", "Forecast Home", None, "cloudy", (("temperature", 3.0),)),
    ],
    rooms=[
        Room("Гостиная", ("в гостиной", "в зале"), ("гостиная", "зал"),
             ("light.gostinaia_liustra", "light.gostinaia_torsher"), ("light.gostinaia_lenta",),
             "sensor.gostinaia_temperature"),
        Room("Кухня", ("на кухне",), ("кухня",), ("light.kukhnia_svet",), ("light.kukhnia_podsvetka",),
             "sensor.kukhnia_temperature"),
        Room("Спальня", ("в спальне",), ("спальня",), ("light.spalnia_liustra", "light.spalnia_bra"),
             ("light.spalnia_nightlight",), "sensor.spalnia_temperature", "sensor.spalnia_humidity"),
        Room("Детская", ("в детской",), ("детская",), ("light.detskaia_svet",), ("light.detskaia_nightlight",),
             "sensor.detskaia_temperature", "sensor.detskaia_humidity"),
        Room("Кабинет", ("в кабинете",), ("кабинет",), ("light.kabinet_svet", "light.kabinet_lampa")),
        Room("Коридор", ("в коридоре",), ("коридор",), ("light.koridor_svet", "light.koridor_svet_2")),
        Room("Ванная", ("в ванной",), ("ванная",), ("light.vannaia_svet",), ("light.vannaia_zerkalo",)),
        Room("Балкон", ("на балконе",), ("балкон",), ("light.balkon_svet",), (), "sensor.balkon_temperature"),
    ],
    things=[
        Thing(("light.gostinaia_liustra",), "light", ("люстру", "люстру в гостиной", "люстру в зале"),
              ("люстра в гостиной",), "Гостиная"),
        Thing(("light.gostinaia_torsher",), "light", ("торшер", "торшер в гостиной"), ("торшер",), "Гостиная"),
        Thing(("light.gostinaia_lenta",), "light", ("ленту в гостиной", "ленту в зале", "подсветку в гостиной"),
              ("лента в гостиной",), "Гостиная"),
        Thing(("light.kukhnia_podsvetka",), "light", ("подсветку на кухне", "подсветку рабочей зоны"),
              ("подсветка на кухне",), "Кухня"),
        Thing(("light.spalnia_liustra",), "light", ("люстру в спальне",), ("люстра в спальне",), "Спальня"),
        Thing(("light.spalnia_bra",), "light", ("бра", "бра в спальне"), ("бра",), "Спальня"),
        Thing(("light.spalnia_nightlight",), "light", ("ночник в спальне",), ("ночник в спальне",), "Спальня"),
        Thing(("light.detskaia_nightlight",), "light", ("ночник в детской",), ("ночник в детской",), "Детская"),
        Thing(("light.kabinet_lampa",), "light", ("настольную лампу", "настольную лампу в кабинете"),
              ("настольная лампа",), "Кабинет"),
        Thing(("light.koridor_svet_2",), "light", ("второй свет в коридоре",), (), "Коридор"),
        Thing(("light.vannaia_zerkalo",), "light", ("подсветку зеркала",), ("подсветка зеркала",), "Ванная"),
        Thing(("switch.kukhnia_chainik",), "switch", ("чайник",), ("чайник",), "Кухня"),
        Thing(("switch.detskaia_girlianda",), "switch", ("гирлянду",), ("гирлянда",), "Детская"),
        Thing(("switch.kabinet_kompiuter",), "switch", ("компьютер",), ("компьютер",), "Кабинет"),
        Thing(("switch.vannaia_teplyi_pol",), "switch", ("тёплый пол", "теплый пол"), ("тёплый пол",), "Ванная"),
        Thing(("fan.kukhnia_vytiazhka",), "fan", ("вытяжку",), ("вытяжка",), "Кухня"),
        Thing(("fan.vannaia_ventiliator",), "fan", ("вентилятор", "вентилятор в ванной"), ("вентилятор",), "Ванная"),
        Thing(("humidifier.spalnia",), "humidifier", ("увлажнитель",), ("увлажнитель",), "Спальня"),
        Thing(("climate.gostinaia",), "climate", ("кондиционер в гостиной", "кондиционер в зале"),
              ("кондиционер в гостиной",), "Гостиная"),
        Thing(("climate.spalnia",), "climate", ("кондиционер в спальне",), ("кондиционер в спальне",), "Спальня"),
        Thing(("cover.gostinaia_shtory",), "cover", ("шторы в гостиной", "шторы в зале"), (), "Гостиная"),
        Thing(("cover.spalnia_shtory",), "cover", ("шторы в спальне",), (), "Спальня"),
        Thing(("lock.vkhodnaia_dver",), "lock", ("входную дверь",), ("входная дверь",), "Коридор"),
        Thing(("media_player.gostinaia_tv",), "media", ("телевизор", "телик"), ("телевизор",), "Гостиная"),
        Thing(("media_player.kukhnia_kolonka",), "media", ("колонку на кухне",), ("колонка на кухне",), "Кухня"),
        Thing(("media_player.spalnia_kolonka",), "media", ("колонку в спальне",), ("колонка в спальне",), "Спальня"),
        Thing(("vacuum.robot",), "vacuum", ("пылесос", "робот пылесос", "уборку"), ("пылесос",), "Гостиная"),
        Thing(("scene.kino",), "scene", ("сцену кино", "режим кино"), (), None),
        Thing(("scene.spokoinoi_nochi",), "scene", ("сцену спокойной ночи",), (), None),
        Thing(("script.dobroe_utro",), "script", ("сценарий доброе утро",), (), None),
    ],
)


# Отложенный дом: на нём правила не настраивались, он проверяет, что 1 этап
# не выучил наизусть два дома выше. Имена как после импорта из Яндекса, Tuya и
# Aqara: латинские id, «Споты», «Потолок», английское «Samsung TV», комнаты
# «Прихожая» и «Санузел», ночник без имени комнаты.
FLAT = House(
    key="flat",
    devices=[
        _l("light.living_ceiling", "Люстра гостиная", "Гостиная"),
        _l("light.living_floor", "Торшер", "Гостиная"),
        _l("light.living_strip", "Лента ТВ", "Гостиная"),
        _l("light.kitchen_spots", "Споты кухня", "Кухня"),
        _l("light.kitchen_under", "Подсветка столешницы", "Кухня"),
        _l("light.bedroom_ceiling", "Потолок спальня", "Спальня"),
        _l("light.bedroom_bed", "Подсветка кровати", "Спальня"),
        _l("light.hall", "Светильник прихожая", "Прихожая"),
        _l("light.bath", "Свет санузел", "Санузел"),
        _l("light.kids_lamp", "Лампа детская", "Детская"),
        _l("light.kids_night", "Ночник", "Детская"),
        Dev("switch.heater", "Обогреватель", "Спальня", "off"),
        Dev("switch.coffee", "Кофемашина", "Кухня", "off"),
        Dev("switch.bath_floor", "Тёплый пол", "Санузел", "off"),
        Dev("media_player.samsung_tv", "Samsung TV", "Гостиная", "playing",
            (("volume_level", 0.2), ("is_volume_muted", False))),
        Dev("media_player.yandex_station", "Яндекс Станция", "Кухня", "idle",
            (("volume_level", 0.4), ("is_volume_muted", False))),
        Dev("climate.ac", "Кондиционер", "Гостиная", "off",
            (("temperature", 24.0), ("hvac_modes", ["off", "cool", "heat", "auto", "dry"]))),
        Dev("cover.bedroom_blind", "Рулонная штора", "Спальня", "open", (("current_position", 100),)),
        Dev("vacuum.roborock", "Roborock S7", "Гостиная", "docked"),
        Dev("scene.vecher", "Вечер", None, "unknown"),
        Dev("sensor.living_temperature", "Температура гостиная", "Гостиная", "23.5",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.bedroom_temperature", "Температура спальня", "Спальня", "20.9",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.bedroom_humidity", "Влажность спальня", "Спальня", "38",
            (("device_class", "humidity"), ("unit_of_measurement", "%"))),
    ],
    rooms=[
        Room("Гостиная", ("в гостиной",), ("гостиная",), ("light.living_ceiling", "light.living_floor"),
             ("light.living_strip",), "sensor.living_temperature"),
        Room("Кухня", ("на кухне",), ("кухня",), ("light.kitchen_spots",), ("light.kitchen_under",)),
        Room("Спальня", ("в спальне",), ("спальня",), ("light.bedroom_ceiling",), ("light.bedroom_bed",),
             "sensor.bedroom_temperature", "sensor.bedroom_humidity"),
        Room("Прихожая", ("в прихожей",), ("прихожая",), ("light.hall",)),
        Room("Санузел", ("в санузле",), ("санузел",), ("light.bath",)),
        Room("Детская", ("в детской",), ("детская",), ("light.kids_lamp",), ("light.kids_night",)),
    ],
    things=[
        Thing(("light.living_floor",), "light", ("торшер",), ("торшер",), "Гостиная"),
        Thing(("light.living_strip",), "light", ("ленту", "ленту в гостиной"), ("лента",), "Гостиная"),
        Thing(("light.kitchen_under",), "light", ("подсветку столешницы", "подсветку на кухне"),
              ("подсветка на кухне",), "Кухня"),
        Thing(("light.bedroom_bed",), "light", ("подсветку кровати",), ("подсветка кровати",), "Спальня"),
        Thing(("light.kids_night",), "light", ("ночник", "ночник в детской"), ("ночник",), "Детская"),
        Thing(("switch.heater",), "switch", ("обогреватель",), ("обогреватель",), "Спальня"),
        Thing(("switch.coffee",), "switch", ("кофемашину",), ("кофемашина",), "Кухня"),
        Thing(("switch.bath_floor",), "switch", ("тёплый пол", "теплый пол"), ("тёплый пол",), "Санузел"),
        Thing(("media_player.samsung_tv",), "media", ("телевизор", "телик"), ("телевизор",), "Гостиная"),
        Thing(("media_player.yandex_station",), "media", ("станцию", "яндекс станцию"), ("станция",), "Кухня"),
        Thing(("climate.ac",), "climate", ("кондиционер",), ("кондиционер",), "Гостиная"),
        Thing(("cover.bedroom_blind",), "cover", ("штору в спальне", "рулонную штору"), (), "Спальня"),
        Thing(("vacuum.roborock",), "vacuum", ("пылесос", "робот пылесос", "уборку"), ("пылесос",), "Гостиная"),
        Thing(("scene.vecher",), "scene", ("сцену вечер", "режим вечер"), (), None),
    ],
)


# Второй отложенный дом: загородный, с террасой, гаражом и котельной, комнаты
# названы по-разному («Кабинет», «Гардеробная»), свет зовут «Освещение …», «Бра …»,
# на улице фонарь. На нём правила тоже не настраивались.
COTTAGE = House(
    key="cottage",
    devices=[
        _l("light.terrace", "Освещение терраса", "Терраса"),
        _l("light.street_lamp", "Уличный фонарь", "Терраса"),
        _l("light.garage", "Освещение гараж", "Гараж"),
        _l("light.boiler_room", "Свет котельная", "Котельная"),
        _l("light.study_main", "Освещение кабинет", "Кабинет"),
        _l("light.study_desk", "Лампа на столе", "Кабинет"),
        _l("light.wardrobe", "Свет гардеробная", "Гардеробная"),
        _l("light.living_main", "Люстра зал", "Зал"),
        _l("light.living_wall", "Бра зал", "Зал"),
        _l("light.living_tv_strip", "Подсветка телевизора", "Зал"),
        _l("light.bedroom_main", "Освещение спальня", "Спальня"),
        _l("light.bedroom_night", "Ночник спальня", "Спальня"),
        Dev("switch.garage_gate", "Розетка гараж", "Гараж", "off"),
        Dev("switch.boiler", "Котёл", "Котельная", "on"),
        Dev("switch.pump", "Насос", "Котельная", "off"),
        Dev("switch.sauna", "Сауна", "Терраса", "off"),
        Dev("fan.bathroom", "Вытяжка", "Спальня", "off", (("percentage", 0),)),
        Dev("media_player.living_tv", "LG TV", "Зал", "off", (("volume_level", 0.25), ("is_volume_muted", False))),
        Dev("media_player.study_speaker", "Колонка кабинет", "Кабинет", "idle",
            (("volume_level", 0.3), ("is_volume_muted", False))),
        Dev("climate.living", "Кондиционер зал", "Зал", "off",
            (("temperature", 23.0), ("hvac_modes", ["off", "cool", "heat"]))),
        Dev("cover.garage_door", "Ворота гараж", "Гараж", "closed", (("current_position", 0),)),
        Dev("cover.living_curtains", "Шторы зал", "Зал", "open", (("current_position", 100),)),
        Dev("lock.front", "Замок входная дверь", "Терраса", "locked"),
        Dev("scene.night", "Ночной режим", None, "unknown"),
        Dev("sensor.street_temperature", "Температура улица", "Терраса", "-3.0",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
        Dev("sensor.living_temperature", "Температура зал", "Зал", "22.0",
            (("device_class", "temperature"), ("unit_of_measurement", "°C"))),
    ],
    rooms=[
        Room("Терраса", ("на террасе",), ("терраса",), ("light.terrace", "light.street_lamp")),
        Room("Гараж", ("в гараже",), ("гараж",), ("light.garage",)),
        Room("Котельная", ("в котельной",), ("котельная",), ("light.boiler_room",)),
        Room("Кабинет", ("в кабинете",), ("кабинет",), ("light.study_main", "light.study_desk")),
        Room("Гардеробная", ("в гардеробной",), ("гардеробная",), ("light.wardrobe",)),
        Room("Зал", ("в зале",), ("зал",), ("light.living_main", "light.living_wall"),
             ("light.living_tv_strip",), "sensor.living_temperature"),
        Room("Спальня", ("в спальне",), ("спальня",), ("light.bedroom_main",), ("light.bedroom_night",)),
    ],
    things=[
        Thing(("light.street_lamp",), "light", ("фонарь", "уличный фонарь"), ("фонарь",), "Терраса"),
        Thing(("light.study_desk",), "light", ("лампу на столе", "настольную лампу"), (), "Кабинет"),
        Thing(("light.living_wall",), "light", ("бра", "бра в зале"), ("бра",), "Зал"),
        Thing(("light.living_tv_strip",), "light", ("подсветку телевизора", "подсветку в зале"),
              ("подсветка телевизора",), "Зал"),
        Thing(("light.bedroom_night",), "light", ("ночник",), ("ночник",), "Спальня"),
        Thing(("switch.boiler",), "switch", ("котёл", "котел"), ("котёл",), "Котельная"),
        Thing(("switch.pump",), "switch", ("насос",), ("насос",), "Котельная"),
        Thing(("switch.sauna",), "switch", ("сауну",), ("сауна",), "Терраса"),
        Thing(("fan.bathroom",), "fan", ("вытяжку",), ("вытяжка",), "Спальня"),
        Thing(("media_player.living_tv",), "media", ("телевизор", "телик"), ("телевизор",), "Зал"),
        Thing(("media_player.study_speaker",), "media", ("колонку", "колонку в кабинете"), ("колонка",), "Кабинет"),
        Thing(("climate.living",), "climate", ("кондиционер",), ("кондиционер",), "Зал"),
        Thing(("cover.garage_door",), "cover", ("ворота", "ворота гаража"), (), "Гараж"),
        Thing(("cover.living_curtains",), "cover", ("шторы", "шторы в зале"), (), "Зал"),
        Thing(("lock.front",), "lock", ("входную дверь",), ("входная дверь",), "Терраса"),
        Thing(("scene.night",), "scene", ("ночной режим",), (), None),
    ],
)

HOUSES = {house.key: house for house in (ILYA, BIG, FLAT, COTTAGE)}
