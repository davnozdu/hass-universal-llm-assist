#!/usr/bin/env python3
"""Обучающие данные для локальной модели (FunctionGemma 270M), формат промпта v5.

Генерирует случайные дома (5–55 сущностей) со всеми типами домашних приборов:
свет, ленты, ночники, розетки, чайники, обогреватели, вентиляторы, вытяжки,
очистители, увлажнители, кондиционеры, термостаты, тёплый пол, бойлеры, шторы,
жалюзи, ворота, гараж, краны, замки, пылесосы, телевизоры, колонки, приставки,
кнопки, сирены, режимы (input_boolean), сценарии, сцены, датчики.

Имена нарочно грязные, как в живом доме: бренды и модели, английский, транслит,
дубли из двух интеграций, служебные переключатели и кнопки. Фразы — с ошибками
распознавания речи (заглавная буква и точка, «ключи» вместо «включи», «цвет»
вместо «свет»), словами-паразитами и разным порядком слов. Есть отрицательные
примеры: «не включай», «кроме кухни», «в 7 часов», вопросы не про дом — на них
модель отвечает «Не команда.».

Промпт строит `model_prompt.build` — та же функция, что в интеграции.

Запуск:
  python3 tools/gen_intent_data.py --out data/ --train 70000 --eval 1500
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "custom_components/universal_llm_assist"
_spec = importlib.util.spec_from_file_location("model_prompt", ROOT / "model_prompt.py")
mp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mp)


@dataclass
class Ent:
    entity_id: str
    name: str
    area: str | None
    domain: str
    details: str = ""
    kind: str = ""  # ключ типа из DEVICES
    room: "Room | None" = None  # комната, к которой прибор относится по смыслу
    index: int = 1  # 1 — основной, 2 — «второй» такой же в комнате
    junk: bool = False
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------- комнаты
@dataclass(frozen=True)
class Room:
    name: str  # как в реестре HA
    loc: tuple[str, ...]  # «в зале», «на кухне»
    slug: str
    en: str
    alias: tuple[str, ...] = ()  # синонимы зоны: («зал»,) у «Гостиная»
    alias_loc: tuple[str, ...] = ()


ROOMS_TRAIN = [
    Room("Гостиная", ("в гостиной",), "gostinaia", "Living Room", ("зал",), ("в зале",)),
    Room("Зал", ("в зале",), "zal", "Living Room"),
    Room("Спальня", ("в спальне",), "spalnia", "Bedroom"),
    Room("Кухня", ("на кухне", "в кухне"), "kukhnia", "Kitchen"),
    Room("Коридор", ("в коридоре",), "koridor", "Hallway"),
    Room("Прихожая", ("в прихожей",), "prikhozhaia", "Entrance"),
    Room("Ванная", ("в ванной", "в ванне"), "vanna", "Bathroom"),
    Room("Туалет", ("в туалете",), "tualet", "Toilet"),
    Room("Санузел", ("в санузле",), "sanuzel", "WC"),
    Room("Детская", ("в детской",), "detskaia", "Kids Room"),
    Room("Кабинет", ("в кабинете",), "kabinet", "Office"),
    Room("Балкон", ("на балконе",), "balkon", "Balcony"),
    Room("Лоджия", ("на лоджии",), "lodzhiia", "Loggia"),
    Room("Гараж", ("в гараже",), "garazh", "Garage"),
    Room("Двор", ("во дворе",), "dvor", "Yard"),
    Room("Сад", ("в саду",), "sad", "Garden"),
    Room("Терраса", ("на террасе",), "terrasa", "Terrace"),
    Room("Веранда", ("на веранде",), "veranda", "Porch"),
    Room("Подвал", ("в подвале",), "podval", "Basement"),
    Room("Чердак", ("на чердаке",), "cherdak", "Attic"),
    Room("Столовая", ("в столовой",), "stolovaia", "Dining Room"),
    Room("Гардеробная", ("в гардеробной",), "garderobnaia", "Wardrobe"),
    Room("Котельная", ("в котельной",), "kotelnaia", "Boiler Room"),
    Room("Мастерская", ("в мастерской",), "masterskaia", "Workshop"),
    Room("Улица", ("на улице",), "ulitsa", "Outdoor"),
    Room("Крыльцо", ("на крыльце",), "krylco", "Porch"),
    Room("Вторая спальня", ("во второй спальне",), "spalnia_2", "Bedroom 2"),
    Room("Комната Маши", ("в комнате маши", "у маши"), "komnata_mashi", "Masha Room"),
    Room("Гостевая", ("в гостевой",), "gostevaia", "Guest Room"),
    Room("Холл", ("в холле",), "kholl", "Hall"),
]
# Комнаты, которых в обучении нет: на них проверяем обобщение.
ROOMS_EVAL = [
    Room("Мансарда", ("в мансарде",), "mansarda", "Loft"),
    Room("Кладовка", ("в кладовке",), "kladovka", "Storage"),
    Room("Игровая", ("в игровой",), "igrovaia", "Playroom"),
    Room("Библиотека", ("в библиотеке",), "biblioteka", "Library"),
    Room("Баня", ("в бане",), "bania", "Sauna"),
    Room("Постирочная", ("в постирочной",), "postirochnaia", "Laundry"),
    Room("Комната Пети", ("в комнате пети", "у пети"), "komnata_peti", "Petya Room"),
    Room("Спортзал", ("в спортзале",), "sportzal", "Gym"),
]


# --------------------------------------------------------------------- приборы
@dataclass(frozen=True)
class Kind:
    key: str
    domain: str
    nom: tuple[str, ...]  # как пишут в имени: «Свет», «Ночник»
    acc: tuple[str, ...]  # как говорят в команде: «свет», «люстру»
    gender: str  # m/f/n/p — для «второй/вторую/второе/вторые»
    slug: tuple[str, ...]
    brands: tuple[str, ...] = ()
    en: str = ""
    caps: tuple[str, ...] = ("onoff",)
    rooms: str = "in"  # in / out / any / none (прибор без комнаты)
    status: tuple[str, ...] = ()  # как спросить про состояние: «горит ли {nom}»
    on: tuple[str, ...] = ()  # «на телевизоре», «на колонке» — для медиа-команд


LIGHT_STATUS = ("горит ли {nom}", "{nom} горит", "включен ли {nom}")
DEVICES: list[Kind] = [
    # --- свет
    Kind("ceiling", "light", ("Свет", "Люстра", "Потолочный свет", "Основной свет", "Лампа"),
         ("свет", "люстру", "лампу", "верхний свет", "освещение", "основной свет"), "m",
         ("svet", "light", "ceiling", "lamp", "liustra"),
         ("Yeelight Ceiling3 0x{hex}", "Yeelight Ceiling20 0x{hex}", "Philips Hue White A60", "Aqara Ceiling Light T1",
          "Xiaomi Mi LED Ceiling", "Tuya Smart Bulb {n}", "IKEA TRADFRI bulb E27", "Lamp {n}"),
         "Light", ("onoff", "bright", "color", "temp_white"), "in", LIGHT_STATUS),
    Kind("nightlight", "light", ("Ночник",), ("ночник", "ночную подсветку"), "m", ("nightlight", "nochnik"),
         ("Yeelight Ceiling3 0x{hex} Nightlight",), "Nightlight", ("onoff", "bright"), "in", LIGHT_STATUS),
    Kind("strip", "light", ("Лента", "Светодиодная лента", "LED лента", "Подсветка"),
         ("ленту", "светодиодную ленту", "подсветку", "led ленту"), "f", ("lenta", "led_strip", "strip"),
         ("Magic Home ZJ RGBW {Slug}", "Govee H6046", "lenta{n} Light", "Lenta{n} Light", "WLED {n}",
          "Gledopto GL-C-008P"), "LED Strip", ("onoff", "bright", "color"), "in", LIGHT_STATUS),
    Kind("floor", "light", ("Торшер",), ("торшер",), "m", ("torsher", "floor_lamp"), ("IKEA Floor Lamp",),
         "Floor Lamp", ("onoff", "bright", "temp_white"), "in", LIGHT_STATUS),
    Kind("sconce", "light", ("Бра",), ("бра",), "n", ("bra", "sconce"), (), "Sconce", ("onoff", "bright"), "in",
         LIGHT_STATUS),
    Kind("desk", "light", ("Настольная лампа",), ("настольную лампу",), "f", ("desk_lamp", "nastolnaia_lampa"),
         ("Xiaomi Mi Desk Lamp 1S",), "Desk Lamp", ("onoff", "bright", "temp_white"), "in", LIGHT_STATUS),
    Kind("tvbars", "light", ("Подсветка телевизора", "ТВ подсветка"), ("подсветку телевизора", "подсветку тв"), "f",
         ("tv_backlight", "tv_light_bars"), ("TV Light Bars", "Philips Hue Play"), "TV Backlight",
         ("onoff", "bright", "color"), "in", LIGHT_STATUS),
    Kind("garland", "light", ("Гирлянда",), ("гирлянду", "ёлку"), "f", ("girlianda", "garland"), (), "Garland",
         ("onoff",), "in", LIGHT_STATUS),
    Kind("mirror", "light", ("Подсветка зеркала",), ("подсветку зеркала", "свет у зеркала"), "f",
         ("mirror_light",), (), "Mirror Light", ("onoff",), "in", LIGHT_STATUS),
    Kind("outdoor_light", "light", ("Фонарь", "Уличный свет", "Прожектор"), ("фонарь", "уличный свет", "прожектор"),
         "m", ("fonar", "outdoor_light", "floodlight"), ("Shelly 1 {hex}",), "Outdoor Light", ("onoff",), "out",
         LIGHT_STATUS),
    # --- розетки и бытовая техника на реле
    Kind("plug", "switch", ("Розетка",), ("розетку",), "f", ("rozetka", "plug", "outlet"),
         ("Sonoff S26 {n}", "My Sonoff S26 Rozetka{n} Outlet", "Xiaomi Smart Plug {n}", "Tuya Plug {n}",
          "Shelly Plug S"), "Plug", ("onoff", "power"), "in", ("включена ли {nom}",)),
    Kind("kettle", "switch", ("Чайник",), ("чайник",), "m", ("chainik", "kettle"),
         ("Xiaomi Smart Kettle 2", "Redmond SkyKettle"), "Kettle", ("onoff",), "in", ("включен ли {nom}",)),
    Kind("heater", "switch", ("Обогреватель",), ("обогреватель", "обогрев"), "m", ("obogrevatel", "heater"),
         ("Electrolux Heater",), "Heater", ("onoff",), "in", ("работает ли {nom}",)),
    Kind("towel", "switch", ("Полотенцесушитель",), ("полотенцесушитель",), "m", ("polotentsesushitel", "towel_dryer"),
         (), "Towel Dryer", ("onoff",), "in", ("включен ли {nom}",)),
    Kind("coffee", "switch", ("Кофеварка", "Кофемашина"), ("кофеварку", "кофемашину"), "f", ("kofevarka", "coffee"),
         ("DeLonghi Magnifica",), "Coffee Machine", ("onoff",), "in", ("включена ли {nom}",)),
    Kind("washer", "switch", ("Стиральная машина", "Стиралка"), ("стиральную машину", "стиралку"), "f",
         ("stiralka", "washer"), ("LG Washer",), "Washer", ("onoff",), "in", ("работает ли {nom}",)),
    Kind("dishwasher", "switch", ("Посудомойка", "Посудомоечная машина"), ("посудомойку", "посудомоечную машину"), "f",
         ("posudomoika", "dishwasher"), ("Bosch Dishwasher",), "Dishwasher", ("onoff",), "in", ("работает ли {nom}",)),
    Kind("pump", "switch", ("Насос",), ("насос",), "m", ("nasos", "pump"), (), "Pump", ("onoff",), "out", ()),
    Kind("fountain", "switch", ("Фонтан", "Поилка"), ("фонтан", "поилку"), "m", ("fountain",),
         ("Fountain 3,5L Power", "Xiaomi Pet Fountain"), "Fountain", ("onoff",), "in", ()),
    Kind("router", "switch", ("Роутер",), ("роутер", "wi-fi"), "m", ("router",), (), "Router", ("onoff",), "in", ()),
    Kind("printer", "switch", ("3D принтер", "Принтер"), ("принтер",), "m", ("printer",), (), "Printer", ("onoff",),
         "in", ()),
    Kind("aquarium", "switch", ("Аквариум",), ("аквариум", "свет в аквариуме"), "m", ("akvarium", "aquarium"), (),
         "Aquarium", ("onoff",), "in", ()),
    Kind("floorheat_sw", "switch", ("Тёплый пол",), ("тёплый пол", "теплый пол"), "m", ("teplyi_pol", "floor_heating"),
         (), "Floor Heating", ("onoff",), "in", ("включен ли {nom}",)),
    Kind("irrigation_sw", "switch", ("Полив", "Автополив"), ("полив", "автополив"), "m", ("poliv", "irrigation"),
         (), "Irrigation", ("onoff",), "out", ("работает ли {nom}",)),
    # --- вентиляция и воздух
    Kind("fan", "fan", ("Вентилятор",), ("вентилятор",), "m", ("ventiliator", "fan"),
         ("Xiaomi Smart Fan 2", "Dyson Pure Cool", "IKEA {Slug}"), "Fan", ("onoff", "speed"), "in",
         ("работает ли {nom}",)),
    Kind("hood", "fan", ("Вытяжка",), ("вытяжку",), "f", ("vytiazhka", "hood"), ("Elica Hood",), "Hood",
         ("onoff", "speed"), "in", ("работает ли {nom}",)),
    Kind("purifier", "fan", ("Очиститель воздуха", "Очиститель", "Фильтр"), ("очиститель", "очиститель воздуха", "фильтр"),
         "m", ("ochistitel", "purifier", "air_purifier"), ("Xiaomi Air Purifier 4", "IKEA STARKVIND", "ikea {Slug}"),
         "Air Purifier", ("onoff", "speed"), "in", ("работает ли {nom}",)),
    Kind("humidifier", "humidifier", ("Увлажнитель",), ("увлажнитель",), "m", ("uvlazhnitel", "humidifier"),
         ("Xiaomi Humidifier 2 Lite", "Smartmi Evaporative Humidifier", "deerma.humidifier"), "Humidifier",
         ("onoff", "humid"), "in", ("работает ли {nom}",)),
    Kind("dehumidifier", "humidifier", ("Осушитель",), ("осушитель",), "m", ("osushitel", "dehumidifier"), (),
         "Dehumidifier", ("onoff", "humid"), "in", ("работает ли {nom}",)),
    # --- климат
    Kind("ac", "climate", ("Кондиционер", "Сплит"), ("кондиционер", "кондей", "сплит"), "m",
         ("konditsioner", "ac", "split"), ("Midea AC", "Daikin {Slug}", "Gree Split", "Tuya AC {n}"), "AC",
         ("onoff", "climate", "mode"), "in", ("работает ли {nom}",)),
    Kind("thermostat", "climate", ("Термостат", "Отопление", "Батарея"), ("отопление", "термостат", "батарею"), "m",
         ("termostat", "thermostat", "radiator"), ("Tado Smart Thermostat", "Danfoss Ally", "Aqara Thermostat E1"),
         "Thermostat", ("onoff", "climate"), "in", ("включено ли {nom}",)),
    Kind("floorheat", "climate", ("Тёплый пол",), ("тёплый пол", "теплый пол"), "m", ("teplyi_pol", "floor_heating"),
         ("Teplolux MCS 350",), "Floor Heating", ("onoff", "climate"), "in", ("включен ли {nom}",)),
    Kind("boiler", "water_heater", ("Бойлер", "Водонагреватель"), ("бойлер", "водонагреватель"), "m",
         ("boiler", "water_heater"), ("Ariston Velis", "Thermex {n}"), "Water Heater", ("onoff", "climate"), "in",
         ("включен ли {nom}",)),
    # --- проёмы
    Kind("curtains", "cover", ("Шторы", "Занавески", "Карниз"), ("шторы", "занавески"), "p", ("shtory", "curtain"),
         ("Aqara Curtain Driver E1", "Xiaomi Curtain {n}", "Tuya Curtain"), "Curtains", ("cover", "position"), "in",
         ("открыты ли {nom}",)),
    Kind("blinds", "cover", ("Жалюзи", "Рольставни"), ("жалюзи", "рольставни"), "p", ("zhaliuzi", "blinds", "shutter"),
         ("Somfy {Slug}", "Shelly 2.5 {hex}"), "Blinds", ("cover", "position"), "in", ("открыты ли {nom}",)),
    Kind("gate", "cover", ("Ворота", "Откатные ворота"), ("ворота",), "p", ("vorota", "gate"), ("Doorhan {n}",),
         "Gate", ("cover",), "out", ("открыты ли {nom}",)),
    Kind("garage", "cover", ("Гаражные ворота", "Гараж"), ("гараж", "гаражные ворота", "ворота гаража"), "p",
         ("garage_door", "garazh"), ("Meross Garage",), "Garage Door", ("cover",), "none", ("открыт ли {nom}",)),
    Kind("window", "cover", ("Окно", "Мансардное окно"), ("окно", "форточку"), "n", ("okno", "window"),
         ("Velux {n}",), "Window", ("cover",), "in", ("открыто ли {nom}",)),
    Kind("valve", "valve", ("Кран воды", "Вода", "Аквасторож"), ("воду", "кран", "кран воды"), "m",
         ("kran", "water_valve", "akvastorozh"), ("Aquastorozh {n}", "Neptun ProW"), "Water Valve", ("valve",),
         "none", ("открыт ли {nom}",)),
    Kind("valve_garden", "valve", ("Полив газона", "Кран полива"), ("полив", "полив газона"), "m",
         ("poliv", "irrigation_valve"), (), "Irrigation Valve", ("valve",), "out", ()),
    Kind("lock", "lock", ("Замок", "Входная дверь", "Дверной замок"), ("замок", "входную дверь", "дверь"), "m",
         ("zamok", "door_lock", "lock"), ("Aqara Smart Lock U100", "Nuki Smart Lock {n}", "Yale {Slug}"), "Lock",
         ("lock",), "none", ("заперт ли {nom}", "закрыт ли {nom}")),
    Kind("wicket", "lock", ("Калитка",), ("калитку",), "f", ("kalitka", "wicket"), (), "Wicket", ("lock",), "out",
         ("закрыта ли {nom}",)),
    # --- уборка
    Kind("vacuum", "vacuum", ("Пылесос", "Робот-пылесос", "Робот пылесос"), ("пылесос", "робот-пылесос", "робота"),
         "m", ("pylesos", "robot_cleaner", "vacuum"),
         ("Xiaomi Robot Vacuum X20 Max Robot Cleaner", "Roborock S7", "Dreame L10s Ultra", "Roborock Q7 Max",
          "Xiaomi Mi Robot Vacuum-Mop 2", "Ecovacs Deebot T20", "iRobot Roomba i7", "Mijia {Slug} Robot Cleaner"),
         "Vacuum", ("vacuum",), "none", ("что с {nom}", "где {nom}", "убирает ли {nom}")),
    # --- медиа
    Kind("tv", "media_player", ("Телевизор", "ТВ", "Телик"), ("телевизор", "телик", "тв"), "m",
         ("televizor", "tv"), ("SONY XR-65A90J", "Samsung QE55Q80", "LG OLED55C1", "Xiaomi Mi TV P1", "Android TV {n}"),
         "TV", ("onoff", "media", "volume"), "in", ("включен ли {nom}",), ("на телевизоре", "на телике", "на тв")),
    Kind("speaker", "media_player", ("Колонка", "Колонка Google", "Умная колонка"), ("колонку", "музыку", "колонку гугл"),
         "f", ("kolonka", "google_nest", "speaker"),
         ("google nest {slug}", "Google Nest Mini", "Yandex Station Mini", "Sonos One", "Nabu {room} Media Player",
          "Home Assistant Voice {hex}"), "Speaker", ("media", "volume"), "in", ("играет ли {nom}",), ("на колонке", "на колонке гугл")),
    Kind("tvbox", "media_player", ("ТВ-приставка", "Приставка"), ("приставку", "тв-приставку"), "f",
         ("pristavka", "tv_box"), ("ТВ-приставка Mi TV Stick", "Apple TV", "Chromecast {n}", "Nvidia Shield"),
         "TV Box", ("onoff", "media"), "in", (), ("на приставке", "на тв-приставке")),
    Kind("receiver", "media_player", ("Ресивер", "Саундбар"), ("ресивер", "саундбар"), "m", ("receiver", "soundbar"),
         ("Yamaha RX-V685", "Sonos Beam"), "Soundbar", ("onoff", "media", "volume"), "in", (), ("на ресивере", "на саундбаре")),
    Kind("console", "media_player", ("Приставка PlayStation", "PS5"), ("плейстейшн", "пс5"), "f", ("playstation",),
         ("PlayStation 5",), "PlayStation", ("onoff",), "in", ()),
    # --- прочее
    Kind("siren", "siren", ("Сирена", "Сигнализация"), ("сирену", "сигнализацию"), "f", ("sirena", "siren", "alarm"),
         ("Aqara Hub Siren",), "Siren", ("onoff",), "none", ("включена ли {nom}",)),
    Kind("guest_mode", "input_boolean", ("Режим гостей", "Гостевой режим"), ("режим гостей", "гостевой режим"), "m",
         ("rezhim_gostei", "guest_mode"), (), "Guest Mode", ("onoff",), "none", ("включен ли {nom}",)),
    Kind("away_mode", "input_boolean", ("Режим отпуска", "Режим охраны"), ("режим отпуска", "режим охраны", "охрану"),
         "m", ("vacation_mode", "away_mode", "okhrana"), (), "Away Mode", ("onoff",), "none", ("включен ли {nom}",)),
    Kind("night_mode", "input_boolean", ("Ночной режим",), ("ночной режим",), "m", ("night_mode",), (), "Night Mode",
         ("onoff",), "none", ("включен ли {nom}",)),
    Kind("feeder", "button", ("Покормить кота", "Кормушка покормить"), (), "m", ("feeder_feed", "pet_feeder"),
         ("Tesla Smart Pet Feeder Feed",), "Feed", ("press_feed",), "none", ()),
    Kind("open_gate_btn", "button", ("Открыть калитку",), (), "f", ("open_wicket",), (), "Open Wicket",
         ("press_gate",), "none", ()),
]
KINDS = {k.key: k for k in DEVICES}

ORDINAL = {
    "m": ("второй", "первый"), "f": ("вторую", "первую"), "n": ("второе", "первое"), "p": ("вторые", "первые"),
}

# Датчики: тип, имя в реестре, как спрашивают.
SENSORS = {
    "temperature": (("Температура", "Temperature", "Термометр"), "°C",
                    ("какая температура {loc}", "сколько градусов {loc}", "температура {loc}",
                     "какая температура воздуха {loc}", "тепло ли {loc}", "сколько сейчас градусов {loc}")),
    "humidity": (("Влажность", "Humidity"), "%",
                 ("какая влажность {loc}", "влажность {loc}", "сколько влажность {loc}", "сухо ли {loc}",
                  "какая влажность воздуха {loc}")),
    "carbon_dioxide": (("CO2", "Углекислый газ", "Carbon Dioxide"), "ppm",
                       ("сколько co2 {loc}", "какой уровень co2 {loc}", "сколько углекислого газа {loc}",
                        "душно ли {loc}")),
    "illuminance": (("Освещённость", "Illuminance"), "lx", ("какая освещённость {loc}", "насколько светло {loc}")),
    "pm25": (("PM2.5", "Качество воздуха"), "µg/m³", ("какое качество воздуха {loc}", "сколько pm2.5 {loc}")),
}
BINARY = {
    "door": (("Датчик двери", "Дверь", "Door"), ("открыта ли дверь {loc}", "дверь {loc} закрыта", "закрыта ли дверь {loc}")),
    "window": (("Датчик окна", "Окно открыто", "Window"), ("открыто ли окно {loc}", "окно {loc} закрыто")),
    "moisture": (("Датчик протечки", "Протечка", "Leak"), ("есть ли протечка {loc}", "протечка {loc}", "нет ли протечки {loc}")),
    "motion": (("Датчик движения", "Движение", "Motion"), ("есть ли движение {loc}", "кто-то есть {loc}")),
    "smoke": (("Датчик дыма", "Дым", "Smoke"), ("есть ли дым {loc}", "сработал ли датчик дыма {loc}")),
}

# Погода и табло транспорта: на домашнем экране они есть почти у всех.
WEATHER_NAMES = ("Forecast Home", "Forecast Home Assistant", "Погода", "Дом", "OpenWeatherMap", "Яндекс Погода")
WEATHER_ASKS = ("какая погода", "какая погода сейчас", "какая погода на улице", "что с погодой", "будет ли дождь",
                "какая погода завтра", "нужен ли зонт", "холодно на улице", "сколько градусов на улице",
                "какой прогноз погоды", "идёт ли дождь", "погода")
STOPS = ("Libenska", "Ленина", "Центральная", "Школа", "Vysočanská", "Metro", "Парк", "Вокзал")
TRANSPORT = (
    # (тип, как спрашивают)
    ("автобус", ("когда автобус", "когда следующий автобус", "через сколько автобус", "когда придёт автобус",
                 "во сколько автобус", "когда приедет автобус", "скоро ли автобус")),
    ("трамвай", ("когда трамвай", "когда следующий трамвай", "через сколько трамвай", "когда придёт трамвай")),
    ("электричка", ("когда электричка", "во сколько электричка", "когда следующая электричка")),
    ("метро", ("когда поезд метро", "через сколько метро")),
)

JUNK_SWITCH = (
    "Adaptive Lighting: Sleep Mode", "Adaptive Lighting: Adapt Color", "{dev} Sterilization", "{dev} Child Lock",
    "{dev} Mute", "Nabu {room} Wake sound", "{dev} LED Indicator", "{dev} Buzzer", "Пылесос Alarm",
    "Пылесос Physical Control Locked", "{dev} Reset Filter", "Датчик дыма {room} Без звука", "{dev} Power-on behavior",
    "Tesla Smart Pet Feeder Camera Запись видео",
)
JUNK_BUTTON = (
    "{dev} Restart", "{dev} Identify", "Идентификация", "Info", "{dev} Safe Mode Boot", "Reset Brush Life",
    "Reset Filter Life", "Start Mop Wash", "Start Dry", "Back Mop Wash", "Синхронизировать устройства",
    "Добавить в избранное текущую песню", "Сбросить выученные команды",
)
JUNK_SENSOR = ("{dev} Battery", "{dev} Signal", "{dev} Remaining Minutes", "{dev} Filter Life", "{dev} Uptime")
# Кнопки пылесоса — путают модель, но прибор один: vacuum.
VACUUM_BUTTONS = ("Начать уборку", "Пауза", "Продолжить", "Док- станция", "Start Mop", "Start Sweep Mop",
                  "Stop And Gocharge", "Start Only Sweep")

# --------------------------------------------------------------- сценарии/сцены
# (имя в реестре, фразы, что делает)
SCRIPTS = [
    ("Режим кино", ("включи режим кино", "запусти режим кино", "режим кино", "кино"), "свет выкл, телевизор вкл"),
    ("Доброе утро", ("доброе утро", "запусти доброе утро", "включи утренний режим"), "свет вкл, шторы открыть"),
    ("Спокойной ночи", ("спокойной ночи", "я спать", "включи режим сна", "иду спать"), "весь свет выкл"),
    ("Я ушёл", ("я ушёл", "я ухожу", "ухожу из дома", "режим ухода"), "всё выключить, охрана"),
    ("Я дома", ("я дома", "я пришёл", "режим дома"), "свет вкл"),
    ("Проветривание", ("запусти проветривание", "проветри квартиру", "включи проветривание"), "окно открыть"),
    ("Включить музыку", ("включи музыку", "поставь музыку", "запусти музыку"), "колонка: плейлист"),
    ("Выключить музыку", ("выключи музыку", "останови музыку"), "колонка стоп"),
    ("Москва 24 в зале", ("включи москву 24 в зале", "москва 24 в зале", "включи москва 24"), "телевизор: канал"),
    ("Россия 1 в спальне", ("включи россию 1 в спальне", "россия 1 в спальне", "включи первый канал в спальне"),
     "телевизор: канал"),
    ("Выключить плеер в зале", ("выключи плеер в зале", "останови плеер в зале"), "медиа стоп"),
    ("Готовка на пару 15 минут", ("готовка на пару", "запусти готовку на пару", "свари на пару"), "мультиварка"),
    ("Сварить рис", ("свари рис", "запусти варку риса", "start rice cooking"), "мультиварка: рис"),
    ("Камин", ("включи камин", "камин", "зажги камин"), "лента: эффект огня"),
    ("Рассвет", ("запусти рассвет", "включи рассвет", "sunrise"), "свет плавно"),
    ("Выключить ленты", ("выключи ленты", "погаси все ленты"), "ленты выкл"),
    ("Ужин", ("время ужина", "режим ужин", "запусти ужин"), "свет столовая"),
    ("Уборка", ("начни уборку квартиры", "сценарий уборки"), "пылесос старт"),
    ("Полить цветы", ("полей цветы", "полить цветы"), "полив 5 мин"),
    ("Прогреть дом", ("прогрей дом", "включи прогрев дома"), "отопление 23"),
    ("Night Spotify", ("включи ночной спотифай", "ночная музыка"), "spotify"),
    ("Открыть гараж и ворота", ("открой гараж и ворота", "заезжаю домой"), "ворота открыть"),
    ("Вечерний свет", ("вечерний свет", "включи вечерний свет"), "свет 40%"),
    ("Сварить кофе", ("свари кофе", "сделай кофе", "приготовь кофе"), "кофемашина"),
    ("Тревога", ("включи тревогу", "тревога"), "сирена"),
]
# Сценарии пылесоса: если такой есть, команда идёт в сценарий, а не в сам прибор.
VACUUM_SCRIPTS = [
    ("Запуск пылесоса", "start"), ("Запустить пылесос", "start"), ("Уборка квартиры", "start"),
    ("Пропылесосить", "start"), ("Начать уборку", "start"), ("Пылесос старт", "start"),
    ("Пылесос на базу", "return_to_base"), ("Вернуть пылесос", "return_to_base"), ("Остановить уборку", "stop"),
]

SCRIPTS_EVAL = [
    ("Режим чтения", ("включи режим чтения", "режим чтения"), "свет 80%"),
    ("Гости пришли", ("гости пришли", "встречаем гостей"), "свет вкл, музыка"),
    ("Тихий час", ("тихий час", "включи тихий час"), "звук тише"),
    ("Разбудить детей", ("разбуди детей", "подъём в детской"), "свет детская"),
]
SCENES = [
    ("Вечер", ("включи вечер", "сцена вечер", "активируй сцену вечер", "вечер")),
    ("Романтика", ("включи романтику", "сцена романтика", "романтический свет")),
    ("Чтение", ("сцена чтение", "свет для чтения", "включи сцену чтение")),
    ("Яркий свет", ("яркий свет", "сцена яркий свет", "сделай светло")),
    ("Ночь", ("сцена ночь", "ночной свет", "включи сцену ночь")),
    ("Релакс", ("релакс", "сцена релакс", "включи релакс")),
    ("Вечеринка", ("вечеринка", "режим вечеринки", "включи вечеринку")),
    ("Сцена кино", ("сцена кино", "активируй сцену кино")),
    ("Обед", ("сцена обед", "включи обед")),
    ("Работа", ("рабочий свет", "сцена работа")),
]
SCENES_EVAL = [("Медитация", ("медитация", "сцена медитация")), ("Праздник", ("праздник", "сцена праздник"))]

# ------------------------------------------------------------------ словари фраз
ON_LIGHT = ("включи", "зажги", "вруби", "включи-ка", "включите", "сделай свет", "подсвети")
OFF_LIGHT = ("выключи", "погаси", "выруби", "отключи", "потуши", "выключите", "гаси")
ON_DEV = ("включи", "вруби", "запусти", "включите", "активируй")
OFF_DEV = ("выключи", "выруби", "отключи", "останови", "выключите", "отрубай")
TOGGLE = ("переключи", "переверни", "смени состояние")
INF = {"включи": "включить", "выключи": "выключить", "погаси": "погасить", "зажги": "зажечь", "открой": "открыть",
       "закрой": "закрыть", "запусти": "запустить", "останови": "остановить"}
PREFIX = ("", "", "", "", "", "пожалуйста", "слушай", "ну", "давай", "эй", "алиса", "окей", "так", "можешь",
          "будь добр", "а", "короче", "а теперь", "быстро")
SUFFIX = ("", "", "", "", "", "пожалуйста", "плиз", "сейчас", "быстро", "ну", "давай", "спасибо", "срочно")
COLORS = {
    "red": ("красным", "красный"), "green": ("зелёным", "зелёный"), "blue": ("синим", "синий"),
    "white": ("белым", "белый"), "yellow": ("жёлтым", "жёлтый"), "orange": ("оранжевым", "оранжевый"),
    "purple": ("фиолетовым", "фиолетовый"), "cyan": ("голубым", "голубой"), "pink": ("розовым", "розовый"),
}
WHITE = {"warm": ("тёплым", "тёплый"), "neutral": ("нейтральным", "нейтральный", "дневной"),
         "cold": ("холодным", "холодный")}
NON_HOME = (
    "сколько времени", "который час", "расскажи анекдот", "поставь будильник на семь",
    "поставь таймер на десять минут", "напомни купить хлеб", "как дела", "привет", "спасибо", "ты тут",
    "кто ты", "какой сегодня день", "сколько будет два плюс два", "переведи на английский привет",
    "что такое квантовая физика", "найди рецепт борща", "позвони маме", "напиши сообщение жене",
    "какие новости", "курс доллара", "когда закат", "расскажи сказку", "спой песню", "как тебя зовут",
    "ничего", "отмена", "забудь", "стоп", "хватит", "неважно", "я пошутил", "что ты умеешь", "помощь",
    "сколько ехать до работы", "какой курс евро", "добавь молоко в список покупок",
    "запиши к врачу", "открой ютуб на телефоне", "найди мой телефон", "который сейчас час в москве",
    "да", "нет", "угу", "алло", "повтори", "что", "давай поговорим", "мне скучно",
)

NUM_WORDS = {
    1: "один", 2: "два", 3: "три", 4: "четыре", 5: "пять", 6: "шесть", 7: "семь", 8: "восемь", 9: "девять",
    10: "десять", 11: "одиннадцать", 12: "двенадцать", 13: "тринадцать", 14: "четырнадцать", 15: "пятнадцать",
    16: "шестнадцать", 17: "семнадцать", 18: "восемнадцать", 19: "девятнадцать", 20: "двадцать", 30: "тридцать",
    40: "сорок", 50: "пятьдесят", 60: "шестьдесят", 70: "семьдесят", 80: "восемьдесят", 90: "девяносто", 100: "сто",
}


def say_number(rng: random.Random, n: int) -> str:
    if rng.random() < 0.55 or n > 100:
        return str(n)
    if n in NUM_WORDS:
        return NUM_WORDS[n]
    return f"{NUM_WORDS[n - n % 10]} {NUM_WORDS[n % 10]}"


# ------------------------------------------------------------- шум распознавания
ASR_SWAP = {
    "включи": ("ключи", "вкючи", "уключи", "включил", "включить", "в ключи"),
    "выключи": ("выключил", "выкючи", "выключить", "выключ", "выключи-ка"),
    "погаси": ("погоси", "погасил"),
    "свет": ("цвет", "светт", "свят"),
    "лампу": ("лапу", "ампу", "лампы"),
    "в спальне": ("спальни", "в спальня", "в спальни"),
    "в зале": ("в зала", "зал", "в зал"),
    "на кухне": ("кухня", "на кухни"),
    "пылесос": ("пылесос", "пылисос", "пылесоса"),
    "запусти": ("запустил", "запусть"),
    "открой": ("открыл", "аткрой"),
    "закрой": ("закрыл", "закрою"),
}


def asr_noise(rng: random.Random, text: str, level: float) -> str:
    for word, variants in ASR_SWAP.items():
        if word in text and rng.random() < level:
            text = text.replace(word, rng.choice(variants), 1)
    if rng.random() < level * 0.3:
        words = text.split()
        if len(words) > 2:
            i = rng.randrange(len(words))
            w = words[i]
            if len(w) > 4:
                j = rng.randrange(1, len(w) - 1)
                words[i] = w[:j] + w[j + 1:] if rng.random() < 0.5 else w[:j] + w[j] + w[j:]
            text = " ".join(words)
    return text


def surface(rng: random.Random, text: str, noise: float = 0.25) -> str:
    """Как фраза приходит из распознавателя: регистр, точка, ё/е, паразиты."""
    pre, suf = rng.choice(PREFIX), rng.choice(SUFFIX)
    if pre == "можешь":
        text = re.sub(r"^(\S+)", lambda m: INF.get(m.group(1), m.group(1)), text)
    text = " ".join(part for part in (pre, text, suf) if part)
    text = asr_noise(rng, text, noise)
    if rng.random() < 0.6:
        text = text.replace("ё", "е")
    style = rng.random()
    if style < 0.40:  # tinyasr: с заглавной и с точкой
        text = text[:1].upper() + text[1:] + rng.choice((".", ".", ".", "...", "?" if text.startswith(("как", "что", "где", "сколько", "есть", "открыт", "закрыт", "горит", "включ")) else "."))
    elif style < 0.5:
        text = text[:1].upper() + text[1:]
        text = text.replace(" пожалуйста", ", пожалуйста")
    return " ".join(text.split())


# ------------------------------------------------------------------- дом
def rand_hex(rng: random.Random) -> str:
    return "".join(rng.choice("0123456789abcdef") for _ in range(rng.choice((6, 7, 8))))


def translit_slug(text: str) -> str:
    table = str.maketrans({"а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
                           "и": "i", "й": "i", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
                           "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
                           "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "iu", "я": "ia"})
    return re.sub(r"[^a-z0-9]+", "_", text.lower().translate(table)).strip("_") or "x"


class House:
    def __init__(self, rng: random.Random, rooms: list[Room], scripts, scenes, size: int, real_style: bool,
                 max_rooms: int = 8):
        self.rng = rng
        self.ents: list[Ent] = []
        self.ids: set[str] = set()
        self.rooms = rng.sample(rooms, k=min(len(rooms), rng.randint(2, max_rooms)))
        indoor = [k for k in DEVICES if k.rooms == "in"]
        outdoor = [k for k in DEVICES if k.rooms == "out"]
        roomless = [k for k in DEVICES if k.rooms == "none"]
        # Почти в каждом доме — основной свет в комнатах, это самые частые команды.
        outdoor_slugs = {"dvor", "sad", "ulitsa", "terrasa", "veranda", "krylco", "garazh", "balkon", "lodzhiia"}
        inside = [r for r in self.rooms if r.slug not in outdoor_slugs] or self.rooms
        for room in self.rooms:
            if rng.random() < 0.85:
                self.add(KINDS["ceiling"], room, real_style)
        # Частые в жизни приборы — в заметной доле домов, иначе модель их почти не видит.
        for key, share in (("vacuum", 0.5), ("ac", 0.35), ("curtains", 0.35), ("humidifier", 0.3), ("tv", 0.45),
                           ("speaker", 0.4), ("purifier", 0.25), ("strip", 0.4), ("nightlight", 0.35),
                           ("thermostat", 0.2), ("boiler", 0.15), ("lock", 0.2), ("valve", 0.15), ("fan", 0.25),
                           ("kettle", 0.2), ("plug", 0.3), ("blinds", 0.15), ("tvbox", 0.2)):
            if rng.random() < share:
                kind = KINDS[key]
                room = None if kind.rooms == "none" else rng.choice(inside)
                if not any(e.kind == key and e.room == room for e in self.ents):
                    self.add(kind, room, real_style)
        target = size
        guard = 0
        while len([e for e in self.ents if not e.junk]) < target and guard < 400:
            guard += 1
            roll = rng.random()
            if roll < 0.70:
                kind = rng.choice(indoor)
                room = rng.choice(inside)
            elif roll < 0.80:
                kind = rng.choice(outdoor)
                room = next((r for r in self.rooms if r.slug in ("dvor", "sad", "ulitsa", "terrasa", "veranda", "krylco",
                                                                "garazh")), None) or rng.choice(ROOMS_TRAIN[12:18])
                if room not in self.rooms:
                    self.rooms.append(room)
            elif roll < 0.88:
                kind = rng.choice(roomless)
                room = None
            elif roll < 0.92:
                self.add_sensor(rng.choice(self.rooms), rng.choice(list(SENSORS)))
                continue
            elif roll < 0.95:
                self.add_binary(rng.choice(self.rooms), rng.choice(list(BINARY)))
                continue
            else:
                # второй такой же прибор в той же комнате: «второй свет в зале»
                same = [e for e in self.ents if e.kind and e.room and e.index == 1 and not e.junk
                        and e.domain in ("light", "switch", "media_player", "fan")]
                if not same:
                    continue
                base = rng.choice(same)
                self.add(KINDS[base.kind], base.room, real_style, index=2, base=base)
                continue
            if any(e.kind == kind.key and e.room == room for e in self.ents):
                continue
            if room is None and any(e.kind == kind.key for e in self.ents):
                continue
            self.add(kind, room, real_style)
        # погода и транспорт
        if rng.random() < 0.6:
            self.add_raw("weather", rng.choice(WEATHER_NAMES), None, kind="weather")
        if rng.random() < 0.3:
            stop = rng.choice(STOPS)
            for side in rng.sample(("A", "B", ""), k=rng.randint(1, 2)):
                ttype, _ = rng.choice(TRANSPORT)
                label = f"{stop} {side}".strip()
                dep = self.add_raw("sensor", rng.choice((f"{label} Next departure time 1", f"{ttype.title()} {label}",
                                                         f"{label} Следующее отправление")),
                                   None, kind="transport", extra={"type": ttype, "stop": stop, "side": side})
                self.add_raw("sensor", f"{label} Next route name 1", None, junk=True)
        # сценарии и сцены
        for name, phrases, details in rng.sample(scripts, k=rng.randint(0, min(8, len(scripts)))):
            self.add_raw("script", name, None, kind="script", details=details if rng.random() < 0.6 else "",
                         extra={"phrases": phrases})
        for name, phrases in rng.sample(scenes, k=rng.randint(0, min(4, len(scenes)))):
            self.add_raw("scene", name, None, kind="scene", extra={"phrases": phrases})
        # мусор: служебные переключатели, кнопки, датчики
        for _ in range(rng.randint(0, 14)):
            self.add_junk()
        self.aliases: dict[str, str] = {}
        for room in self.rooms:
            for alias in room.alias:
                if rng.random() < 0.7:
                    self.aliases[alias] = room.name

    # -- добавление ---------------------------------------------------------
    def unique_id(self, domain: str, slug: str) -> str:
        base = f"{domain}.{slug}"
        eid, n = base, 2
        while eid in self.ids:
            eid, n = f"{base}_{n}", n + 1
        self.ids.add(eid)
        return eid

    def add_raw(self, domain, name, area, **kw) -> Ent:
        ent = Ent(self.unique_id(domain, translit_slug(name)), name, area, domain, **kw)
        self.ents.append(ent)
        return ent

    def add(self, kind: Kind, room: Room | None, real_style: bool, index: int = 1, base: Ent | None = None) -> Ent:
        rng = self.rng
        nom = rng.choice(kind.nom)
        style = rng.random()
        area = room.name if room is not None and rng.random() < 0.8 else None
        if base is not None:
            name = base.name + rng.choice((" 2", " 2", " второй", " Ambilight", " правый"))
            nom = base.extra.get("nom", nom)
            area = base.area
        elif kind.brands and (style < 0.35 or (real_style and style < 0.5)):
            brand = rng.choice(kind.brands)
            name = brand.format(hex=rand_hex(rng), n=rng.randint(1, 4), Slug=(room.slug if room else "dom").title(),
                                slug=room.slug if room else "dom", room=(room.name.lower() if room else "дом"))
            if room is not None and area is None:
                area = room.name  # без комнаты фирменное имя ничего не говорит
            if room is not None and rng.random() < 0.3:
                name = f"{name} {room.name}"
        elif style < 0.45 and room is not None:
            name = f"{room.en} {kind.en}" if kind.en else f"{nom} {room.name}"
        elif room is not None and style < 0.65:
            name = f"{nom} {rng.choice(room.loc)}"
        elif room is not None and style < 0.8:
            name = f"{room.name} {nom}"
        elif room is not None and style < 0.92:
            name = f"{nom} {room.name.lower()}"
        else:
            name = nom
            if room is not None:
                area = room.name
        slug = rng.choice(kind.slug) + (f"_{room.slug}" if room is not None and rng.random() < 0.7 else "")
        ent = Ent(self.unique_id(kind.domain, slug), name, area, kind.domain, kind=kind.key, room=room,
                  index=index, extra={"nom": nom})
        self.ents.append(ent)
        if kind.key == "vacuum":
            for button in rng.sample(VACUUM_BUTTONS, k=rng.randint(0, len(VACUUM_BUTTONS))):
                self.add_raw("button", button, None, junk=True)
            for _ in range(rng.randint(0, 3)):
                self.add_raw("switch", "Пылесос " + rng.choice(("Alarm", "No Disturb", "Auto Mop Dry", "Child Lock",
                                                                  "Physical Control Locked")), area, junk=True)
            if rng.random() < 0.35:
                taken = set()
                for script_name, action in rng.sample(VACUUM_SCRIPTS, k=rng.randint(1, 2)):
                    if action in taken:
                        continue
                    taken.add(action)
                    self.add_raw("script", script_name, None, kind="vacuum_script", extra={"action": action})
        if kind.key in ("humidifier", "purifier", "dehumidifier") and rng.random() < 0.4:
            # Как в живом доме: у увлажнителя есть подсветка с тем же именем — это не он.
            self.add_raw("light", name + rng.choice(("", "", " Подсветка", " Light")), area, junk=True)
        return ent

    def add_sensor(self, room: Room, kind: str) -> None:
        names, unit, _ = SENSORS[kind]
        label = self.rng.choice(names)
        style = self.rng.random()
        name = f"{room.name} {label}" if style < 0.5 else (f"{label} {self.rng.choice(room.loc)}" if style < 0.8
                                                          else f"Mi Temperature and Humidity Monitor {label}")
        area = room.name if self.rng.random() < 0.75 or style >= 0.8 else None
        if any(e.kind == f"sensor:{kind}" and e.room == room for e in self.ents):
            return
        ent = Ent(self.unique_id("sensor", f"{room.slug}_{kind}"), name, area, "sensor", kind=f"sensor:{kind}", room=room)
        self.ents.append(ent)

    def add_binary(self, room: Room, kind: str) -> None:
        names, _ = BINARY[kind]
        if any(e.kind == f"binary:{kind}" and e.room == room for e in self.ents):
            return
        name = f"{self.rng.choice(names)} {room.name.lower()}"
        ent = Ent(self.unique_id("binary_sensor", f"{room.slug}_{kind}"), name, room.name, "binary_sensor",
                  kind=f"binary:{kind}", room=room)
        self.ents.append(ent)

    def add_junk(self) -> None:
        rng = self.rng
        devs = [e for e in self.ents if e.kind and not e.junk and e.domain not in ("script", "scene")]
        dev = rng.choice(devs).name if devs else "Device"
        room = rng.choice(self.rooms).name
        domain = rng.choice(("switch", "button", "sensor"))
        pool = {"switch": JUNK_SWITCH, "button": JUNK_BUTTON, "sensor": JUNK_SENSOR}[domain]
        name = rng.choice(pool).format(dev=dev, room=room)
        self.add_raw(domain, name, None, junk=True)

    # -- выбор ---------------------------------------------------------------
    def usable(self) -> list[Ent]:
        return [e for e in self.ents if not e.junk]

    def same_kind(self, ent: Ent) -> list[Ent]:
        return [e for e in self.ents if e.kind == ent.kind and e.room == ent.room and not e.junk]

    def kind_count(self, key: str) -> int:
        return sum(1 for e in self.ents if e.kind == key and not e.junk)


# ------------------------------------------------------------------- примеры
@dataclass
class Example:
    phrase: str
    calls: list[tuple[str, dict]]  # пусто -> «Не команда.»
    group: str


def loc_of(rng: random.Random, room: Room, house: House) -> str:
    if room.alias_loc and any(a in house.aliases for a in room.alias):
        if rng.random() < 0.6:
            return rng.choice(room.alias_loc)
    return rng.choice(room.loc)


PLURAL = ("шторы", "занавески", "жалюзи", "рольставни", "ворота", "гаражные ворота", "ворота гаража")


def gender_of(acc: str) -> str:
    head = acc.split()[-1] if acc.split()[0] in ("верхний", "основной", "светодиодную", "ночную", "настольную",
                                                   "тёплый", "теплый", "уличный", "входную", "умную") else acc.split()[0]
    if acc in PLURAL or head in PLURAL:
        return "p"
    if head.endswith(("у", "ю")):
        return "f"
    if head.endswith(("о", "е")) and head not in ("кофе",):
        return "n"
    return "m"


def nominative(rng: random.Random, house: House, ent: Ent, kind: Kind) -> str:
    """«люстра в зале» — для вопросов о состоянии."""
    nom = rng.choice(kind.nom).lower()
    if ent.index == 2:
        nom = {"m": "второй", "f": "вторая", "n": "второе", "p": "вторые"}[gender_of(rng.choice(kind.acc))] + " " + nom
    if ent.room is not None and (len([e for e in house.ents if e.kind == ent.kind and not e.junk]) > 1
                                 or rng.random() < 0.7):
        nom += " " + loc_of(rng, ent.room, house)
    return nom


def on_form(rng: random.Random, house: House, ent: Ent, kind: Kind) -> str:
    """«на телевизоре в зале»."""
    text = rng.choice(kind.on)
    if ent.index == 2:
        text = text.replace("на ", "на втором ", 1) if not text.startswith("на колонке") else text.replace(
            "на ", "на второй ", 1)
    if ent.room is not None and (len([e for e in house.ents if e.kind == ent.kind and not e.junk]) > 1
                                 or rng.random() < 0.6):
        text += " " + loc_of(rng, ent.room, house)
    return text


def mention(rng: random.Random, house: House, ent: Ent, kind: Kind) -> str | None:
    """Как человек назовёт прибор, чтобы было понятно, какой именно. None — никак."""
    acc = rng.choice(kind.acc) if kind.acc else ent.name.lower()
    twins = house.same_kind(ent)
    if ent.index == 2:
        acc = f"{ORDINAL[gender_of(acc)][0]} {acc}"
    elif len(twins) > 1 and rng.random() < 0.3:
        acc = f"{ORDINAL[gender_of(acc)][1]} {acc}"
    if ent.room is None:
        return acc
    same_anywhere = [e for e in house.ents if e.kind == ent.kind and not e.junk and e.index == ent.index]
    need_room = len(same_anywhere) > 1 or rng.random() < 0.75
    if need_room:
        loc = loc_of(rng, ent.room, house)
        return f"{acc} {loc}"
    return acc


def order(rng: random.Random, verb: str, obj: str) -> str:
    """Разный порядок слов: «включи свет в зале», «свет в зале включи», «в зале включи свет»."""
    roll = rng.random()
    parts = obj.split(" в ", 1) if " в " in obj else obj.split(" на ", 1) if " на " in obj else [obj]
    if roll < 0.7 or len(parts) == 1:
        return f"{verb} {obj}" if roll < 0.85 or len(parts) == 1 else f"{obj} {verb}"
    sep = " в " if " в " in obj else " на "
    return f"{sep.strip()} {parts[1]} {verb} {parts[0]}"


def call(name: str, h: str, **args) -> tuple[str, dict]:
    body = {"entity_id": h} if h else {}
    body.update({k: v for k, v in args.items() if v is not None})
    return name, body


def gen_for(rng: random.Random, house: House, ent: Ent, handle: dict[str, str]) -> Example | None:
    h = handle[ent.entity_id]
    if ent.kind == "weather":
        outdoor = [e for e in house.ents if e.kind == "sensor:temperature" and e.room and e.room.slug == "ulitsa"]
        asks = [a for a in WEATHER_ASKS if not (outdoor and "градусов" in a)]
        return Example(rng.choice(asks), [("get_device_status", {"entity_id": h})], "weather")
    if ent.kind == "transport":
        same = [e for e in house.ents if e.kind == "transport"]
        ttype = ent.extra["type"]
        asks = dict(TRANSPORT)[ttype]
        q = rng.choice(asks)
        if len(same) > 1:
            if len({e.extra["type"] for e in same}) > 1 and all(e.extra["type"] != ttype or e is ent for e in same):
                pass
            elif ent.extra["side"]:
                q += rng.choice((f" в сторону {ent.extra['side']}", f" с остановки {ent.extra['side']}",
                                 f" {ent.extra['side']}"))
            else:
                return None
        return Example(q, [("get_device_status", {"entity_id": h})], "transport")
    if ent.kind == "vacuum_script":
        return Example(rng.choice((f"запусти сценарий {ent.name.lower()}", ent.name.lower(),
                                   f"включи {ent.name.lower()}")), [("run_script", {"script_id": h})], "vacuum")
    if ent.domain == "script":
        phrases = ent.extra["phrases"]
        return Example(rng.choice(phrases), [("run_script", {"script_id": h})], "script")
    if ent.domain == "scene":
        return Example(rng.choice(ent.extra["phrases"]), [("activate_scene", {"scene_id": h})], "scene")
    if ent.kind.startswith("sensor:"):
        _, _, asks = SENSORS[ent.kind.split(":")[1]]
        if [e for e in house.ents if e.kind == ent.kind and e.room != ent.room] or rng.random() < 0.8:
            return Example(rng.choice(asks).format(loc=loc_of(rng, ent.room, house)), [call("get_device_status", h)],
                           "sensor")
        return Example(rng.choice(asks).format(loc="").strip(), [call("get_device_status", h)], "sensor")
    if ent.kind.startswith("binary:"):
        _, asks = BINARY[ent.kind.split(":")[1]]
        return Example(rng.choice(asks).format(loc=loc_of(rng, ent.room, house)), [call("get_device_status", h)],
                       "binary")
    kind = KINDS[ent.kind]
    caps = list(kind.caps) + (["status"] if kind.status else [])
    weights = [3 if c in ("onoff", "cover", "vacuum", "lock", "valve") else 2 if c in ("media", "mode", "climate")
               else 1 for c in caps]
    cap = rng.choices(caps, weights=weights)[0]
    light = ent.domain == "light"
    obj = mention(rng, house, ent, kind) if kind.acc else None

    if cap == "onoff" and obj:
        r = rng.random()
        if r < 0.45:
            verb, service = rng.choice(ON_LIGHT if light else ON_DEV), "turn_on"
        elif r < 0.9:
            verb, service = rng.choice(OFF_LIGHT if light else OFF_DEV), "turn_off"
        else:
            verb, service = rng.choice(TOGGLE), "toggle"
        if verb == "сделай свет":
            verb = "включи"
        if ent.domain == "vacuum":
            return None
        delay = None
        text = order(rng, verb, obj)
        if service != "toggle" and rng.random() < 0.12:
            minutes = rng.choice((1, 2, 5, 10, 15, 20, 30, 40, 45, 60, 90, 120))
            spoken = {30: "полчаса", 60: "час", 90: "полтора часа", 120: "два часа", 1: "минуту"}.get(minutes)
            when = f"через {spoken}" if spoken and rng.random() < 0.6 else f"через {say_number(rng, minutes)} минут"
            text = f"{text} {when}" if rng.random() < 0.7 else f"{when} {text}"
            delay = minutes
        return Example(text, [call("set_device_state", h, service=service, delay_min=delay)], "onoff")
    if cap == "bright" and obj:
        r = rng.random()
        if r < 0.55:
            v = rng.choice((1, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 65, 70, 75, 80, 90, 100))
            sv = say_number(rng, v)
            text = rng.choice((f"яркость {obj} {sv} процентов", f"сделай {obj} на {sv} процентов",
                               f"поставь яркость {obj} на {sv}", f"{obj} на {sv} процентов",
                               f"яркость {sv} {obj.split(' ', 1)[1] if ' ' in obj else obj}"))
            return Example(text, [call("set_brightness", h, value=v)], "bright")
        if r < 0.7:
            v, w = rng.choice(((100, "на полную"), (100, "на максимум"), (1, "на минимум"), (50, "наполовину"),
                               (50, "на половину")))
            return Example(f"сделай {obj} {w}", [call("set_brightness", h, value=v)], "bright")
        up = rng.random() < 0.5
        word = rng.choice(("ярче", "поярче", "посветлее") if up else ("темнее", "потемнее", "приглуши", "убавь"))
        step = rng.choice((10, 20, 30)) if rng.random() < 0.3 else 20
        tail = f" на {say_number(rng, step)} процентов" if step != 20 else ""
        text = f"сделай {obj} {word}{tail}" if word not in ("приглуши", "убавь") else f"{word} {obj}{tail}"
        return Example(text, [call("set_brightness", h, step=step if up else -step)], "bright")
    if cap == "color" and obj:
        key = rng.choice(list(COLORS))
        inst, nom = COLORS[key]
        text = rng.choice((f"сделай {obj} {inst}", f"включи {obj} {inst}", f"{obj} {inst}",
                           f"поставь {obj} {nom} цвет"))
        return Example(text, [call("set_light_color", h, color=key)], "color")
    if cap == "temp_white" and obj:
        key = rng.choice(list(WHITE))
        forms = WHITE[key]
        text = rng.choice((f"сделай {obj} {forms[0]}", f"{forms[1]} свет {obj.split(' ', 1)[1] if ' ' in obj else ''}",
                           f"включи {forms[1]} свет {obj.split(' ', 1)[1] if ' ' in obj else ''}"))
        return Example(text.strip(), [call("set_light_color", h, color=key)], "color")
    if cap == "speed" and obj:
        v = rng.choice((10, 20, 25, 30, 40, 50, 60, 70, 75, 80, 100))
        word = "на максимум" if v == 100 and rng.random() < 0.5 else f"на {say_number(rng, v)} процентов"
        text = rng.choice((f"поставь {obj} {word}", f"скорость {obj} {word}", f"{obj} {word}"))
        return Example(text, [call("set_device_value", h, value=v)], "value")
    if cap == "humid" and obj:
        v = rng.choice((40, 45, 50, 55, 60, 65))
        text = rng.choice((f"поставь {obj} на {say_number(rng, v)} процентов",
                           f"установи влажность {say_number(rng, v)} процентов на {obj.split(' ', 1)[0]}"
                           f" {obj.split(' ', 1)[1] if ' ' in obj else ''}"))
        return Example(" ".join(text.split()), [call("set_device_value", h, value=v)], "value")
    if cap == "climate" and obj:
        if rng.random() < 0.7:
            v = rng.choice((16, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28)) if ent.domain != "water_heater" else \
                rng.choice((40, 45, 50, 55, 60, 65, 70))
            sv = say_number(rng, v)
            text = rng.choice((f"поставь {obj} на {sv}", f"поставь {obj} на {sv} градусов", f"установи {obj} {sv} градусов",
                               f"{obj} на {sv} градусов", f"нагрей {obj} до {sv}" if ent.domain == "water_heater"
                               else f"сделай {obj} {sv} градусов"))
            return Example(text, [call("set_device_value", h, value=v)], "value")
        up = rng.random() < 0.5
        word = rng.choice(("теплее", "потеплее") if up else ("прохладнее", "холоднее"))
        step = rng.choice((1, 2)) if rng.random() < 0.3 else 1
        tail = f" на {say_number(rng, step)} градуса" if step != 1 else ""
        return Example(f"сделай {obj} {word}{tail}", [call("set_device_value", h, step=step if up else -step)], "value")
    if cap == "mode" and obj:
        mode, words = rng.choice((
            ("cool", ("включи охлаждение на {o}", "{o} на охлаждение", "поставь {o} на холод", "{o} в режим охлаждения")),
            ("heat", ("включи обогрев на {o}", "{o} на обогрев", "{o} в режим обогрева", "поставь {o} греть")),
            ("auto", ("{o} в авто режим", "поставь {o} на авто", "автоматический режим {o}")),
            ("dry", ("{o} в режим осушения", "включи осушение на {o}")),
            ("fan_only", ("{o} только вентилятор", "{o} в режим вентиляции")),
        ))
        return Example(rng.choice(words).format(o=obj), [call("set_mode", h, mode=mode)], "mode")
    if cap == "cover" and obj:
        r = rng.random()
        if r < 0.45:
            verb, service = rng.choice(("открой", "подними", "раздвинь", "открыть")), "open"
        elif r < 0.9:
            verb, service = rng.choice(("закрой", "опусти", "задвинь", "закрыть")), "close"
        else:
            verb, service = rng.choice(("останови", "стоп")), "stop"
        if kind.key in ("gate", "garage") and verb in ("подними", "опусти", "раздвинь", "задвинь"):
            verb = "открой" if service == "open" else "закрой"
        return Example(order(rng, verb, obj), [call("set_device_state", h, service=service)], "cover")
    if cap == "position" and obj:
        v, w = rng.choice(((50, "наполовину"), (30, "на 30 процентов"), (70, "на семьдесят процентов"),
                           (20, "на двадцать процентов"), (80, "на 80 процентов"), (40, "на сорок")))
        return Example(rng.choice((f"открой {obj} {w}", f"{obj} {w}")), [call("set_device_value", h, value=v)],
                       "value")
    if cap == "valve" and obj:
        if rng.random() < 0.5:
            verb = rng.choice(("перекрой", "закрой", "выключи"))
            service = "close"
        else:
            verb = rng.choice(("открой", "включи", "пусти"))
            service = "open"
        return Example(order(rng, verb, obj), [call("set_device_state", h, service=service)], "valve")
    if cap == "lock" and obj:
        if rng.random() < 0.5:
            verb, service = rng.choice(("закрой", "запри", "заблокируй", "закрой на замок")), "lock"
        else:
            verb, service = rng.choice(("открой", "отопри", "разблокируй")), "unlock"
        return Example(order(rng, verb, obj), [call("set_device_state", h, service=service)], "lock")
    if cap == "vacuum":
        target = rng.choice(kind.acc + ("уборку",)) if house.kind_count("vacuum") == 1 else ent.name.lower()
        service, text = rng.choice((
            ("start", rng.choice((f"запусти {target}", f"включи {target}", "начни уборку", "пропылесось",
                                  "пропылесось квартиру", "убери квартиру", f"{target} убери", "запусти уборку",
                                  f"пусть {target} уберётся", f"старт {target}", "сделай уборку"))),
            ("return_to_base", rng.choice((f"отправь {target} на базу", f"{target} на базу", f"верни {target}",
                                           f"{target} домой", f"отправь {target} на зарядку", f"выключи {target}",
                                           f"{target} на док станцию", "закончи уборку", f"припаркуй {target}"))),
            ("stop", rng.choice((f"останови {target}", f"стоп {target}", f"{target} стоп", "останови уборку"))),
            ("pause", rng.choice((f"поставь {target} на паузу", f"пауза {target}", f"{target} пауза",
                                  "приостанови уборку"))),
        ))
        if house.kind_count("vacuum") > 1 and target not in text:
            return None
        script = next((e for e in house.ents if e.kind == "vacuum_script" and e.extra["action"] == service), None)
        if script is not None:
            return Example(text, [("run_script", {"script_id": handle[script.entity_id]})], "vacuum")
        return Example(text, [call("set_device_state", h, service=service)], "vacuum")
    if cap == "media" and obj and kind.on:
        p = on_form(rng, house, ent, kind)
        action, words = rng.choice((
            ("play_pause", ("пауза {p}", "поставь {o} на паузу", "{o} на паузу", "поставь на паузу {p}")),
            ("play", ("продолжи {p}", "играй {p}", "возобнови воспроизведение {p}", "сними с паузы {o}")),
            ("stop", ("стоп {p}", "останови воспроизведение {p}", "останови музыку {p}")),
            ("next", ("следующий трек {p}", "следующая песня {p}", "переключи дальше {p}", "следующий канал {p}")),
            ("prev", ("предыдущий трек {p}", "верни прошлую песню {p}", "предыдущий канал {p}")),
            ("volume_up", ("громче {p}", "сделай {o} громче", "прибавь звук {p}", "погромче {p}")),
            ("volume_down", ("тише {p}", "сделай {o} тише", "убавь звук {p}", "потише {p}")),
            ("mute", ("выключи звук {p}", "без звука {p}", "отключи звук {p}")),
            ("unmute", ("включи звук {p}", "верни звук {p}")),
        ))
        return Example(rng.choice(words).format(o=obj, p=p), [call("media_control", h, action=action)], "media")
    if cap == "volume" and kind.on:
        p = on_form(rng, house, ent, kind)
        v = rng.choice((5, 10, 15, 20, 25, 30, 40, 50, 60, 70))
        text = rng.choice((f"громкость {say_number(rng, v)} {p}", f"поставь громкость {say_number(rng, v)} {p}",
                           f"сделай громкость {say_number(rng, v)} процентов {p}"))
        return Example(text, [call("set_device_value", h, value=v)], "value")
    if cap == "power" and obj:
        sensor = obj
        return None if not sensor else None
    if cap == "press_feed":
        return Example(rng.choice(("покорми кота", "покорми кошку", "насыпь корм коту", "дай корм", "покормить кота")),
                       [call("set_device_state", h, service="press")], "button")
    if cap == "press_gate":
        return Example(rng.choice(("открой калитку", "открыть калитку", "впусти гостей")),
                       [call("set_device_state", h, service="press")], "button")
    if cap == "status" and kind.status:
        nom = nominative(rng, house, ent, kind)
        q = rng.choice(kind.status).format(nom=nom)
        return Example(q, [call("get_device_status", h)], "status")
    return None


def gen_area(rng: random.Random, house: House, handle: dict[str, str]) -> Example | None:
    """Команды на зону и на весь дом."""
    lights = [e for e in house.usable() if e.domain == "light"]
    if not lights:
        return None
    r = rng.random()
    if r < 0.35:
        off = rng.random() < 0.7
        verb = rng.choice(OFF_LIGHT if off else ON_LIGHT)
        if verb == "сделай свет":
            verb = "включи"
        where = rng.choice(("во всём доме", "везде", "во всей квартире", "по всему дому", ""))
        obj = rng.choice(("весь свет", "все лампы", "всё освещение", "свет"))
        if obj == "свет" and not where:
            where = "везде"
        return Example(f"{verb} {obj} {where}".strip(),
                       [("set_device_state", {"area": "дом", "domain": "light",
                                              "service": "turn_off" if off else "turn_on"})], "area")
    if r < 0.6:
        rooms = [e.area for e in lights if e.area]
        if not rooms:
            return None
        area = rng.choice(rooms)
        room = next(rm for rm in house.rooms if rm.name == area)
        off = rng.random() < 0.6
        verb = rng.choice(OFF_LIGHT if off else ON_LIGHT)
        if verb == "сделай свет":
            verb = "включи"
        obj = rng.choice(("весь свет", "все лампы", "всё освещение", "весь свет везде"))
        return Example(f"{verb} {obj} {loc_of(rng, room, house)}",
                       [("set_device_state", {"area": area, "domain": "light",
                                              "service": "turn_off" if off else "turn_on"})], "area")
    if r < 0.8:
        q = rng.choice(("где горит свет", "какой свет горит", "где включён свет", "какие лампы включены",
                        "где забыли выключить свет"))
        return Example(q, [("get_device_status", {"area": "дом", "domain": "light", "state": "on"})], "status")
    rooms = [rm for rm in house.rooms if any(e.area == rm.name for e in house.usable())]
    if not rooms:
        return None
    room = rng.choice(rooms)
    q = rng.choice(("что включено {loc}", "что работает {loc}", "что горит {loc}"))
    return Example(q.format(loc=loc_of(rng, room, house)),
                   [("get_device_status", {"area": room.name, "state": "on"})], "status")


def gen_multi(rng: random.Random, house: House, handle: dict[str, str]) -> Example | None:
    parts = []
    for _ in range(40):
        ex = gen_for(rng, house, rng.choice(house.usable()), handle)
        if ex and ex.group in ("onoff", "cover", "media", "valve", "lock") and len(ex.calls) == 1 \
                and "delay_min" not in ex.calls[0][1]:
            parts.append(ex)
        if len(parts) == 2:
            break
    if len(parts) < 2 or parts[0].calls == parts[1].calls:
        return None
    a, b = parts
    # одно действие на два прибора -> entity_ids
    (na, aa), (nb, ab) = a.calls[0], b.calls[0]
    if na == nb == "set_device_state" and aa.get("service") == ab.get("service") and rng.random() < 0.5:
        verb = a.phrase.split()[0]
        verbs = set(ON_LIGHT + OFF_LIGHT + ON_DEV + OFF_DEV + ("открой", "закрой"))
        if verb in verbs and b.phrase.split()[0] == verb and len(b.phrase.split()) > 1:
            text = f"{a.phrase} и {' '.join(b.phrase.split()[1:])}"
            return Example(text, [("set_device_state", {"entity_ids": [aa["entity_id"], ab["entity_id"]],
                                                        "service": aa["service"]})], "multi")
    joiner = rng.choice((" и ", ", ", " а потом ", " и ещё "))
    return Example(a.phrase + joiner + b.phrase, a.calls + b.calls, "multi")


def gen_negative(rng: random.Random, house: House, handle: dict[str, str]) -> Example | None:
    r = rng.random()
    if r < 0.35:
        if not any(e.kind == "weather" for e in house.ents) and rng.random() < 0.3:
            return Example(rng.choice(WEATHER_ASKS), [], "neg_offtopic")
        if not any(e.kind == "transport" for e in house.ents) and rng.random() < 0.2:
            return Example(rng.choice(TRANSPORT[0][1]), [], "neg_offtopic")
        return Example(rng.choice(NON_HOME), [], "neg_offtopic")
    ent = rng.choice(house.usable())
    if ent.domain in ("script", "scene", "weather") or ent.kind.startswith(("sensor", "binary", "transport",
                                                                              "vacuum_script")):
        return Example(rng.choice(NON_HOME), [], "neg_offtopic")
    kind = KINDS[ent.kind]
    obj = mention(rng, house, ent, kind) if kind.acc else None
    if not obj:
        return None
    if r < 0.55:
        text = rng.choice((f"не включай {obj}", f"не выключай {obj}", f"не надо включать {obj}",
                           f"не трогай {obj}", f"{obj} не выключай", f"не открывай {obj}", f"не надо {obj}"))
        return Example(text, [], "neg_negation")
    if r < 0.75:
        when = rng.choice(("в семь часов", "в 7 утра", "завтра утром", "в полночь", "вечером", "в 22:30",
                           "в понедельник", "когда стемнеет", "когда я приду", "утром"))
        verb = rng.choice(ON_DEV + OFF_DEV) if ent.domain != "light" else rng.choice(ON_LIGHT[:3] + OFF_LIGHT[:3])
        text = f"{verb} {obj} {when}" if rng.random() < 0.6 else f"{when} {verb} {obj}"
        return Example(text, [], "neg_schedule")
    if r < 0.85:
        rooms = [rm for rm in house.rooms]
        room = rng.choice(rooms)
        text = rng.choice((f"выключи весь свет кроме {room.name.lower()}", f"включи всё кроме света {room.loc[0]}",
                           f"выключи всё кроме {obj}"))
        return Example(text, [], "neg_except")
    # прибора нет в доме
    present = {e.kind for e in house.usable()}
    taken = {word.replace("ё", "е") for k in DEVICES if k.key in present for word in k.acc}
    taken_roots = {w.split()[0][:5] for w in taken}
    words = [w for k in DEVICES if k.key not in present for w in k.acc
             if w.replace("ё", "е") not in taken and w.split()[0][:5] not in taken_roots]
    if not words:
        return None
    verb = rng.choice(("включи", "выключи", "запусти", "открой"))
    return Example(f"{verb} {rng.choice(words)}", [], "neg_absent")


# ------------------------------------------------------------- сборка строк
def target_text(calls: list[tuple[str, dict]]) -> str:
    # Тот же код, что разбирает ответ в интеграции: короткая запись `name(7,turn_on)`.
    return mp.answer_text(calls)


def prompt_subset(rng: random.Random, house: House, needed: set[str], limit: int) -> list[Ent]:
    """Как в интеграции: все сценарии/сцены/пылесосы, нужные приборы и добивка до лимита."""
    ents = list(house.ents)
    rng.shuffle(ents)
    keep = [e for e in ents if e.entity_id in needed]
    keep += [e for e in ents if e.entity_id not in needed and e.domain in ("script", "scene", "vacuum")]
    for e in ents:
        if len(keep) >= limit:
            break
        if e not in keep:
            keep.append(e)
    return keep[:max(limit, len(keep))]


def make_rows(seed: int, count: int, rooms, scripts, scenes, real_style_share: float,
              style: str = "selected") -> list[dict]:
    """style: "selected" — в промпте часть дома, как в интеграции до 30 устройств под фразу;
    "full" — весь дом (до ~150 устройств) в постоянном порядке, как mp.PROMPT_STYLE = "full"."""
    rng = random.Random(seed)
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()
    while len(rows) < count:
        if style == "full":
            size = rng.choice((6, 10, 15, 20, 30, 40, 50, 60, 75, 90, 105, 120, 135, 150))
            house = House(rng, rooms, scripts, scenes, size, rng.random() < real_style_share, max_rooms=12)
            limit = 10 ** 6
        else:
            size = rng.choice((4, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45))
            house = House(rng, rooms, scripts, scenes, size, rng.random() < real_style_share)
            limit = rng.choice((12, 16, 20, 25, 30, 40, 45, 55))
        areas = sorted({e.area for e in house.ents if e.area})
        for _ in range(rng.randint(6, 14)):
            # Номера зависят от состава промпта: сначала выбираем, потом строим промпт.
            ids = {e.entity_id: str(i) for i, e in enumerate(house.ents)}  # временные, ниже заменим
            roll = rng.random()
            if roll < 0.70:
                # Цель выбираем равномерно по типу прибора: иначе свет и датчики вытесняют редкое.
                by_kind: dict[str, list[Ent]] = {}
                for item in house.usable():
                    by_kind.setdefault(item.kind.split(":")[0] if item.kind.startswith(("sensor", "binary"))
                                       else item.kind, []).append(item)
                ent = rng.choice(by_kind[rng.choice(list(by_kind))])
                ex = gen_for(rng, house, ent, ids)
            elif roll < 0.80:
                ex = gen_area(rng, house, ids)
            elif roll < 0.87:
                ex = gen_multi(rng, house, ids)
            else:
                ex = gen_negative(rng, house, ids)
            if ex is None:
                continue
            back = {v: k for k, v in ids.items()}
            needed = set()
            for _, args in ex.calls:
                for key in ("entity_id", "script_id", "scene_id"):
                    if key in args:
                        needed.add(back[args[key]])
                for item in args.get("entity_ids", []):
                    needed.add(back[item])
            if style == "full":
                system, handles = mp.build(house.ents, house.aliases, all_areas=areas)
            else:
                # Как в интеграции: сценарии/сцены/пылесос первыми, зоны — всего дома.
                subset = prompt_subset(rng, house, needed, limit)
                system, handles = mp.build(subset, house.aliases, all_areas=areas, stable_first=True)
            rev = {eid: hnd for hnd, eid in handles.items()}
            calls = []
            for name, args in ex.calls:
                args = dict(args)
                for key in ("entity_id", "script_id", "scene_id"):
                    if key in args:
                        args[key] = rev[back[args[key]]]
                if "entity_ids" in args:
                    args["entity_ids"] = [rev[back[i]] for i in args["entity_ids"]]
                calls.append((name, args))
            phrase = surface(rng, ex.phrase)
            key = (phrase.lower(), json.dumps(calls, ensure_ascii=False))
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": phrase}],
                "target": target_text(calls),
                "calls": [[n, a] for n, a in calls],
                "group": ex.group,
            })
            if len(rows) >= count:
                break
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data")
    parser.add_argument("--train", type=int, default=70000)
    parser.add_argument("--eval", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--style", choices=("selected", "full"), default="selected")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = make_rows(args.seed, args.train, ROOMS_TRAIN, SCRIPTS, SCENES, 0.35, args.style)
    # Проверка обобщения: новые комнаты, новые сценарии и сцены, другой seed.
    unseen = make_rows(args.seed + 1, args.eval, ROOMS_EVAL + ROOMS_TRAIN[:4], SCRIPTS_EVAL + SCRIPTS[:3],
                       SCENES_EVAL, 0.5, args.style)
    for name, rows in (("train.jsonl", train), ("eval_unseen.jsonl", unseen)):
        with open(out / name, "w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    from collections import Counter
    print("train", len(train), Counter(r["group"] for r in train).most_common())
    print("eval_unseen", len(unseen), Counter(r["group"] for r in unseen).most_common())


if __name__ == "__main__":
    main()
