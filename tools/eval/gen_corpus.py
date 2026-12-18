#!/usr/bin/env python3
"""Корпус голосовых команд для прогона первого и второго этапа.

Фразы собраны из трёх источников:
  * шаблоны официальных русских предложений Home Assistant (home-assistant/intents,
    ru: «выключи весь свет в доме», «включи свет в комнате», «установи яркость…»);
  * примеры из справки Алисы по умному дому («Выключи весь свет в спальне»,
    «Сделай яркость торшера 70%», «Выключи свет через 15 минут», «Минимальный свет»);
  * разговорные формы: инфинитив («выключить»), вежливые обращения, порядок слов
    «свет на кухне выключи», телеграфный стиль «свет кухня», ошибки распознавания.

Ожидание каждой фразы записано явно: какие вызовы Home Assistant должны уйти
(`do`), какой датчик прочитать (`read`), между кем переспросить (`ask`), отказ
(`refuse`) или «не моё — отдать дальше» (`skip`). `hard` — фраза, которую
первый этап вправе не понять: тогда её честно отдают модели и облаку.
`model` — ответ локальной модели в том формате, на котором она обучена
(tools/gen_intent_data.py): им проверяется, что правильный ответ модели проходит
все проверки и исполняется.

Запуск: python3 -m tools.eval.gen_corpus  (пишет tests/corpus/<дом>.jsonl)
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from .houses import HOUSES, House, Thing

OUT = Path(__file__).resolve().parents[2] / "tests" / "corpus"

ON = ("включи", "включите", "включить", "зажги", "вруби", "включи пожалуйста", "можешь включить",
      "пожалуйста включи", "давай включи")
OFF = ("выключи", "выключите", "выключить", "погаси", "потуши", "отключи", "выруби", "гаси",
       "выключи пожалуйста", "можешь выключить", "погасить", "будь добр выключи")
PREFIX = ("", "", "", "", "слушай ", "окей ", "эй ", "так ")
SUFFIX = ("", "", "", "", " пожалуйста", " плиз", " сейчас", " быстро")

HOUSE_OBJ = ("весь свет", "свет", "все лампы", "всё освещение", "все светильники", "освещение",
             "весь свет везде")
HOUSE_WHERE = ("", "в доме", "во всём доме", "в квартире", "во всей квартире", "дома", "по всему дому",
               "везде", "во всех комнатах")

COLORS = {"красный": ("red", "красным"), "синий": ("blue", "синим"), "зелёный": ("green", "зелёным"),
          "жёлтый": ("yellow", "жёлтым"), "белый": ("white", "белым"), "фиолетовый": ("purple", "фиолетовым"),
          "оранжевый": ("orange", "оранжевым")}

NUMBER_WORDS = {10: "десять", 20: "двадцать", 25: "двадцать пять", 30: "тридцать", 40: "сорок",
                50: "пятьдесят", 60: "шестьдесят", 70: "семьдесят", 75: "семьдесят пять", 80: "восемьдесят",
                90: "девяносто"}

OUT_OF_HOME = (
    "какой сегодня день", "расскажи анекдот", "сколько будет семь на восемь", "кто такой пушкин",
    "поставь будильник на семь утра", "как дела", "спасибо", "привет", "что ты умеешь",
    "переведи слово кошка на английский", "какой курс евро", "напомни купить молоко", "позвони маме",
    "сколько времени", "найди рецепт борща", "почему небо голубое", "кто выиграл вчера матч",
    "сколько ехать до работы", "заведи таймер на пять минут", "что такое фотосинтез",
    "как зовут президента франции", "спой песню", "какая столица австралии", "добавь хлеб в список покупок",
    "давай поиграем в города", "Сколько стоит биткоин?", "Ты меня слышишь?", "ничего", "отбой",
    "как пишется слово корова",
)

MISSING_ROOMS = ("в гараже", "на чердаке", "в подвале", "в бане", "на даче", "в мастерской")


def asr(text: str, rng: random.Random) -> str:
    """Одна типичная ошибка распознавания речи."""
    swaps = [
        ("свет", "свед"), ("выключи", "выкючи"), ("включи", "вкючи"), ("на кухне", "на кухни"),
        ("в спальне", "в спальни"), ("в зале", "в зали"), ("погаси", "погоси"), ("ё", "е"),
        ("в гостиной", "в гостиной."), ("в ванной", "в ванне"), ("в туалете", "в туалети"),
        ("в коридоре", "в каридоре"), ("в детской", "в децкой"),
    ]
    rng.shuffle(swaps)
    for old, new in swaps:
        if old in text:
            return text.replace(old, new, 1)
    return text[:1].upper() + text[1:] + "."


class Corpus:
    def __init__(self, house: House, seed: int) -> None:
        self.house = house
        self.rng = random.Random(seed)
        self.cases: list[dict] = []
        self.seen: set[str] = set()

    def add(self, text: str, tag: str, expect: str, *, calls=None, ids=None, model=None, hard=False,
            delay=None) -> None:
        text = " ".join(text.split())
        key = text.lower()
        if key in self.seen:
            return
        self.seen.add(key)
        case = {"house": self.house.key, "text": text, "tag": tag, "expect": expect}
        if calls is not None:
            case["calls"] = sorted([list(c) for c in calls], key=lambda c: (c[2], c[1]))
        if ids is not None:
            case["ids"] = sorted(ids)
        if model is not None:
            case["model"] = model
        if delay is not None:
            case["delay"] = delay
        if hard:
            case["hard"] = True
        self.cases.append(case)

    def dress(self, text: str) -> str:
        return f"{self.rng.choice(PREFIX)}{text}{self.rng.choice(SUFFIX)}"

    # ------------------------------------------------------------------ свет
    def lights(self, ids, service, extra=None):
        return [["light", service, eid, dict(extra or {})] for eid in ids]

    def whole_house(self) -> None:
        all_ids = self.house.lights()
        for service, verbs in (("turn_off", OFF), ("turn_on", ON)):
            for verb in verbs:
                for obj in HOUSE_OBJ:
                    for where in HOUSE_WHERE:
                        forms = [f"{verb} {obj} {where}"]
                        if where:
                            forms += [f"{obj} {where} {verb}", f"{where} {verb} {obj}"]
                        for form in forms:
                            if self.rng.random() > (0.3 if form == f"{verb} {obj} {where}" else 0.08):
                                continue
                            hard = obj in ("освещение",) and not where
                            self.add(self.dress(form), "house_light", "do",
                                     calls=self.lights(all_ids, service),
                                     model=[["set_device_state", {"area": "дом", "domain": "light",
                                                                  "service": service}]], hard=hard)
        # Ровно та фраза, на которой вчера всё сломалось, и её соседи.
        for text in ("выключи весь свет в доме", "Выключи весь свет в доме.", "выключи весь свет во всем доме",
                     "выключи свет во всём доме", "погаси свет во всей квартире", "выключи свет в доме",
                     "Алиса выключи свет в доме", "включи весь свет в доме", "выключи всё освещение в квартире"):
            service = "turn_on" if text.startswith("включи") else "turn_off"
            self.add(text, "house_light", "do", calls=self.lights(all_ids, service),
                     model=[["set_device_state", {"area": "дом", "domain": "light", "service": service}]])

    def room_light(self) -> None:
        for room in self.house.rooms:
            for service, verbs in (("turn_off", OFF), ("turn_on", ON)):
                for verb in verbs:
                    for loc in room.loc:
                        objs = ["свет", "освещение"] + (["лампу", "лампочку"] if len(room.main) == 1 else ["лампы"])
                        for obj in objs:
                            forms = [(f"{verb} {obj} {loc}", False), (f"{verb} {loc} {obj}", False),
                                     (f"{loc} {verb} {obj}", False), (f"{obj} {loc} {verb}", False)]
                            for form, hard in forms:
                                if self.rng.random() > (0.6 if form == f"{verb} {obj} {loc}" else 0.25):
                                    continue
                                self.add(self.dress(form), "room_light", "do",
                                         calls=self.lights(room.main, service),
                                         model=[["set_device_state", {"entity_id": eid, "service": service}]
                                                for eid in room.main])
                    for nom in room.nom:
                        self.add(f"{verb} свет {nom}", "room_light_tele", "do",
                                 calls=self.lights(room.main, service), hard=True)
                # Весь свет в комнате: вместе с ночником и лентой.
                for verb in self.rng.sample(verbs, 4):
                    for loc in room.loc:
                        for obj in ("весь свет", "всё освещение", "все лампы"):
                            ids = room.main + room.extra
                            self.add(self.dress(f"{verb} {obj} {loc}"), "room_all_light", "do",
                                     calls=self.lights(ids, service),
                                     model=[["set_device_state", {"area": room.area, "domain": "light",
                                                                  "service": service}]])
        # Две комнаты сразу.
        rooms = self.house.rooms
        for _ in range(40):
            a, b = self.rng.sample(rooms, 2)
            service, verbs = self.rng.choice((("turn_off", OFF), ("turn_on", ON)))
            verb = self.rng.choice(verbs)
            text = f"{verb} свет {self.rng.choice(a.loc)} и {self.rng.choice(b.loc)}"
            self.add(text, "two_rooms", "do", calls=self.lights(a.main + b.main, service))
        # Комнаты, которой нет.
        for loc in MISSING_ROOMS:
            if any(loc in r.loc for r in self.house.rooms):
                continue
            for verb in ("включи", "выключи", "погаси"):
                self.add(f"{verb} свет {loc}", "missing_room", "skip")
        for room_loc in ("в детской", "на балконе", "в кабинете", "в коридоре", "в прихожей"):
            if any(room_loc in r.loc for r in self.house.rooms):
                continue
            self.add(f"включи свет {room_loc}", "missing_room", "skip")
            self.add(f"выключи свет {room_loc}", "missing_room", "skip")

    # --------------------------------------------------------------- приборы
    def things(self) -> None:
        h = self.house
        for thing in h.things:
            kind = thing.kind
            if kind in ("light", "switch", "fan", "humidifier", "media", "climate"):
                domain = {"media": "media_player"}.get(kind, kind)
                for service, verbs in (("turn_on", ON), ("turn_off", OFF)):
                    for verb in self.rng.sample(verbs, 5):
                        for acc in thing.acc:
                            self.add(self.dress(f"{verb} {acc}"), f"thing_{kind}", "do",
                                     calls=[[domain, service, eid, {}] for eid in thing.ids],
                                     model=[["set_device_state", {"entity_id": eid, "service": service}]
                                            for eid in thing.ids])
                            if self.rng.random() < 0.3:
                                self.add(f"{acc} {verb}", f"thing_{kind}", "do",
                                         calls=[[domain, service, eid, {}] for eid in thing.ids])
            elif kind == "vacuum":
                eid = thing.ids[0]
                for text in ("запусти пылесос", "включи пылесос", "начни уборку", "запусти уборку",
                             "включи робот пылесос", "пылесос запусти", "запусти робот пылесос",
                             "старт уборки"):
                    self.add(self.dress(text), "vacuum", "do", calls=[["vacuum", "start", eid, {}]],
                             model=[["set_device_state", {"entity_id": eid, "service": "start"}]])
                for text in ("пропылесось", "пропылесось квартиру", "пусть пылесос уберётся"):
                    self.add(text, "vacuum", "do", calls=[["vacuum", "start", eid, {}]], hard=True)
                for text in ("отправь пылесос на базу", "верни пылесос на базу", "выключи пылесос",
                             "пылесос на базу", "останови пылесос", "закончи уборку"):
                    self.add(self.dress(text), "vacuum", "do", calls=[["vacuum", "return_to_base", eid, {}]],
                             model=[["set_device_state", {"entity_id": eid, "service": "return_to_base"}]])
                self.add("поставь пылесос на паузу", "vacuum", "do", calls=[["vacuum", "pause", eid, {}]], hard=True)
            elif kind == "cover":
                eid = thing.ids[0]
                for acc in thing.acc:
                    for verb, svc in (("открой", "open_cover"), ("закрой", "close_cover"),
                                      ("раздвинь", "open_cover"), ("задёрни", "close_cover")):
                        hard = verb in ("раздвинь", "задёрни")
                        self.add(self.dress(f"{verb} {acc}"), "cover", "do", calls=[["cover", svc, eid, {}]],
                                 model=[["set_device_state", {"entity_id": eid,
                                                              "service": svc.split("_")[0]}]], hard=hard)
                    self.add(f"открой {acc} наполовину", "cover", "do",
                             calls=[["cover", "set_cover_position", eid, {"position": 50}]], hard=True)
            elif kind == "lock":
                eid = thing.ids[0]
                self.add("закрой входную дверь", "lock", "do", calls=[["lock", "lock", eid, {}]], hard=True)
                self.add("запри дверь", "lock", "do", calls=[["lock", "lock", eid, {}]], hard=True)
            elif kind == "script":
                eid = thing.ids[0]
                for acc in thing.acc:
                    for verb in ("включи", "запусти", "поставь", "вруби"):
                        self.add(f"{verb} {acc}", "script", "do", calls=[["script", "turn_on", eid, {}]],
                                 model=[["run_script", {"script_id": eid}]])
            elif kind == "scene":
                eid = thing.ids[0]
                for acc in thing.acc:
                    for verb in ("включи", "активируй", "запусти"):
                        self.add(f"{verb} {acc}", "scene", "do", calls=[["scene", "turn_on", eid, {}]],
                                 model=[["activate_scene", {"scene_id": eid}]], hard=True)
        # Климат: температура и режим.
        for thing in h.things:
            if thing.kind != "climate":
                continue
            eid = thing.ids[0]
            room = h.room(thing.room)
            for value in (18, 20, 22, 24, 25):
                for text in (f"поставь {thing.acc[0]} на {value}", f"поставь {thing.acc[0]} на {value} градусов",
                             f"сделай {value} градусов {room.loc[0]}", f"установи температуру {value} {room.loc[0]}"):
                    self.add(text, "climate_value", "do",
                             calls=[["climate", "set_temperature", eid, {"temperature": float(value)}]],
                             model=[["set_device_value", {"entity_id": eid, "value": value}]], hard=True)
            for text, mode in ((f"включи охлаждение {room.loc[0]}", "cool"),
                               (f"включи обогрев {room.loc[0]}", "heat"),
                               (f"поставь {thing.acc[0]} на охлаждение", "cool")):
                self.add(text, "climate_mode", "do",
                         calls=[["climate", "set_hvac_mode", eid, {"hvac_mode": mode}]],
                         model=[["set_mode", {"entity_id": eid, "mode": mode}]], hard=True)

    # ---------------------------------------------------------- яркость, цвет
    def brightness(self) -> None:
        for room in self.house.rooms:
            ids = room.main
            for loc in room.loc:
                for value in (10, 25, 30, 50, 70, 75, 100):
                    word = NUMBER_WORDS.get(value, str(value))
                    for text in (f"яркость {value} {loc}", f"яркость света {loc} {value}",
                                 f"установи яркость {loc} на {value} процентов",
                                 f"сделай яркость {value}% {loc}", f"яркость {word} процентов {loc}",
                                 f"поставь яркость света {loc} на {value}"):
                        if self.rng.random() > 0.5:
                            continue
                        self.add(text, "brightness", "do",
                                 calls=self.lights(ids, "turn_on", {"brightness_pct": value}),
                                 model=[["set_brightness", {"entity_id": eid, "value": value}] for eid in ids])
                for text, value in ((f"яркость на максимум {loc}", 100), (f"максимальная яркость {loc}", 100),
                                    (f"яркость на минимум {loc}", 1), (f"минимальная яркость {loc}", 1),
                                    (f"яркость наполовину {loc}", 50), (f"установи яркость наполовину {loc}", 50),
                                    (f"сделай максимальную яркость {loc}", 100)):
                    self.add(text, "brightness_word", "do",
                             calls=self.lights(ids, "turn_on", {"brightness_pct": value}), hard=True)
                for text, value in ((f"сделай свет {loc} ярче", 70), (f"прибавь яркость {loc}", 70),
                                    (f"свет {loc} поярче", 70), (f"сделай свет {loc} тусклее", 30),
                                    (f"убавь яркость {loc}", 30), (f"убавь свет {loc}", 30),
                                    (f"приглуши свет {loc}", 30), (f"сделай свет {loc} потемнее", 30)):
                    self.add(text, "brightness_step", "do",
                             calls=self.lights(ids, "turn_on", {"brightness_pct": value}),
                             hard=text.startswith(("приглуши", "убавь свет")))
        all_ids = self.house.lights()
        for text, value in (("яркость 50 везде", 50), ("яркость света на максимум везде", 100),
                            ("яркость везде на 30 процентов", 30), ("минимальный свет", 1)):
            self.add(text, "brightness_house", "do", calls=self.lights(all_ids, "turn_on", {"brightness_pct": value}),
                     hard=True)

    def color(self) -> None:
        for room in self.house.rooms:
            for loc in room.loc[:1]:
                for name, (color, instr) in COLORS.items():
                    for text in (f"сделай свет {loc} {instr}", f"включи {name} свет {loc}",
                                 f"поменяй цвет {loc} на {name}", f"измени цвет света {loc} на {name}"):
                        if self.rng.random() > 0.45:
                            continue
                        self.add(text, "color", "do",
                                 calls=self.lights(room.main, "turn_on", {"_color": color}),
                                 model=[["set_light_color", {"entity_id": eid, "color": color}] for eid in room.main],
                                 hard=text.startswith(("поменяй", "измени")))

    # -------------------------------------------------------------- медиа
    def media(self) -> None:
        tvs = [t for t in self.house.things if t.kind == "media" and "телевизор" in t.acc]
        if not tvs:
            return
        eid = tvs[0].ids[0]
        only = sum(1 for d in self.house.devices if d.domain == "media_player") == 1
        rows = [
            ("сделай телевизор погромче", "volume_up"), ("громче телевизор", "volume_up"),
            ("прибавь звук на телевизоре", "volume_up"), ("сделай телевизор потише", "volume_down"),
            ("убавь звук на телевизоре", "volume_down"), ("тише телевизор", "volume_down"),
            ("поставь телевизор на паузу", "media_play_pause"), ("пауза на телевизоре", "media_play_pause"),
            ("следующий трек на телевизоре", "media_next_track"),
        ]
        if only:
            rows += [("громче", "volume_up"), ("сделай громче", "volume_up"), ("тише", "volume_down"),
                     ("сделай потише", "volume_down"), ("пауза", "media_play_pause"),
                     ("поставь на паузу", "media_play_pause"), ("продолжи", "media_play_pause"),
                     ("следующий", "media_next_track")]
        for text, service in rows:
            action = {"volume_up": "volume_up", "volume_down": "volume_down", "media_play_pause": "play_pause",
                      "media_next_track": "next"}[service]
            self.add(text, "media", "do", calls=[["media_player", service, eid, {}]],
                     model=[["media_control", {"entity_id": eid, "action": action}]])
        self.add("выключи звук на телевизоре", "media", "do",
                 calls=[["media_player", "volume_mute", eid, {"is_volume_muted": True}]], hard=True)
        self.add("громкость телевизора 30", "media", "do",
                 calls=[["media_player", "volume_set", eid, {"volume_level": 0.3}]], hard=True)

    # ------------------------------------------------------------ вопросы
    def status(self) -> None:
        h = self.house
        for room in h.rooms:
            for loc in room.loc:
                if room.temperature:
                    for text in (f"какая температура {loc}", f"сколько градусов {loc}", f"температура {loc}",
                                 f"какая сейчас температура {loc}", f"скажи температуру {loc}",
                                 f"{loc} тепло", f"холодно ли {loc}"):
                        self.add(text, "sensor", "read", ids=[room.temperature],
                                 model=[["get_device_status", {"entity_id": room.temperature}]],
                                 hard=text.endswith("тепло") or text.startswith("холодно"))
                if room.humidity:
                    for text in (f"какая влажность {loc}", f"влажность {loc}", f"сухо ли {loc}"):
                        self.add(text, "sensor", "read", ids=[room.humidity],
                                 model=[["get_device_status", {"entity_id": room.humidity}]],
                                 hard=text.startswith("сухо"))
                if len(room.main) == 1:
                    for text in (f"горит ли свет {loc}", f"свет {loc} включён", f"включён ли свет {loc}"):
                        self.add(text, "light_state", "read", ids=list(room.main),
                                 model=[["get_device_status", {"entity_id": room.main[0]}]])
        for text in ("где горит свет", "какой свет горит", "где включён свет", "какие лампы включены",
                     "где забыли выключить свет", "горит ли где-нибудь свет"):
            self.add(text, "light_where", "read", ids=h.lights(),
                     model=[["get_device_status", {"area": "дом", "domain": "light", "state": "on"}]],
                     hard=text.startswith(("где забыли", "горит ли")))
        for thing in h.things:
            if thing.kind in ("media", "switch") and thing.nom:
                for nom in thing.nom:
                    self.add(f"{nom} включён", "device_state", "read", ids=list(thing.ids))
                    self.add(f"включён ли {nom}", "device_state", "read", ids=list(thing.ids))
                    self.add(f"что с {nom}ом" if nom.endswith(("р", "к")) else f"работает ли {nom}",
                             "device_state", "read", ids=list(thing.ids), hard=True)

    # ------------------------------------------------- отказ, отсрочка, чужое
    def misc(self) -> None:
        h = self.house
        for room in h.rooms[:3]:
            loc = room.loc[0]
            for text in (f"не выключай свет {loc}", f"не включай свет {loc}", f"свет {loc} не трогай",
                         f"не надо выключать свет {loc}", f"выключи всё кроме света {loc}",
                         f"выключи весь свет кроме {room.nom[0]}"):
                self.add(text, "negation", "refuse")
            for value in (5, 10, 15, 30):
                self.add(f"выключи свет {loc} через {value} минут", "delay", "do",
                         calls=self.lights(room.main, "turn_off"), delay=value,
                         model=[["set_device_state", {"entity_id": e, "service": "turn_off", "delay_min": value}]
                                for e in room.main])
            for text in (f"включи свет {loc} в 7 утра", f"выключи свет {loc} завтра",
                         f"включи свет {loc} в восемь часов", f"включи ночник на полчаса",
                         f"выключи свет {loc} когда я уйду"):
                self.add(text, "schedule", "skip")
        for text in OUT_OF_HOME:
            self.add(text, "not_home", "skip")
        for text in ("какая погода", "будет ли дождь", "какая погода завтра", "нужен ли зонт"):
            self.add(text, "weather", "skip", hard=True)

    def compound(self) -> None:
        h = self.house
        tv = next((t for t in h.things if t.kind == "media" and "телевизор" in t.acc), None)
        for room in h.rooms:
            loc = room.loc[0]
            if tv:
                self.add(f"выключи свет {loc} и телевизор", "compound", "do",
                         calls=self.lights(room.main, "turn_off") + [["media_player", "turn_off", tv.ids[0], {}]])
                self.add(f"включи свет {loc} и выключи телевизор", "compound", "do",
                         calls=self.lights(room.main, "turn_on") + [["media_player", "turn_off", tv.ids[0], {}]])
        for _ in range(20):
            a, b = self.rng.sample(h.rooms, 2)
            self.add(f"включи свет {a.loc[0]} и выключи свет {b.loc[0]}", "compound", "do",
                     calls=self.lights(a.main, "turn_on") + self.lights(b.main, "turn_off"))
            self.add(f"выключи свет {a.loc[0]} а {b.loc[0]} включи", "compound", "do",
                     calls=self.lights(a.main, "turn_off") + self.lights(b.main, "turn_on"), hard=True)

    def noisy(self) -> None:
        """Копии части команд с одной ошибкой распознавания."""
        base = [c for c in self.cases if c["expect"] == "do" and not c.get("hard")]
        for case in self.rng.sample(base, min(len(base), 250)):
            text = asr(case["text"], self.rng)
            extra = {k: v for k, v in case.items() if k in ("calls", "model", "delay")}
            self.add(text, "asr_" + case["tag"], "do", hard=True, **extra)

    # ------------------------------------------------- прибор в другой комнате
    def elsewhere(self) -> None:
        """«Включи телевизор в спальне», а телевизор в гостиной.

        Если такой прибор в доме один — его и включаем (ответ называет комнату).
        Если их два-три — переспросить; молча выбрать одного из них — ошибка.
        """
        rng = random.Random(f"elsewhere-{self.house.key}")
        kinds = {"light": "light", "switch": "switch", "media": "media_player", "fan": "fan",
                 "humidifier": "humidifier"}
        things = [t for t in self.house.things if t.kind in kinds and t.room and t.acc]
        nouns: dict[str, list[Thing]] = {}
        for thing in things:
            nouns.setdefault(thing.acc[0].split()[0], []).append(thing)
        for noun, group in nouns.items():
            if noun in ("второй", "вторую", "люстру", "лампу", "лампочку", "свет", "настольную"):
                continue  # «люстра в детской» без люстры — это просто свет детской
            homes = {t.room for t in group}
            for room in self.house.rooms:
                if room.area in homes or (noun == "подсветку" and room.extra):
                    continue  # «подсветка» в комнате с лентой — это и есть лента
                loc = room.loc[0]
                for verb, service in (("включи", "turn_on"), ("выключи", "turn_off")):
                    if rng.random() < 0.5:
                        continue
                    text = f"{verb} {noun} {loc}"
                    if len(group) == 1:
                        thing = group[0]
                        domain = kinds[thing.kind]
                        self.add(text, "thing_elsewhere", "do", hard=True,
                                 calls=[[domain, service, eid, {}] for eid in thing.ids])
                    else:
                        self.add(text, "thing_elsewhere_many", "ask", hard=True)

    # ------------------------------------------------ живая речь и имя помощника
    def voice(self) -> None:
        """Как говорят помощнику вживую: имя, «не могла бы ты», «если не сложно»."""
        rng = random.Random(f"voice-{self.house.key}")
        infinitive = {"включи": "включить", "выключи": "выключить", "погаси": "погасить",
                      "открой": "открыть", "закрой": "закрыть", "запусти": "запустить"}
        base = [c for c in self.cases
                if c["expect"] == "do" and not c.get("hard") and c["text"].split()[0] in infinitive
                and c["tag"] in ("room_light", "house_light", "thing_light", "thing_switch", "thing_media",
                                 "room_all_light", "cover", "vacuum")]
        wrappers = (
            "алиса {imp} {rest}", "джарвис {imp} {rest}", "не могла бы ты {inf} {rest}",
            "не мог бы ты {inf} {rest}", "будь другом {imp} {rest}", "{imp} {rest} если не сложно",
            "а {imp} {rest}", "ну {imp} {rest}", "ты не могла бы {inf} {rest}",
            "алиса будь добра {imp} {rest}",
        )
        for case in rng.sample(base, min(len(base), 160)):
            imp, rest = case["text"].split(" ", 1)
            text = rng.choice(wrappers).format(imp=imp, inf=infinitive[imp], rest=rest)
            extra = {k: v for k, v in case.items() if k in ("calls", "model", "delay")}
            self.add(text, "voice", "do", **extra)

    # --------------------------------------- фразы из справки Алисы про свет
    def alice(self) -> None:
        """Формулировки из справки Яндекса: «сделай свет теплее», «свет на 30 процентов»."""
        for room in self.house.rooms:
            loc = room.loc[0]
            ids = room.main
            for text, color in ((f"сделай тёплый свет {loc}", "warm"), (f"включи холодный свет {loc}", "cold"),
                                (f"сделай свет {loc} теплее", "warm"), (f"сделай свет {loc} холоднее", "cold")):
                self.add(text, "alice", "do", hard=True, calls=self.lights(ids, "turn_on", {"_color": color}))
            for value in (30, 80):
                self.add(f"свет {loc} на {value} процентов", "alice", "do", hard=True,
                         calls=self.lights(ids, "turn_on", {"brightness_pct": value}))
            self.add(f"выключи весь свет {loc}", "alice", "do",
                     calls=self.lights(tuple(dict.fromkeys(room.main + room.extra)), "turn_off"))

    def build(self) -> list[dict]:
        self.whole_house()
        self.room_light()
        self.things()
        self.brightness()
        self.color()
        self.media()
        self.status()
        self.misc()
        self.compound()
        self.noisy()
        self.voice()
        self.elsewhere()
        self.alice()
        return self.cases


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for index, house in enumerate(HOUSES.values()):
        cases = Corpus(house, seed=index + 1).build()
        path = OUT / f"{house.key}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for case in cases:
                handle.write(json.dumps(case, ensure_ascii=False) + "\n")
        print(f"{path.name}: {len(cases)} фраз")


if __name__ == "__main__":
    main()
