#!/usr/bin/env python3
"""Разбор сущностей без зоны: скрипт для любого дома, ничего не знает про конкретные комнаты.

Зоны и их синонимы берёт из реестра зон, названия приборов — из реестров устройств и
сущностей. Совпадение ищет по согласным корням слов, поэтому «Спальня» находит
«spalnia», «Спальня Температура» и «Увлажнитель спальня Temperature», не требуя списка
комнат внутри скрипта.

Запуск (при --apply Home Assistant должен быть остановлен):

    python tools/areas_report.py --config /config                       # только отчёт
    python tools/areas_report.py --config /config --apply               # проставить точные
    python tools/areas_report.py --config /config --apply --with-links   # и подсказки по связям

Если по имени комната не находится, скрипт смотрит на связи: соседние сущности того же
прибора, прибор с таким же названием, похожее имя у уже размещённой сущности.

Правило: зону ставим прибору, если у прибора её нет, — тогда её унаследуют все его
сущности; иначе пишем в саму сущность. Бэкап реестров делается всегда при --apply.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# Служебное: по этим словам и категориям зону не предлагаем — это не про комнату.
SERVICE_WORDS = (
    "rssi",
    "signal",
    "ssid",
    "battery",
    "batarei",
    "zariad",
    "uptime",
    "vremia_raboty",
    "firmware",
    "update",
    "mac",
    "memory",
    "cpu_usage",
    "load",
    "disk",
    "storage",
    "free",
    "ping",
    "duration",
    "restart_reason",
    "reset",
    "last_",
    "scene_history",
    "ustroistva",
    "device_temperature",
    "connection",
    "owntone",
    "backup",
    "message",
    "interval",
    "volume",
    "route",
    "next",
    "scheduled",
)
SERVICE_CATEGORIES = ("config", "diagnostic")
SERVICE_DOMAINS = (
    "button",
    "event",
    "update",
    "number",
    "select",
    "text",
    "time",
    "datetime",
    "image",
    "device_tracker",
    "zone",
    "person",
    "sun",
    "weather",
    "conversation",
    "tts",
    "stt",
    "assist_satellite",
    "automation",
    "script",
    "scene",
    "persistent_notification",
    "system_log",
    "input_boolean",
    "input_number",
    "input_select",
    "input_text",
    "input_datetime",
    "counter",
    "timer",
    "schedule",
    "notify",
    "tag",
    "ai_task",
    "todo",
    "calendar",
)
MIN_ROOT = 3
SUFFIX = re.compile(r"_\d+$")
# Общие слова: по ним комнату не угадываем, они есть у половины дома.
GENERIC_WORDS = (
    "light",
    "lamp",
    "svet",
    "sensor",
    "switch",
    "media",
    "player",
    "pleer",
    "nightlight",
    "nochni",
    "power",
    "pitanie",
    "button",
    "outlet",
    "rozetka",
    "plug",
    "smoke",
    "dym",
    "temperature",
    "humidity",
    "vlazhnost",
    "battery",
    "monitor",
    "clock",
    "indicator",
    "status",
    "level",
    "state",
    "value",
    "device",
    "main",
    "состояние",
    "sostoyanie",
    "sostoyaniye",
    "scheduled",
    "next",
)

TRANSLIT = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "е": "e",
        "ж": "zh",
        "з": "z",
        "и": "i",
        "й": "i",
        "к": "k",
        "л": "l",
        "м": "m",
        "н": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "kh",
        "ц": "ts",
        "ч": "ch",
        "ш": "sh",
        "щ": "shch",
        "ъ": "",
        "ы": "y",
        "ь": "",
        "э": "e",
        "ю": "iu",
        "я": "ia",
    }
)


def normalize(text: str) -> str:
    text = str(text or "").lower().replace("ё", "е")
    text = re.sub(r"[^\w\s]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


def skeleton(word: str) -> str:
    """Согласные корни слова: «спальня» и «spalnya» дают одно и то же."""
    kept = []
    for char in normalize(word).translate(TRANSLIT):
        if char.isalnum() and char not in "aeiouy":
            kept.append(char)
    return "".join(kept)


def words_of(*values: str) -> list[str]:
    result: list[str] = []
    for value in values:
        for word in re.split(r"[\s._\-/|,()]+", normalize(value)):
            if len(word) >= 3:
                result.append(word)
    return result


def area_index(areas: list[dict]) -> dict[str, set[str]]:
    """Ключи зон: согласные корни из названия и синонимов зоны."""
    index: dict[str, set[str]] = {}
    for area in areas:
        keys = {skeleton(area.get("name") or "")}
        for alias in area.get("aliases") or []:
            keys.add(skeleton(alias))
        index[area["id"]] = {key for key in keys if len(key) >= 2}
    return index


def matches(signal: str, key: str) -> bool:
    """Совпадение корней: точное — с двух букв («zl» = «zl»), по началу — с трёх."""
    if not signal or not key:
        return False
    if signal == key:
        return len(signal) >= 2
    if len(signal) < MIN_ROOT or len(key) < MIN_ROOT:
        return False
    return signal.startswith(key) or key.startswith(signal)


def is_service(entity: dict, domain: str) -> bool:
    if domain in SERVICE_DOMAINS:
        return True
    if entity.get("entity_category") in SERVICE_CATEGORIES:
        return True
    haystack = normalize(
        f"{entity.get('entity_id')} {entity.get('name') or ''} {entity.get('original_name') or ''}"
    )
    return any(word in haystack for word in SERVICE_WORDS)


def device_signals(device: dict | None) -> list[str]:
    if not device:
        return []
    return words_of(
        device.get("name_by_user") or "",
        device.get("name") or "",
        device.get("manufacturer") or "",
    )


GENERIC_ROOTS = {skeleton(word) for word in GENERIC_WORDS} - {""}


def is_generic(root: str) -> bool:
    """Общее слово: «ночник»/«nochni», «свет»/«svet» — комната по ним не угадывается."""
    return any(len(generic) >= 3 and (root.startswith(generic) or generic.startswith(root)) for generic in GENERIC_ROOTS)


def distinctive_signals(entity: dict) -> set[str]:
    """Корни слов, по которым можно узнать комнату: без общих слов и хвостов _2.

    Годятся только корни из трёх и более букв: «zl», «4d», «35l» совпадают случайно и
    тянут сущность в чужую комнату.
    """
    slug = SUFFIX.sub("", (entity.get("entity_id") or "").split(".", 1)[-1])
    roots = {
        skeleton(word)
        for word in words_of(
            entity.get("name") or "",
            entity.get("original_name") or "",
            slug,
        )
    }
    return {
        root
        for root in roots
        if root[:1].isalpha() and sum(char.isalpha() for char in root) >= 3 and not is_generic(root)
    }


def placed_map(entities, devices) -> dict[str, str]:
    """Кто уже в зоне: сама сущность или её прибор."""
    device_areas = {device["id"]: device.get("area_id") for device in devices}
    result: dict[str, str] = {}
    for entity in entities:
        if entity.get("disabled_by"):
            continue
        area_id = entity.get("area_id") or device_areas.get(entity.get("device_id"))
        if area_id:
            result[entity["entity_id"]] = area_id
    return result


def device_name_map(devices) -> dict[str, str]:
    """Корни названий приборов, у которых есть зона: слово из имени -> зона."""
    result: dict[str, str] = {}
    for device in devices:
        if not device.get("area_id") or device.get("disabled_by"):
            continue
        for word in words_of(device.get("name_by_user") or "", device.get("name") or ""):
            root = skeleton(word)
            if len(root) >= MIN_ROOT:
                result.setdefault(root, device["area_id"])
    return result


def by_device(entity: dict, placed: dict[str, str], entity_device: dict[str, str]) -> str | None:
    """У соседа по прибору зона есть — берём её."""
    device_id = entity.get("device_id")
    if not device_id:
        return None
    for other_id, other_device in entity_device.items():
        if other_device != device_id or other_id == entity["entity_id"]:
            continue
        area_id = placed.get(other_id)
        if area_id:
            return area_id
    return None


def by_device_name(entity: dict, device_names: dict[str, str]) -> str | None:
    """Имя сущности совпало с названием прибора, у которого есть зона."""
    hits = {device_names[root] for root in distinctive_signals(entity) if root in device_names}
    return hits.pop() if len(hits) == 1 else None


def by_similar_entity(entity: dict, placed: dict[str, str], entities_by_id) -> tuple[str, str] | None:
    """Имя похоже на уже размещённую сущность: «Телевизор» и «Телевизор в гостиной»."""
    signals = distinctive_signals(entity)
    if not signals:
        return None
    areas_hit: dict[str, str] = {}
    for entity_id, area_id in placed.items():
        other = entities_by_id.get(entity_id)
        if other is None:
            continue
        if signals & distinctive_signals(other):
            areas_hit.setdefault(area_id, entity_id)
    if len(areas_hit) == 1:
        area_id, source = areas_hit.popitem()
        return area_id, f"похоже на {source}"
    return None


def propose(entities, devices, areas) -> tuple[list, list, list, list, list]:
    """Разложить бездомные сущности: готово, по связям, спорно, неясно, служебное."""
    index = area_index(areas)
    area_names = {area["id"]: area.get("name") or area["id"] for area in areas}
    devices_by_id = {device["id"]: device for device in devices}
    entities_by_id = {entity["entity_id"]: entity for entity in entities}
    entity_device = {entity["entity_id"]: entity.get("device_id") for entity in entities}
    placed = placed_map(entities, devices)
    device_names = device_name_map(devices)
    ready: list[tuple[dict, str]] = []
    linked: list[tuple[dict, str, str]] = []
    ambiguous: list[tuple[dict, list[str]]] = []
    unknown: list[dict] = []
    service: list[dict] = []
    for entity in entities:
        if entity.get("disabled_by") or entity.get("area_id"):
            continue
        device = devices_by_id.get(entity.get("device_id"))
        if device is not None and device.get("area_id"):
            continue
        domain = (entity.get("entity_id") or "").split(".")[0]
        if is_service(entity, domain):
            service.append(entity)
            continue
        signal_words = words_of(
            entity.get("name") or "",
            entity.get("original_name") or "",
            (entity.get("entity_id") or "").split(".", 1)[-1],
            *device_signals(device),
        )
        signals = {skeleton(word) for word in signal_words}
        signals = {item for item in signals if len(item) >= 2}
        hits = [
            area_id
            for area_id, keys in index.items()
            if any(matches(signal, key) for signal in signals for key in keys)
        ]
        if len(hits) == 1:
            ready.append((entity, hits[0]))
            continue
        if len(hits) > 1:
            ambiguous.append((entity, [area_names[item] for item in hits]))
            continue
        area_id = by_device(entity, placed, entity_device)
        reason = "по прибору"
        if area_id is None:
            area_id = by_device_name(entity, device_names)
            reason = "по названию прибора"
        if area_id is None:
            similar = by_similar_entity(entity, placed, entities_by_id)
            if similar is not None:
                area_id, reason = similar
        if area_id is not None:
            linked.append((entity, area_id, reason))
            continue
        unknown.append(entity)
    return ready, linked, ambiguous, unknown, service


def report(ready, linked, ambiguous, unknown, service, areas) -> None:
    names = {area["id"]: area.get("name") or area["id"] for area in areas}
    print(f"готово к переносу (имя называет комнату): {len(ready)}")
    print(f"подсказки по связям: {len(linked)}")
    print(f"спорно (подходит несколько зон): {len(ambiguous)}")
    print(f"неясно (ни зоны, ни связи): {len(unknown)}")
    print(f"служебное (зона не нужна): {len(service)}")
    print("\n«неясно» по доменам:", dict(Counter(e["entity_id"].split(".")[0] for e in unknown).most_common(10)))

    by_area: dict[str, list[str]] = defaultdict(list)
    for entity, area_id in ready:
        by_area[names[area_id]].append(entity["entity_id"])
    print("\nГОТОВО К ПЕРЕНОСУ")
    for area_name, items in sorted(by_area.items(), key=lambda kv: -len(kv[1])):
        print(f"  {area_name}: {len(items)}")
        for entity_id in items[:6]:
            print(f"     {entity_id}")
        if len(items) > 6:
            print(f"     … ещё {len(items) - 6}")

    if linked:
        print("\nПОДСКАЗКИ ПО СВЯЗЯМ (ставятся только с --with-links)")
        for entity, area_id, reason in linked:
            print(f"  {entity['entity_id']:44} -> {names[area_id]:12} ({reason})")

    if ambiguous:
        print("\nСПОРНО — нужно решение глазами")
        for entity, area_names in ambiguous[:15]:
            print(f"  {entity['entity_id']:44} зоны: {', '.join(area_names)}")
        if len(ambiguous) > 15:
            print(f"  … ещё {len(ambiguous) - 15}")

    if unknown:
        print("\nНЕЯСНО — ни одно слово не совпало с зоной")
        for entity in unknown[:20]:
            name = entity.get("name") or entity.get("original_name") or ""
            print(f"  {entity['entity_id']:44} {name[:40]}")
        if len(unknown) > 20:
            print(f"  … ещё {len(unknown) - 20}")


def write_registries(storage: Path, entities_store: dict, devices_store: dict) -> None:
    for name, store in (("core.entity_registry", entities_store), ("core.device_registry", devices_store)):
        with open(storage / name, "w", encoding="utf-8") as handle:
            json.dump(store, handle, ensure_ascii=False, indent=2)


def apply(ready, devices, storage: Path, devices_store: dict, entities_store: dict) -> tuple[int, str]:
    stamp = time.strftime("%Y%m%dT%H%M%S")
    devices_by_id = {device["id"]: device for device in devices}
    entities_to_device = 0
    entities_direct = 0
    for entity, area_id in ready:
        device = devices_by_id.get(entity.get("device_id"))
        if device is not None and not device.get("area_id"):
            device["area_id"] = area_id
            entities_to_device += 1
        else:
            entity["area_id"] = area_id
            entities_direct += 1
    for name in ("core.entity_registry", "core.device_registry"):
        shutil.copy2(storage / name, storage / f"{name}.bak-areas-{stamp}")
    write_registries(storage, entities_store, devices_store)
    print(f"проставлено: приборам {entities_to_device}, сущностям напрямую {entities_direct}; бэкап с меткой {stamp}")
    return entities_to_device + entities_direct, stamp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="/config", help="папка конфигурации Home Assistant")
    parser.add_argument("--apply", action="store_true", help="записать зоны в реестры (HASS должен быть остановлен)")
    parser.add_argument("--csv", default="", help="куда сохранить полный список переносов")
    parser.add_argument(
        "--skip",
        action="append",
        default=[],
        help="не переносить сущности, в entity_id которых встречается подстрока (можно несколько)",
    )
    parser.add_argument(
        "--with-links",
        action="store_true",
        help="записать и подсказки по связям, а не только точные совпадения",
    )
    args = parser.parse_args(argv)

    storage = Path(args.config) / ".storage"
    if not storage.is_dir():
        print(f"не нашёл {storage}", file=sys.stderr)
        return 2
    area_store = json.load(open(storage / "core.area_registry", encoding="utf-8"))
    device_store = json.load(open(storage / "core.device_registry", encoding="utf-8"))
    entity_store = json.load(open(storage / "core.entity_registry", encoding="utf-8"))
    areas = area_store["data"]["areas"]
    devices = device_store["data"]["devices"]
    entities = entity_store["data"]["entities"]

    ready, linked, ambiguous, unknown, service = propose(entities, devices, areas)
    report(ready, linked, ambiguous, unknown, service, areas)

    assignments = list(ready)
    if args.with_links:
        assignments += [(entity, area_id) for entity, area_id, _ in linked]
    for pattern in args.skip:
        assignments = [item for item in assignments if pattern not in item[0]["entity_id"]]

    if args.csv:
        names = {area["id"]: area.get("name") or area["id"] for area in areas}
        with open(args.csv, "w", encoding="utf-8") as handle:
            handle.write("entity_id,area,reason\n")
            for entity, area_id in ready:
                handle.write(f"{entity['entity_id']},{names[area_id]},имя\n")
            for entity, area_id, reason in linked:
                handle.write(f"{entity['entity_id']},{names[area_id]},{reason}\n")
        print(f"\nполный список сохранён: {args.csv}")

    if not args.apply:
        print("\nэто только отчёт; чтобы записать зоны, запустите с --apply при остановленном HASS")
        return 0

    if not assignments:
        print("\nпереносить нечего")
        return 0
    apply(assignments, devices, storage, device_store, entity_store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
