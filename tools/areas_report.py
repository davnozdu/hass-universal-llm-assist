#!/usr/bin/env python3
"""Разбор сущностей без зоны: скрипт для любого дома, ничего не знает про конкретные комнаты.

Зоны и их синонимы берёт из реестра зон, названия приборов — из реестров устройств и
сущностей. Совпадение ищет по согласным корням слов, поэтому «Спальня» находит
«spalnia», «Спальня Температура» и «Увлажнитель спальня Temperature», не требуя списка
комнат внутри скрипта.

Запуск (при --apply Home Assistant должен быть остановлен):

    python tools/areas_report.py --config /config            # только отчёт
    python tools/areas_report.py --config /config --apply    # проставить зоны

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
)
MIN_ROOT = 3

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


def propose(entities, devices, areas) -> tuple[list, list, list, list]:
    """Разложить сущности без зоны на: готово, спорно, неясно, служебное."""
    index = area_index(areas)
    area_names = {area["id"]: area.get("name") or area["id"] for area in areas}
    devices_by_id = {device["id"]: device for device in devices}
    ready: list[tuple[dict, str]] = []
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
        elif len(hits) > 1:
            ambiguous.append((entity, [area_names[item] for item in hits]))
        else:
            unknown.append(entity)
    return ready, ambiguous, unknown, service


def report(ready, ambiguous, unknown, service, areas) -> None:
    names = {area["id"]: area.get("name") or area["id"] for area in areas}
    print(f"готово к переносу: {len(ready)}")
    print(f"спорно (подходит несколько зон): {len(ambiguous)}")
    print(f"неясно (ни одна зона не совпала): {len(unknown)}")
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
    parser.add_argument("--csv", default="", help="куда сохранить полный список готовых к переносу")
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

    ready, ambiguous, unknown, service = propose(entities, devices, areas)
    report(ready, ambiguous, unknown, service, areas)

    if args.csv:
        names = {area["id"]: area.get("name") or area["id"] for area in areas}
        with open(args.csv, "w", encoding="utf-8") as handle:
            handle.write("entity_id,area\n")
            for entity, area_id in ready:
                handle.write(f"{entity['entity_id']},{names[area_id]}\n")
        print(f"\nполный список сохранён: {args.csv}")

    if not args.apply:
        print("\nэто только отчёт; чтобы записать зоны, запустите с --apply при остановленном HASS")
        return 0

    apply(ready, devices, storage, device_store, entity_store)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
