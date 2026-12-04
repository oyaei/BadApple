"""Configuration, region presets, and Google Maps <-> OSM query catalog."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping


VIEWPORT_W = 960
VIEWPORT_H = 720
SIDEBAR_W = 488
WINDOW_W = SIDEBAR_W + VIEWPORT_W  # 1448: left 488px UI + right 960x720 (4:3) map
WINDOW_H = VIEWPORT_H
GRID_W = 32
GRID_H = 24
CELL_PX = 30  # 960 / 32 == 720 / 24 == 30

DEFAULT_FPS = 10.0
DEFAULT_POLARITY = "white"
DEFAULT_DEDUP_THRESHOLD = 0.005
DEFAULT_ZOOMS = [11, 12, 13, 14, 15]

EMPTY_MAP_COORDS = (31.5, 142.5, 10)  # Pacific Ocean south-east of Tokyo

PROJECT_DIR = Path(__file__).resolve().parent
REPO_ROOT = PROJECT_DIR.parent
DEFAULT_VIDEO_PATH = REPO_ROOT / "badapple.webm"
DEFAULT_DATA_DIR = PROJECT_DIR / "data"
DEFAULT_WORK_DIR = PROJECT_DIR / "work"

REGIONS: dict[str, str] = {
    "japan": "https://download.geofabrik.de/asia/japan-latest.osm.pbf",
    "kanto": "https://download.geofabrik.de/asia/japan/kanto-latest.osm.pbf",
    "kansai": "https://download.geofabrik.de/asia/japan/kansai-latest.osm.pbf",
    "chubu": "https://download.geofabrik.de/asia/japan/chubu-latest.osm.pbf",
    "kyushu": "https://download.geofabrik.de/asia/japan/kyushu-latest.osm.pbf",
    "hokkaido": "https://download.geofabrik.de/asia/japan/hokkaido-latest.osm.pbf",
}


TagPredicate = Callable[[Mapping[str, str]], bool]


@dataclass(frozen=True)
class QuerySpec:
    """Maps a Google Maps search query string to an OSM tag/name predicate."""

    key: str
    query: str
    relevant_keys: tuple[str, ...]
    predicate: TagPredicate = field(repr=False)


def _name_contains(tags: Mapping[str, str], *needles: str) -> bool:
    for k in ("name", "name:ja", "name:en", "brand", "brand:ja", "brand:en", "operator"):
        val = tags.get(k)
        if not val:
            continue
        low = val.lower()
        for n in needles:
            if n in low:
                return True
    return False


def _cuisine_contains(tags: Mapping[str, str], *needles: str) -> bool:
    c = tags.get("cuisine", "").lower()
    if not c:
        return False
    return any(n in c for n in needles)


QUERY_SPECS: tuple[QuerySpec, ...] = (
    # Convenience & chains
    QuerySpec(
        key="convenience",
        query="コンビニ",
        relevant_keys=("shop",),
        predicate=lambda t: t.get("shop") == "convenience",
    ),
    QuerySpec(
        key="seven_eleven",
        query="セブンイレブン",
        relevant_keys=("shop", "name", "brand"),
        predicate=lambda t: t.get("shop") == "convenience"
        and _name_contains(t, "セブン", "7-eleven", "seven-eleven", "7eleven"),
    ),
    QuerySpec(
        key="lawson",
        query="ローソン",
        relevant_keys=("shop", "name", "brand"),
        predicate=lambda t: t.get("shop") == "convenience"
        and _name_contains(t, "ローソン", "lawson"),
    ),
    QuerySpec(
        key="familymart",
        query="ファミリーマート",
        relevant_keys=("shop", "name", "brand"),
        predicate=lambda t: t.get("shop") == "convenience"
        and _name_contains(t, "ファミリーマート", "ファミマ", "familymart", "family mart"),
    ),
    QuerySpec(
        key="starbucks",
        query="スターバックス",
        relevant_keys=("amenity", "name", "brand"),
        predicate=lambda t: t.get("amenity") in ("cafe", "fast_food")
        and _name_contains(t, "スターバックス", "starbucks"),
    ),
    QuerySpec(
        key="mcdonalds",
        query="マクドナルド",
        relevant_keys=("amenity", "name", "brand"),
        predicate=lambda t: t.get("amenity") in ("fast_food", "restaurant")
        and _name_contains(t, "マクドナルド", "mcdonald"),
    ),
    # Dining
    QuerySpec(
        key="restaurant",
        query="レストラン",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "restaurant",
    ),
    QuerySpec(
        key="cafe",
        query="カフェ",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "cafe",
    ),
    QuerySpec(
        key="fast_food",
        query="ファストフード",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "fast_food",
    ),
    QuerySpec(
        key="izakaya",
        query="居酒屋",
        relevant_keys=("amenity", "cuisine", "name"),
        predicate=lambda t: (
            t.get("amenity") in ("bar", "pub", "izakaya")
            or (
                t.get("amenity") == "restaurant"
                and (_cuisine_contains(t, "izakaya", "yakitori") or _name_contains(t, "居酒屋"))
            )
        ),
    ),
    QuerySpec(
        key="ramen",
        query="ラーメン",
        relevant_keys=("amenity", "cuisine", "name"),
        predicate=lambda t: t.get("amenity") in ("restaurant", "fast_food")
        and (_cuisine_contains(t, "ramen", "noodle") or _name_contains(t, "ラーメン", "らーめん", "麺")),
    ),
    QuerySpec(
        key="bakery",
        query="パン屋",
        relevant_keys=("shop",),
        predicate=lambda t: t.get("shop") == "bakery",
    ),
    # Public & infrastructure (high OSM <-> Google Maps parity)
    QuerySpec(
        key="park",
        query="公園",
        relevant_keys=("leisure",),
        predicate=lambda t: t.get("leisure") in ("park", "playground"),
    ),
    QuerySpec(
        key="school",
        query="学校",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "school",
    ),
    QuerySpec(
        key="post_office",
        query="郵便局",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "post_office",
    ),
    QuerySpec(
        key="station",
        query="駅",
        relevant_keys=("railway", "station"),
        predicate=lambda t: t.get("railway") in ("station", "halt")
        and t.get("station") != "subway"
        or t.get("railway") == "station",
    ),
    QuerySpec(
        key="hospital",
        query="病院",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") in ("hospital", "clinic"),
    ),
    QuerySpec(
        key="dentist",
        query="歯医者",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "dentist",
    ),
    QuerySpec(
        key="pharmacy",
        query="薬局",
        relevant_keys=("amenity", "shop"),
        predicate=lambda t: t.get("amenity") == "pharmacy" or t.get("shop") == "chemist",
    ),
    QuerySpec(
        key="bank",
        query="銀行",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "bank",
    ),
    QuerySpec(
        key="parking",
        query="駐車場",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "parking",
    ),
    QuerySpec(
        key="gas_station",
        query="ガソリンスタンド",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "fuel",
    ),
    QuerySpec(
        key="library",
        query="図書館",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "library",
    ),
    QuerySpec(
        key="police",
        query="交番",
        relevant_keys=("amenity",),
        predicate=lambda t: t.get("amenity") == "police",
    ),
    QuerySpec(
        key="bus_stop",
        query="バス停",
        relevant_keys=("highway",),
        predicate=lambda t: t.get("highway") == "bus_stop",
    ),
    # Culture, tourism & retail
    QuerySpec(
        key="shrine",
        query="神社",
        relevant_keys=("amenity", "religion"),
        predicate=lambda t: t.get("amenity") == "place_of_worship" and t.get("religion") == "shinto",
    ),
    QuerySpec(
        key="temple",
        query="寺",
        relevant_keys=("amenity", "religion"),
        predicate=lambda t: t.get("amenity") == "place_of_worship" and t.get("religion") == "buddhist",
    ),
    QuerySpec(
        key="hotel",
        query="ホテル",
        relevant_keys=("tourism",),
        predicate=lambda t: t.get("tourism") in ("hotel", "guest_house", "motel"),
    ),
    QuerySpec(
        key="supermarket",
        query="スーパー",
        relevant_keys=("shop",),
        predicate=lambda t: t.get("shop") == "supermarket",
    ),
    QuerySpec(
        key="hairdresser",
        query="美容室",
        relevant_keys=("shop",),
        predicate=lambda t: t.get("shop") == "hairdresser",
    ),
    QuerySpec(
        key="bookstore",
        query="書店",
        relevant_keys=("shop",),
        predicate=lambda t: t.get("shop") == "books",
    ),
    QuerySpec(
        key="onsen",
        query="温泉",
        relevant_keys=("amenity", "natural"),
        predicate=lambda t: t.get("amenity") == "public_bath" or t.get("natural") == "hot_spring",
    ),
    QuerySpec(
        key="gym",
        query="ジム",
        relevant_keys=("leisure",),
        predicate=lambda t: t.get("leisure") in ("fitness_centre", "sports_centre"),
    ),
)

ALL_RELEVANT_KEYS: frozenset[str] = frozenset(
    k for spec in QUERY_SPECS for k in spec.relevant_keys
)
