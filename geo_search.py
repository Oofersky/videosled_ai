"""Street search (Nominatim) + shops (Overpass) within Kaliningrad oblast bounds."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

# same box as index.html KGD_BOUNDS
KGD_SOUTH, KGD_WEST = 54.3239, 19.4042
KGD_NORTH, KGD_EAST = 55.2996, 22.8864
USER_AGENT = "Videosled/1.0 (hackathon demo; local ops map)"

_search_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
_shops_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}
SEARCH_TTL = 300.0
SHOPS_TTL = 3600.0


def in_kgd_bounds(lat: float, lon: float) -> bool:
    return KGD_SOUTH <= lat <= KGD_NORTH and KGD_WEST <= lon <= KGD_EAST


def filter_kgd(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for it in items:
        try:
            lat, lon = float(it["lat"]), float(it["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if in_kgd_bounds(lat, lon):
            out.append(it)
    return out


def _http_get(url: str, *, timeout: float = 4.0) -> bytes:
    # short: Photon/Nominatim из Docker часто SSL/629 — не блокируем UI
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _http_post(url: str, body: str, *, timeout: float = 25.0) -> bytes:
    data = body.encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# City proper (tighter than oblast) — street search bias
CITY_SOUTH, CITY_WEST = 54.65, 20.35
CITY_NORTH, CITY_EAST = 54.78, 20.65


def _nominatim_rows(params: dict[str, Any]) -> list[dict[str, Any]]:
    url = f"https://nominatim.openstreetmap.org/search?{urllib.parse.urlencode(params)}"
    try:
        raw = json.loads(_http_get(url).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError, OSError):
        return []
    return raw if isinstance(raw, list) else []


def _photon_features(q: str, *, limit: int = 12) -> list[dict[str, Any]]:
    """Photon (Komoot) — основной геокодер; Nominatim из Docker часто 629."""
    query = (q or "").strip()
    if len(query) < 2:
        return []
    # без lang= — иначе Photon иногда 400; bbox = вся область
    params = {
        "q": query,
        "limit": str(max(1, min(limit, 20))),
        "bbox": f"{KGD_WEST},{KGD_SOUTH},{KGD_EAST},{KGD_NORTH}",
    }
    url = "https://photon.komoot.io/api/?" + urllib.parse.urlencode(params)
    try:
        raw = json.loads(_http_get(url).decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError, OSError):
        return []
    feats = raw.get("features") if isinstance(raw, dict) else None
    return feats if isinstance(feats, list) else []


def _photon_to_nominatim_shape(feat: dict[str, Any]) -> dict[str, Any] | None:
    """Привести Photon Feature к полям, которые ждёт _row_to_item."""
    props = feat.get("properties") if isinstance(feat.get("properties"), dict) else {}
    geom = feat.get("geometry") if isinstance(feat.get("geometry"), dict) else {}
    coords = geom.get("coordinates")
    if not isinstance(coords, (list, tuple)) or len(coords) < 2:
        return None
    try:
        lon, lat = float(coords[0]), float(coords[1])
    except (TypeError, ValueError):
        return None
    osm_key = str(props.get("osm_key") or "")
    osm_val = str(props.get("osm_value") or "")
    name = str(props.get("name") or props.get("street") or "").strip()
    street = str(props.get("street") or name).strip()
    hn = str(props.get("housenumber") or "").strip()
    city = str(
        props.get("city")
        or props.get("town")
        or props.get("village")
        or props.get("municipality")
        or ""
    ).strip()
    # highway / residential → улица
    cls = "highway" if osm_key in ("highway", "place") or osm_val in (
        "residential", "primary", "secondary", "tertiary", "living_street",
        "pedestrian", "unclassified", "service", "road", "street",
    ) else (osm_key or "place")
    typ = osm_val or ("house" if hn else "residential")
    display_parts = [p for p in (name or street, hn, city, "Калининградская область") if p]
    return {
        "place_id": f"photon:{props.get('osm_type', 'n')}:{props.get('osm_id', f'{lat},{lon}')}",
        "lat": str(lat),
        "lon": str(lon),
        "class": cls,
        "type": typ,
        "display_name": ", ".join(display_parts),
        "address": {
            "road": street or name,
            "house_number": hn or None,
            "city": city or None,
            "town": city or None,
            "village": city or None,
        },
    }


def _geocode_rows(queries: list[str], *, limit: int = 12) -> list[dict[str, Any]]:
    """Photon → Nominatim; оба часто недоступны — основной источник _local_street_items."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for q in queries[:3]:  # не жечь таймауты на длинном списке
        for feat in _photon_features(q, limit=limit):
            row = _photon_to_nominatim_shape(feat)
            if not row:
                continue
            pid = str(row.get("place_id") or "")
            if pid in seen:
                continue
            seen.add(pid)
            out.append(row)
        if len(out) >= limit:
            return out[:limit]
    for q in queries[:2]:
        rows = _nominatim_rows({
            "q": q,
            "format": "jsonv2",
            "addressdetails": 1,
            "limit": limit,
            "viewbox": f"{KGD_WEST},{KGD_NORTH},{KGD_EAST},{KGD_SOUTH}",
            "bounded": 0,
            "countrycodes": "ru",
        })
        for row in rows:
            pid = str(row.get("place_id") or "")
            if pid in seen:
                continue
            seen.add(pid)
            out.append(row)
        if len(out) >= limit:
            break
    return out[:limit]


_streets_kgd: list[dict[str, Any]] | None = None


def _load_streets_kgd() -> list[dict[str, Any]]:
    """Локальный индекс улиц области (data/streets_kgd.json, Overpass) — без Photon/Nominatim."""
    global _streets_kgd
    if _streets_kgd is not None:
        return _streets_kgd
    from pathlib import Path

    path = Path(__file__).resolve().parent / "data" / "streets_kgd.json"
    if not path.is_file():
        _streets_kgd = []
        return _streets_kgd
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _streets_kgd = []
        return _streets_kgd
    rows = data.get("streets") if isinstance(data, dict) else None
    _streets_kgd = rows if isinstance(rows, list) else []
    return _streets_kgd


def _name_core(s: str) -> str:
    t = re.sub(r"\s+", " ", (s or "").casefold()).strip()
    t = re.sub(r"\b(улица|проспект|переулок|площадь|бульвар|ул|пр|пер|пл)\.?\b", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _trigrams(s: str) -> set[str]:
    t = _name_core(s)
    if len(t) < 2:
        return set()
    pad = f" {t} "
    if len(pad) < 3:
        return {pad}
    return {pad[i : i + 3] for i in range(len(pad) - 2)}


def _tri_score(query: str, name: str) -> float:
    """0..1 Jaccard по триграммам + бонус за подстроку (опечатки: фрунзк→Фрунзе)."""
    q = _name_core(query)
    n = _name_core(name)
    if not q or not n:
        return 0.0
    if q == n:
        return 1.0
    if q in n or n in q:
        return 0.92
    tq, tn = _trigrams(q), _trigrams(n)
    if not tq or not tn:
        return 0.0
    return len(tq & tn) / len(tq | tn)


def _local_street_items(q_core: str, *, limit: int = 12) -> list[dict[str, Any]]:
    needle = normalize_street_query(q_core).casefold()
    if len(needle) < 2:
        return []
    # порог ниже для коротких запросов (3–4 буквы)
    min_score = 0.28 if len(_name_core(needle)) <= 4 else 0.34
    scored: list[tuple[float, dict[str, Any]]] = []
    seen: set[str] = set()
    for row in _load_streets_kgd():
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        score = _tri_score(needle, name)
        if score < min_score:
            continue
        try:
            lat, lon = float(row["lat"]), float(row["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if not in_kgd_bounds(lat, lon):
            continue
        nf = name.casefold()
        sk = f"{nf}|{round(lat, 3)}|{round(lon, 3)}"
        if sk in seen:
            continue
        seen.add(sk)
        city = _guess_city(lat, lon)
        label = format_address_label(name, None, city, lat=lat, lon=lon)
        scored.append((-score, {
            "id": f"local:{sk}",
            "label": label,
            "full_label": f"{name}, {city}",
            "lat": lat,
            "lon": lon,
            "type": "residential",
            "class": "highway",
            "kind": "street",
            "house_number": None,
            "road": name,
            "locality": city,
            "_score": score,
        }))
    scored.sort(key=lambda x: (x[0], x[1]["label"].casefold()))
    out: list[dict[str, Any]] = []
    seen_name: set[str] = set()
    for _, it in scored:
        key = (it.get("road") or "").casefold()
        if key in seen_name:
            prev = next(p for p in out if (p.get("road") or "").casefold() == key)
            if abs(prev["lat"] - it["lat"]) < 0.05 and abs(prev["lon"] - it["lon"]) < 0.08:
                continue
            it = dict(it)
            it["id"] = it["id"] + ":alt"
        else:
            seen_name.add(key)
        it.pop("_score", None)
        out.append(it)
        if len(out) >= limit:
            break
    return out


_houses_by_core: dict[str, list[dict[str, Any]]] | None = None


def _load_houses_index() -> dict[str, list[dict[str, Any]]]:
    """Индекс домов области: core(улица) → [{street,house,lat,lon,city}, …]."""
    global _houses_by_core
    if _houses_by_core is not None:
        return _houses_by_core
    from pathlib import Path

    path = Path(__file__).resolve().parent / "data" / "houses_kgd.json"
    idx: dict[str, list[dict[str, Any]]] = {}
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            rows = data.get("houses") if isinstance(data, dict) else None
            for row in rows or []:
                street = str(row.get("street") or "").strip()
                hn = str(row.get("house") or "").strip()
                if not street or not hn:
                    continue
                try:
                    lat, lon = float(row["lat"]), float(row["lon"])
                except (KeyError, TypeError, ValueError):
                    continue
                if not in_kgd_bounds(lat, lon):
                    continue
                core = _name_core(street)
                if not core:
                    continue
                idx.setdefault(core, []).append({
                    "street": street,
                    "house": hn,
                    "lat": lat,
                    "lon": lon,
                    "city": (str(row.get("city") or "").strip() or None),
                })
        except (OSError, json.JSONDecodeError):
            idx = {}
    _houses_by_core = idx
    return _houses_by_core


def _house_num_match(want: str, got: str) -> bool:
    w, g = want.casefold().strip(), got.casefold().strip()
    if not w or not g:
        return False
    if w == g:
        return True
    # «4» → «4а», но не «40»
    return g.startswith(w) and (len(g) == len(w) or not g[len(w)].isdigit())


def _local_house_items(
    q_core: str,
    *,
    house: str | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    needle = normalize_street_query(q_core).casefold()
    if len(needle) < 2:
        return []
    min_score = 0.28 if len(_name_core(needle)) <= 4 else 0.34
    index = _load_houses_index()
    ranked: list[tuple[float, str]] = []
    for core in index:
        sc = _tri_score(needle, core)
        if sc >= min_score:
            ranked.append((sc, core))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for sc, core in ranked[:6]:
        for row in index[core]:
            hn = row["house"]
            if house and not _house_num_match(house, hn):
                continue
            city = row.get("city") or _guess_city(row["lat"], row["lon"])
            key = f"{row['street'].casefold()}|{hn.casefold()}|{city.casefold()}"
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "id": f"osm-house:{key}",
                "label": format_address_label(row["street"], hn, city, lat=row["lat"], lon=row["lon"]),
                "full_label": f"{row['street']}, {hn}, {city}",
                "lat": row["lat"],
                "lon": row["lon"],
                "type": "house",
                "class": "place",
                "kind": "house",
                "house_number": hn,
                "road": row["street"],
                "locality": city,
                "_score": sc,
            })
            if len(out) >= limit * 3:
                break
        if len(out) >= limit * 3:
            break
    out.sort(key=lambda it: (-float(it.get("_score") or 0), _house_sort_key(it)))
    for it in out:
        it.pop("_score", None)
    return out[:limit]


_HOUSE_RE = re.compile(
    r"^(?P<street>.+?)[,\s]+(?P<house>\d+[A-Za-zА-Яа-я]?(/?\d+[A-Za-zА-Яа-я]?)?)\s*$",
    re.U,
)


# (?=\s|,|$) — точка после «пр.» не word-boundary, обычный \b её отрезает
_ABBR = (
    (re.compile(r"(?<!\w)просп\.?(?=\s|,|$)", re.I), "проспект"),
    (re.compile(r"(?<!\w)пр\.?(?=\s|,|$)", re.I), "проспект"),
    (re.compile(r"(?<!\w)ул\.?(?=\s|,|$)", re.I), "улица"),
    (re.compile(r"(?<!\w)пер\.?(?=\s|,|$)", re.I), "переулок"),
    (re.compile(r"(?<!\w)пл\.?(?=\s|,|$)", re.I), "площадь"),
    (re.compile(r"(?<!\w)б-р(?=\s|,|$)", re.I), "бульвар"),
    (re.compile(r"(?<!\w)бул\.?(?=\s|,|$)", re.I), "бульвар"),
)


def normalize_street_query(q: str) -> str:
    s = (q or "").strip()
    s = re.sub(r",?\s*калининград(ская\s+область)?\s*$", "", s, flags=re.I).strip() or s
    for rx, full in _ABBR:
        s = rx.sub(full, s)
    return re.sub(r"\s+", " ", s).strip(" ,")


def split_street_house(q: str) -> tuple[str, str | None]:
    """«Ленинский пр. 30» / «ул. Мира, 20» → (street, house|None)."""
    raw = normalize_street_query(q)
    m = _HOUSE_RE.match(raw)
    if not m:
        return raw, None
    street = (m.group("street") or "").strip(" ,")
    house = (m.group("house") or "").strip()
    if len(street) < 2 or not house:
        return raw, None
    return street, house

def _locality(addr: dict[str, Any]) -> str:
    for k in ("city", "town", "village", "municipality", "suburb", "hamlet"):
        v = str(addr.get(k) or "").strip()
        if v:
            return v
    return ""


def _guess_city(lat: float | None = None, lon: float | None = None) -> str:
    if lat is not None and lon is not None:
        try:
            if CITY_SOUTH <= float(lat) <= CITY_NORTH and CITY_WEST <= float(lon) <= CITY_EAST:
                return "Калининград"
        except (TypeError, ValueError):
            pass
    return "Калининград"


def format_address_label(
    road: str,
    house: str | None = None,
    city: str | None = None,
    *,
    lat: float | None = None,
    lon: float | None = None,
) -> str:
    """«Ул. Фрунзе, 4, Калининград» — единый формат подсказок."""
    name = re.sub(r"\s+", " ", (road or "").strip())
    prefix = "Ул."
    core = name
    lead = re.match(
        r"^(улица|ул\.?|проспект|просп\.?|пр\.?|переулок|пер\.?|площадь|пл\.?|бульвар|б-?р\.?)\s+(.+)$",
        name,
        re.I,
    )
    trail = re.match(
        r"^(.+?)\s+(улица|проспект|переулок|площадь|бульвар)$",
        name,
        re.I,
    )
    street_bit = ""
    if lead:
        typ, core = lead.group(1).casefold(), lead.group(2).strip()
        if typ.startswith(("просп", "пр")) and not typ.startswith("пере"):
            prefix = "Пр."
        elif typ.startswith("пер"):
            prefix = "Пер."
        elif typ.startswith("пл"):
            prefix = "Пл."
        elif typ.startswith("бул") or typ.startswith("б-"):
            prefix = "Бул."
        else:
            prefix = "Ул."
        street_bit = f"{prefix} {core[:1].upper() + core[1:]}" if core else ""
    elif trail:
        core, typ = trail.group(1).strip(), trail.group(2).casefold()
        core = core[:1].upper() + core[1:] if core else core
        if typ.startswith("просп"):
            street_bit = f"{core} пр."
        elif typ.startswith("пере"):
            street_bit = f"{core} пер."
        elif typ.startswith("площ"):
            street_bit = f"{core} пл."
        elif typ.startswith("бул"):
            street_bit = f"{core} бул."
        else:
            street_bit = f"Ул. {core}"
    else:
        core = core[:1].upper() + core[1:] if core else core
        street_bit = f"{prefix} {core}" if core else ""
    if not street_bit:
        return ""
    parts = [street_bit]
    hn = str(house or "").strip()
    if hn:
        parts.append(hn)
    loc = (city or "").strip() or _guess_city(lat, lon)
    if loc and loc.casefold() not in ", ".join(parts).casefold():
        parts.append(loc)
    return ", ".join(parts)


def _short_address(addr: dict[str, Any], *, house: str | None = None, with_locality: bool = True) -> str:
    road = (
        addr.get("road")
        or addr.get("pedestrian")
        or addr.get("residential")
        or addr.get("suburb")
        or ""
    )
    hn = house or addr.get("house_number") or ""
    loc = _locality(addr) if with_locality else ""
    return format_address_label(str(road), str(hn) if hn else None, loc or None)


def _row_to_item(row: dict[str, Any], query: str, *, want_house: str | None = None) -> dict[str, Any] | None:
    try:
        lat, lon = float(row["lat"]), float(row["lon"])
    except (KeyError, TypeError, ValueError):
        return None
    addr = row.get("address") if isinstance(row.get("address"), dict) else {}
    cls = str(row.get("class") or "")
    typ = str(row.get("type") or "")
    hn = str(addr.get("house_number") or "").strip()
    short = _short_address(
        addr,
        house=want_house if (want_house and hn.casefold() == want_house.casefold()) else None,
    )
    if not short:
        # fallback: first chunks of display_name («…, 30, Ленинский…» → keep useful part)
        parts = [p.strip() for p in str(row.get("display_name") or query).split(",") if p.strip()]
        short = ", ".join(parts[:3]) if parts else query
    is_highway = cls in ("highway",) or typ in (
        "residential", "primary", "secondary", "tertiary", "living_street",
        "pedestrian", "unclassified", "service", "road", "street",
    )
    kind = "house" if hn else ("street" if is_highway or cls in ("place", "highway") else "place")
    road = str(addr.get("road") or addr.get("pedestrian") or "").strip() or None
    return {
        "id": str(row.get("place_id") or f"{lat},{lon}"),
        "label": short,
        "full_label": str(row.get("display_name") or short),
        "lat": lat,
        "lon": lon,
        "type": typ or cls,
        "class": cls,
        "kind": kind,
        "house_number": hn or None,
        "road": road,
        "locality": _locality(addr) or None,
    }


def _dedupe_addresses(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One pin per road+house; streets collapse by road name."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for it in items:
        road = (it.get("road") or it.get("label") or "").casefold()
        hn = (it.get("house_number") or "").casefold()
        key = f"{road}|{hn}" if hn else f"street:{road}"
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def _street_tokens(q: str) -> set[str]:
    s = normalize_street_query(q).casefold()
    s = re.sub(r"\b(улица|проспект|переулок|площадь|бульвар|калининград)\b", " ", s)
    return {t for t in re.split(r"[\s,./]+", s) if len(t) >= 2}


def _catalog_houses(street_q: str) -> list[dict[str, Any]]:
    """Дома с номерами из реестра камер — сразу в подсказках поиска."""
    from pathlib import Path

    path = Path(__file__).resolve().parent / "data" / "cameras.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    want = _street_tokens(street_q)
    if not want:
        return []
    out: list[dict[str, Any]] = []
    for cam in data.get("cameras") or []:
        addr = str(cam.get("address") or cam.get("name") or "")
        street_part, house = split_street_house(
            re.sub(r"^калининград(ская\s+область)?\s*,\s*", "", addr, flags=re.I)
        )
        if not house:
            continue
        tokens = _street_tokens(street_part)
        # пересечение слов («Ленинский», «Мира») — хватает для подсказок
        if not tokens or not (want & tokens):
            continue
        try:
            lat, lon = float(cam["lat"]), float(cam["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        road = normalize_street_query(street_part) or street_part
        city = _guess_city(lat, lon)
        label = format_address_label(road, house, city, lat=lat, lon=lon)
        out.append({
            "id": f"cam-addr:{cam.get('id')}",
            "label": label,
            "full_label": addr,
            "lat": lat,
            "lon": lon,
            "type": "catalog",
            "class": "address",
            "kind": "house",
            "house_number": house,
            "road": road,
            "locality": city,
        })
    return _dedupe_addresses(out)


def _house_sort_key(it: dict[str, Any]) -> tuple:
    hn = str(it.get("house_number") or "")
    m = re.match(r"(\d+)", hn)
    return (int(m.group(1)) if m else 10**9, hn, it.get("label") or "")


def search_streets(q: str, *, limit: int = 8) -> list[dict[str, Any]]:
    """Streets and house numbers in Kaliningrad (Nominatim), oblast-bounded."""
    query = (q or "").strip()
    if len(query) < 2:
        return []
    key = query.casefold()
    now = time.monotonic()
    hit = _search_cache.get(key)
    if hit and now - hit[0] < SEARCH_TTL:
        return hit[1][:limit]

    street, house = split_street_house(query)
    q_core = street if house else (
        re.sub(r",?\s*калининград(ская\s+область)?\s*$", "", query, flags=re.I).strip() or query
    )

    seen: set[str] = set()
    items: list[dict[str, Any]] = []

    def _add(rows: list[dict[str, Any]]) -> None:
        for row in rows:
            it = _row_to_item(row, query, want_house=house)
            if not it or not in_kgd_bounds(it["lat"], it["lon"]):
                continue
            if house:
                hn = (it.get("house_number") or "").casefold()
                # keep house hits; allow street-only only if nothing with number yet
                if hn and hn != house.casefold():
                    continue
            if it["id"] in seen:
                continue
            seen.add(it["id"])
            items.append(it)

    if house:
        for it in _local_house_items(q_core, house=house, limit=16):
            if it["id"] not in seen:
                seen.add(it["id"])
                items.append(it)
        for it in _catalog_houses(q_core):
            if not _house_num_match(house, str(it.get("house_number") or "")):
                continue
            if it["id"] in seen or not in_kgd_bounds(it["lat"], it["lon"]):
                continue
            it = dict(it)
            it["label"] = format_address_label(
                it.get("road") or "", it.get("house_number"),
                it.get("locality") or _guess_city(it["lat"], it["lon"]),
                lat=it["lat"], lon=it["lon"],
            )
            it["kind"] = "house"
            seen.add(it["id"])
            items.append(it)
        if not items:
            queries = [
                f"{q_core} {house} Калининград",
                f"улица {q_core} {house} Калининград",
            ]
            _add(_geocode_rows(queries, limit=8))
        with_house = [it for it in items if it.get("house_number")]
        for it in with_house:
            road = it.get("road") or (it.get("label") or "").split(",")[0].strip()
            it["road"] = road or it.get("road")
            it["label"] = format_address_label(
                road, it.get("house_number") or house,
                it.get("locality") or _guess_city(it.get("lat"), it.get("lon")),
                lat=it.get("lat"), lon=it.get("lon"),
            ) or it["label"]
            it["kind"] = "house"
        items = _dedupe_addresses(with_house or items)
        items.sort(key=_house_sort_key)
    else:
        # улица (триграммы) + дома с этой улицы из OSM-индекса
        for it in _local_street_items(q_core, limit=4):
            if it["id"] not in seen:
                seen.add(it["id"])
                items.append(it)
        for it in _local_house_items(q_core, limit=24):
            if it["id"] not in seen:
                seen.add(it["id"])
                items.append(it)
        for it in _catalog_houses(q_core):
            if it["id"] not in seen and in_kgd_bounds(it["lat"], it["lon"]):
                seen.add(it["id"])
                items.append(it)
        if not items:
            _add(_geocode_rows([f"{q_core} Калининград", f"улица {q_core}"], limit=8))
        streets = [it for it in items if it.get("kind") == "street" and not it.get("house_number")]
        houses = [it for it in items if it.get("house_number")]
        for it in streets:
            road = it.get("road") or it.get("label") or ""
            it["label"] = format_address_label(
                road, None, it.get("locality") or _guess_city(it.get("lat"), it.get("lon")),
                lat=it.get("lat"), lon=it.get("lon"),
            ) or it["label"]
        for it in houses:
            road = it.get("road") or (it.get("label") or "").split(",")[0].strip()
            it["road"] = road or it.get("road")
            it["label"] = format_address_label(
                road, str(it.get("house_number")),
                it.get("locality") or _guess_city(it.get("lat"), it.get("lon")),
                lat=it.get("lat"), lon=it.get("lon"),
            ) or it["label"]
            it["kind"] = "house"
        houses = _dedupe_addresses(houses)
        # Калининград выше прочих НП с той же улицей
        houses.sort(key=lambda it: (
            0 if "калининград" in (it.get("locality") or "").casefold() else 1,
            *_house_sort_key(it),
        ))
        # одна строка улицы + дома
        street_one: list[dict[str, Any]] = []
        seen_st: set[str] = set()
        for it in streets:
            rk = (it.get("road") or "").casefold()
            if rk in seen_st:
                continue
            seen_st.add(rk)
            street_one.append(it)
            if len(street_one) >= 1:
                break
        items = street_one + houses[:18]
    items = filter_kgd(items)[: max(limit, 20)]
    _search_cache[key] = (now, items)
    return items


def _default_bbox() -> tuple[float, float, float, float]:
    return (KGD_SOUTH, KGD_WEST, KGD_NORTH, KGD_EAST)


def _parse_bbox(bbox: str | None) -> tuple[float, float, float, float]:
    if not bbox:
        return _default_bbox()
    parts = [p.strip() for p in bbox.split(",")]
    if len(parts) != 4:
        return _default_bbox()
    try:
        south, west, north, east = (float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]))
    except ValueError:
        return _default_bbox()
    # clamp to oblast
    south = max(south, KGD_SOUTH)
    west = max(west, KGD_WEST)
    north = min(north, KGD_NORTH)
    east = min(east, KGD_EAST)
    if south >= north or west >= east:
        return _default_bbox()
    return south, west, north, east


def nearby_alt_sources(lat: float, lon: float, *, radius_m: int = 120) -> list[dict[str, Any]]:
    """OSM shop/school/etc near a point — tips for official requests, not live camera feeds."""
    if not in_kgd_bounds(lat, lon):
        return []
    # rough bbox ~radius
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * max(0.2, abs(__import__("math").cos(__import__("math").radians(lat)))))
    south, west, north, east = lat - dlat, lon - dlon, lat + dlat, lon + dlon
    ql = (
        f"[out:json][timeout:15];("
        f"node[\"shop\"]({south},{west},{north},{east});"
        f"node[\"amenity\"~\"school|kindergarten|college|university|hospital|bank|pharmacy\"]({south},{west},{north},{east});"
        f"node[\"building\"=\"retail\"]({south},{west},{north},{east});"
        f");out body 30;"
    )
    body = urllib.parse.urlencode({"data": ql})
    raw: dict[str, Any] | None = None
    for url in (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ):
        try:
            raw = json.loads(_http_post(url, body, timeout=18).decode("utf-8"))
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError):
            continue
    if not raw:
        return []
    out: list[dict[str, Any]] = []
    for el in raw.get("elements") or []:
        tags = el.get("tags") or {}
        if "lat" not in el or "lon" not in el:
            continue
        kind = tags.get("shop") or tags.get("amenity") or tags.get("building") or "poi"
        name = tags.get("name") or tags.get("brand") or f"Объект ({kind})"
        out.append({
            "id": f"{el.get('type')}/{el.get('id')}",
            "name": str(name),
            "kind": str(kind),
            "lat": float(el["lat"]),
            "lon": float(el["lon"]),
            "note": "Потенциальный дополнительный источник — только для официального запроса оператором",
            "status": "unverified",
        })
    return filter_kgd(out)[:20]


def fetch_shops(bbox: str | None = None, *, limit: int = 400) -> list[dict[str, Any]]:
    south, west, north, east = _parse_bbox(bbox)
    cache_key = f"{south:.4f},{west:.4f},{north:.4f},{east:.4f}"
    now = time.monotonic()
    hit = _shops_cache.get(cache_key)
    if hit and now - hit[0] < SHOPS_TTL:
        return hit[1][:limit]

    # Overpass QL: shop nodes/ways with centers
    ql = (
        f"[out:json][timeout:20];"
        f"("
        f"node[\"shop\"]({south},{west},{north},{east});"
        f"way[\"shop\"]({south},{west},{north},{east});"
        f");"
        f"out center tags {limit};"
    )
    body = urllib.parse.urlencode({"data": ql})
    urls = (
        "https://overpass-api.de/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    )
    raw: dict[str, Any] | None = None
    for url in urls:
        try:
            raw = json.loads(_http_post(url, body).decode("utf-8"))
            break
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, UnicodeDecodeError):
            continue
    if not raw:
        return []

    items: list[dict[str, Any]] = []
    for el in raw.get("elements") or []:
        tags = el.get("tags") or {}
        shop = tags.get("shop")
        if not shop:
            continue
        if "lat" in el and "lon" in el:
            lat, lon = float(el["lat"]), float(el["lon"])
        else:
            center = el.get("center") or {}
            if "lat" not in center or "lon" not in center:
                continue
            lat, lon = float(center["lat"]), float(center["lon"])
        name = tags.get("name") or tags.get("brand") or f"Магазин ({shop})"
        items.append({
            "id": f"{el.get('type', 'n')}/{el.get('id')}",
            "name": str(name),
            "lat": lat,
            "lon": lon,
            "shop": str(shop),
        })
    items = filter_kgd(items)[:limit]
    _shops_cache[cache_key] = (now, items)
    return items
