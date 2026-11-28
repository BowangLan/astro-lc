import json
import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from time import monotonic, sleep
from typing import Any
from uuid import uuid4

import requests
from astropy.coordinates import SkyCoord
from astropy.time import Time

RESOLVER_URL = "https://mastresolver.stsci.edu/Santa-war/query"
MAST_INVOKE_URL = "https://mast.stsci.edu/api/v0/invoke"
# Lightkurve 2.6.0's 0.0001 arcsecond cone, serialized in degrees.
CONE_RADIUS_DEGREES = 2.777777777777778e-08
QUERY_TIMEOUT = 600
logger = logging.getLogger(__name__)


class MastResponseError(OSError):
    """MAST returned an error or an unexpected response."""


@dataclass(frozen=True)
class TesscutObservation:
    sequence_number: int
    year: int | None
    exptime_seconds: float | None

    @property
    def mission(self) -> str:
        return f"TESS Sector {self.sequence_number:02d}"


@dataclass(frozen=True)
class TesscutLookup:
    target_name: str
    coordinates: SkyCoord
    observations: tuple[TesscutObservation, ...]


def _response_json(response: requests.Response) -> dict[str, Any]:
    if response.status_code == 504:
        raise TimeoutError("MAST returned a gateway timeout.")
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict):
        raise MastResponseError("Expected a MAST JSON object.")
    return payload


def _response_rows(payload: dict[str, Any], field: str) -> list[dict[str, Any]]:
    rows = payload.get(field)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise MastResponseError(f"Expected an array of objects in MAST response field {field}.")
    return rows


def _resolve_target(session: requests.Session, target_name: str) -> SkyCoord | None:
    payload = _response_json(
        session.get(
            RESOLVER_URL,
            params={"outputFormat": "json", "resolveAll": "False", "name": target_name},
            timeout=(10, 30),
        )
    )
    rows = _response_rows(payload, "resolvedCoordinate")
    search_string = target_name.lower()
    result = next((row for row in rows if row.get("searchString") == search_string), None)
    if result is None:
        return None
    try:
        ra, dec = float(result["ra"]), float(result["decl"])
        if not (math.isfinite(ra) and math.isfinite(dec)):
            raise ValueError("SANTA coordinates must be finite.")
        return SkyCoord(ra, dec, unit="deg", frame="icrs")
    except (KeyError, TypeError, ValueError) as exc:
        raise MastResponseError("Invalid SANTA coordinates.") from exc


def _query_observations(
    session: requests.Session, coordinates: SkyCoord, sectors: tuple[int, ...] | None
) -> list[dict[str, Any]]:
    # CAOM supplies Lightkurve's footprint, observation epoch, and exposure.
    filters = [{"paramName": "project", "separator": ";", "values": ["TESS"]}]
    if sectors is not None:
        filters.append({"paramName": "sequence_number", "values": [str(sector) for sector in sectors]})
    filters.append({"paramName": "t_exptime", "values": [{"min": 0, "max": 9999}]})
    query = {
        "service": "Mast.Caom.Filtered.Position",
        "params": {
            "columns": "*",
            "filters": filters,
            "position": f"{coordinates.ra.deg}, {coordinates.dec.deg}, {CONE_RADIUS_DEGREES}",
        },
        "format": "json",
        "pagesize": 50000,
    }
    page = 1
    cache_breaker = str(uuid4())
    rows = []
    deadline = monotonic() + QUERY_TIMEOUT
    while True:
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError("MAST did not complete the CAOM query in time.")
        payload = _response_json(
            session.post(
                MAST_INVOKE_URL,
                data={"request": json.dumps({**query, "page": page, "cacheBreaker": cache_breaker})},
                timeout=(min(10, remaining), remaining),
            )
        )
        status = payload.get("status")
        if status == "EXECUTING":
            sleep(min(0.5, remaining))
            continue
        if status != "COMPLETE":
            raise MastResponseError(f"CAOM query returned {status!r}: {payload.get('msg')}")

        rows.extend(_response_rows(payload, "data"))
        paging = payload.get("paging")
        if paging is None:
            return rows
        if not isinstance(paging, dict) or not isinstance(paging.get("pagesFiltered"), int):
            raise MastResponseError("Invalid CAOM paging information.")
        last_page = paging["pagesFiltered"]
        # MAST reports page 0 and pagesFiltered 0 for an empty search.
        if last_page == 0 and not rows:
            return rows
        if paging.get("page") != page:
            raise MastResponseError("Unexpected CAOM response page.")
        if page >= last_page:
            return rows
        page += 1


def _finite_float(value) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _cutout_observations(
    rows: list[dict[str, Any]], sectors: tuple[int, ...] | None
) -> tuple[TesscutObservation, ...]:
    observations = []
    for row in rows:
        target_name = row.get("target_name")
        if target_name is None:
            continue
        if not isinstance(target_name, str):
            raise MastResponseError("Invalid CAOM target_name.")
        if "TESS FFI" not in target_name:
            continue
        try:
            sector = int(row["sequence_number"])
            if sectors is not None and sector not in sectors:
                continue
            mjd = _finite_float(row.get("t_min"))
            year = math.floor(Time(mjd, format="mjd").decimalyear) if mjd is not None else None
            exposure = _finite_float(row.get("t_exptime"))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise MastResponseError("Invalid CAOM FFI observation metadata.") from exc
        observations.append(TesscutObservation(sector, year, exposure))

    # Synthesized distance and author are constant. Lightkurve then sorts by
    # year, exposure, and the formatted mission name, retaining duplicate rows.
    observations.sort(
        key=lambda observation: (
            observation.year if observation.year is not None else math.inf,
            observation.exptime_seconds if observation.exptime_seconds is not None else math.inf,
            observation.mission,
        )
    )
    return tuple(observations)


# Keep repeated searches and download replays in-process, as Lightkurve did.
@lru_cache(maxsize=128)
def _lookup(target_name: str, sectors: tuple[int, ...] | None) -> TesscutLookup | None:
    with requests.Session() as session:
        coordinates = _resolve_target(session, target_name)
        if coordinates is None:
            return None
        rows = _query_observations(session, coordinates, sectors)
    return TesscutLookup(target_name, coordinates, _cutout_observations(rows, sectors))


def lookup_tesscut(
    target: str | int | SkyCoord, sector: int | list[int] | None = None
) -> TesscutLookup | None:
    if sector is None:
        sectors = None
    elif isinstance(sector, int):
        sectors = (sector,)
    else:
        if not sector:
            return None
        sectors = tuple(sector)
    return _lookup(_resolver_name(target), sectors)


def _resolver_name(target: str | int | SkyCoord) -> str:
    if isinstance(target, str):
        return target
    if isinstance(target, SkyCoord):
        # Keep Lightkurve's spelling for SANTA and the download ID.
        return f"{target.ra.deg}, {target.dec.deg}"
    if 0 < target < 13161030 or 200000000 < target < 252090718:
        logger.warning("Ambiguous catalog ID %s. Use a KIC, EPIC or TIC prefix.", target)
        return str(target)
    return f"TIC {target}"
