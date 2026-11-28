import hashlib
import json
import logging
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Annotated, Literal

import lightkurve
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Row
from astroquery.exceptions import InvalidQueryError, RemoteServiceError, TableParseError
from astroquery.exceptions import TimeoutError as ArchiveTimeout
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, StringConstraints, field_validator
from requests.exceptions import Timeout

from .tesscut import TesscutLookup, lookup_tesscut

router = APIRouter(prefix="/api/search", tags=["Search"])
logger = logging.getLogger(__name__)

NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
NonNegativeFloat = Annotated[FiniteFloat, Field(strict=True, ge=0)]
Exposure = Literal["long", "short", "fast", "ffi"] | NonNegativeFloat
ObservationNumbers = NonNegativeInt | list[NonNegativeInt]
TextFilter = NonBlank | list[NonBlank]
KeplerMonth = Literal[1, 2, 3, 4]


class SearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Coordinates(SearchInput):
    """JSON representation of an Astropy `SkyCoord` target."""

    ra: FiniteFloat = Field(strict=True, description="ICRS right ascension in degrees.")
    dec: FiniteFloat = Field(strict=True, ge=-90, le=90, description="ICRS declination in degrees.")

    def to_sky_coord(self) -> SkyCoord:
        return SkyCoord(ra=self.ra, dec=self.dec, unit=u.deg, frame="icrs")


class AngularRadius(SearchInput):
    """JSON representation of a Lightkurve `radius` passed as an angular Astropy `Quantity`."""

    value: NonNegativeFloat
    unit: NonBlank = Field(description="Astropy angular unit, such as arcsec, arcmin, deg or rad.")

    @field_validator("unit")
    @classmethod
    def validate_angular_unit(cls, unit: str) -> str:
        if not u.Unit(unit).is_equivalent(u.arcsec):
            raise ValueError("Radius unit must be angular.")
        return unit

    def to_quantity(self) -> u.Quantity:
        return self.value * u.Unit(self.unit)


class TargetSearch(SearchInput):
    """Target and sector parameters from
    [`lightkurve.search_tesscut()`](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_tesscut.html).
    """

    target: NonBlank | NonNegativeInt | Coordinates = Field(
        description="Object name, catalog ID, coordinate string, or ICRS coordinates."
    )
    sector: ObservationNumbers | None = Field(None, description="TESS sector number or list of sectors.")


class ProductSearch(TargetSearch):
    """Request parameters from
    [`lightkurve.search_lightcurve()`](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_lightcurve.html)
    and [`lightkurve.search_targetpixelfile()`](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.search_targetpixelfile.html).
    """

    radius: NonNegativeFloat | AngularRadius | None = Field(
        None, description="Cone radius in arcseconds, or a value and angular unit."
    )
    exptime: Exposure | None = Field(None, description="Exposure in seconds or a named cadence.")
    cadence: Exposure | None = Field(None, description="Alias used by Lightkurve when exptime is omitted.")
    mission: TextFilter | None = Field(None, description="Mission name or list. Defaults to Kepler, K2 and TESS.")
    author: TextFilter | None = Field(None, description="Product author or list of authors.")
    quarter: ObservationNumbers | None = Field(None, description="Kepler quarter number or list of quarters.")
    month: KeplerMonth | list[KeplerMonth] | None = Field(
        None, description="Kepler short-cadence month within a quarter."
    )
    campaign: ObservationNumbers | None = Field(None, description="K2 campaign number or list of campaigns.")
    limit: NonNegativeInt | None = Field(None, description="Maximum number of products to return.")


class SearchProduct(BaseModel):
    """Metadata for one archived product or generated cutout.

    The API derives `row_index` from row order. Generated TESSCut results have
    null `data_uri` and `obs_id`.
    """

    model_config = ConfigDict(coerce_numbers_to_str=True)

    row_index: int = Field(description="Zero-based position in this result set.")
    download_id: str | None = Field(None, description="Identifier for downloading this product.")
    target_name: str | None = None
    mission: str | None = None
    author: str | None = None
    year: int | None = None
    exptime_seconds: float | None = None
    distance_arcseconds: float | None = None
    product_filename: str | None = None
    description: str | None = None
    data_uri: str | None = None
    obs_id: str | None = None
    sequence_number: int | None = None


class SearchResponse(BaseModel):
    """Search results in archive product order."""

    results: list[SearchProduct]


PRODUCT_COLUMNS = {
    "target_name": "target_name",
    "mission": "mission",
    "author": "author",
    "year": "year",
    "exptime_seconds": "exptime",
    "distance_arcseconds": "distance",
    "product_filename": "productFilename",
    "description": "description",
    "data_uri": "dataURI",
    "obs_id": "obs_id",
    "sequence_number": "sequence_number",
}


def json_scalar(value):
    if np.ma.is_masked(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _hash_download_identity(identity: tuple) -> str:
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def download_id_for(row: Row) -> str | None:
    uri = json_scalar(row["dataURI"]) if "dataURI" in row.colnames else None
    return _hash_download_identity(("mast", uri)) if isinstance(uri, str) and uri else None


def tesscut_download_id(target_name: str, sector: int) -> str:
    return _hash_download_identity(("tesscut", target_name, sector))


@contextmanager
def _mast_search_errors() -> Iterator[None]:
    try:
        yield
    except (ArchiveTimeout, Timeout, TimeoutError) as exc:
        logger.warning("MAST search timed out", exc_info=True)
        raise HTTPException(status_code=504, detail="The MAST archive timed out. Try again.") from exc
    except (OSError, RemoteServiceError, InvalidQueryError, TableParseError) as exc:
        logger.warning("MAST search failed", exc_info=True)
        raise HTTPException(
            status_code=502, detail="The MAST archive could not complete the search. Try again."
        ) from exc


def query_archive(
    method: Callable[..., lightkurve.SearchResult], request: ProductSearch
) -> lightkurve.SearchResult:
    params = request.model_dump(exclude_none=True)
    if isinstance(request.target, Coordinates):
        params["target"] = request.target.to_sky_coord()
    if isinstance(request.radius, AngularRadius):
        params["radius"] = request.radius.to_quantity()
    with _mast_search_errors():
        return method(**params)


def run_search(
    method: Callable[..., lightkurve.SearchResult], request: ProductSearch
) -> SearchResponse:
    result = query_archive(method, request)
    columns = {
        field: column for field, column in PRODUCT_COLUMNS.items() if column in result.table.colnames
    }
    return SearchResponse(
        results=[
            SearchProduct(
                row_index=index,
                download_id=download_id_for(row),
                **{field: json_scalar(row[column]) for field, column in columns.items()},
            )
            for index, row in enumerate(result.table)
        ]
    )


def query_tesscut(request: TargetSearch) -> TesscutLookup | None:
    target = request.target
    if isinstance(target, Coordinates):
        target = target.to_sky_coord()
    with _mast_search_errors():
        return lookup_tesscut(target, request.sector)


@router.post("/lightcurve", summary="Search for light curves")
def search_lightcurves(request: ProductSearch) -> SearchResponse:
    return run_search(lightkurve.search_lightcurve, request)


@router.post("/target-pixel-file", summary="Search for target pixel files")
def search_target_pixel_files(request: ProductSearch) -> SearchResponse:
    return run_search(lightkurve.search_targetpixelfile, request)


@router.post("/tesscut", summary="Search for TESS full-frame image cutouts")
def search_tesscut(request: TargetSearch) -> SearchResponse:
    lookup = query_tesscut(request)
    if lookup is None:
        return SearchResponse(results=[])
    return SearchResponse(
        results=[
            SearchProduct(
                row_index=index,
                download_id=tesscut_download_id(lookup.target_name, observation.sequence_number),
                target_name=lookup.target_name,
                mission=observation.mission,
                author="TESScut",
                year=observation.year,
                exptime_seconds=observation.exptime_seconds,
                distance_arcseconds=0.0,
                product_filename="TESScut",
                description=f"TESS FFI Cutout (sector {observation.sequence_number})",
                sequence_number=observation.sequence_number,
            )
            for index, observation in enumerate(lookup.observations)
        ]
    )
