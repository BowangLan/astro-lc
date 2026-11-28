import hashlib
import json
import logging
import math
from collections.abc import Callable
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
    """JSON representation of a Lightkurve `target` passed as an Astropy `SkyCoord`."""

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
    """Metadata selected from one row of
    [`lightkurve.SearchResult.table`](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.SearchResult.table.html).

    The API derives `row_index` from row order. For TESSCut, `data_uri` and `obs_id`
    are null because the source table omits the `dataURI` and `obs_id` columns.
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
    """JSON projection of [`lightkurve.SearchResult`](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.SearchResult.html)."""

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


def download_id_for(row: Row) -> str | None:
    filename = json_scalar(row["productFilename"]) if "productFilename" in row.colnames else None
    if filename == "TESScut":
        if "target_name" not in row.colnames or "sequence_number" not in row.colnames:
            return None
        target = json_scalar(row["target_name"])
        sector = json_scalar(row["sequence_number"])
        if not isinstance(target, str) or not isinstance(sector, int):
            return None
        identity = ("tesscut", target, sector)
    else:
        uri = json_scalar(row["dataURI"]) if "dataURI" in row.colnames else None
        if not isinstance(uri, str) or not uri:
            return None
        identity = ("mast", uri)
    return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def query_archive(
    method: Callable[..., lightkurve.SearchResult], request: TargetSearch
) -> lightkurve.SearchResult:
    params = request.model_dump(exclude_none=True)
    if isinstance(request.target, Coordinates):
        params["target"] = request.target.to_sky_coord()
    if isinstance(request, ProductSearch) and isinstance(request.radius, AngularRadius):
        params["radius"] = request.radius.to_quantity()

    try:
        return method(**params)
    except (ArchiveTimeout, Timeout, TimeoutError) as exc:
        logger.warning("MAST search timed out", exc_info=True)
        raise HTTPException(status_code=504, detail="The MAST archive timed out. Try again.") from exc
    except (OSError, RemoteServiceError, InvalidQueryError, TableParseError) as exc:
        logger.warning("MAST search failed", exc_info=True)
        raise HTTPException(
            status_code=502, detail="The MAST archive could not complete the search. Try again."
        ) from exc


def run_search(
    method: Callable[..., lightkurve.SearchResult], request: TargetSearch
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


@router.post("/lightcurve", summary="Search for light curves")
def search_lightcurves(request: ProductSearch) -> SearchResponse:
    return run_search(lightkurve.search_lightcurve, request)


@router.post("/target-pixel-file", summary="Search for target pixel files")
def search_target_pixel_files(request: ProductSearch) -> SearchResponse:
    return run_search(lightkurve.search_targetpixelfile, request)


@router.post("/tesscut", summary="Search for TESS full-frame image cutouts")
def search_tesscut(request: TargetSearch) -> SearchResponse:
    return run_search(lightkurve.search_tesscut, request)
