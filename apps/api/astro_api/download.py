import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import lightkurve
from astroquery.exceptions import InvalidQueryError, ResolverError, RemoteServiceError
from astroquery.exceptions import TimeoutError as ArchiveTimeout
from astroquery.mast import MastClass, ObservationsClass, TesscutClass
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import Field, field_validator
from requests.exceptions import HTTPError, Timeout
from starlette.background import BackgroundTask

from .search import (
    Coordinates,
    ProductSearch,
    SearchInput,
    TargetSearch,
    download_id_for,
    query_archive,
)

router = APIRouter(prefix="/api/search", tags=["Search"])
logger = logging.getLogger(__name__)

CutoutSide = Annotated[int, Field(strict=True, ge=1, le=10_000)]


class ProductDownload(SearchInput):
    """Select an archived FITS product from a Lightkurve search result."""

    method: Literal["lightcurve", "target-pixel-file"]
    search: ProductSearch
    download_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class TesscutDownload(SearchInput):
    """Generate a TESS FFI cutout for a Lightkurve search result."""

    method: Literal["tesscut"]
    search: TargetSearch
    download_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    cutout_size: CutoutSide | tuple[CutoutSide, CutoutSide] = Field(
        default=5, description="Square side or [height, width] in whole pixels."
    )

    @field_validator("cutout_size")
    @classmethod
    def validate_area(cls, value: int | tuple[int, int]) -> int | tuple[int, int]:
        height, width = (value, value) if isinstance(value, int) else value
        if height * width > 10_000:
            raise ValueError("TESS cutouts must have an area of at most 10,000 pixels.")
        return value


DownloadRequest = Annotated[ProductDownload | TesscutDownload, Field(discriminator="method")]


@router.post(
    "/download",
    summary="Download one search result as FITS",
    response_class=FileResponse,
    responses={
        200: {
            "description": "Original archive file or generated TESS cutout.",
            "content": {
                media_type: {"schema": {"type": "string", "format": "binary"}}
                for media_type in ("application/fits", "application/gzip")
            },
        },
        404: {"description": "The selected product is no longer in the search results."},
        502: {"description": "The archive failed to provide the product."},
        504: {"description": "The archive timed out."},
    },
)
def download_product(request: DownloadRequest) -> FileResponse:
    methods = {
        "lightcurve": lightkurve.search_lightcurve,
        "target-pixel-file": lightkurve.search_targetpixelfile,
        "tesscut": lightkurve.search_tesscut,
    }
    result = query_archive(methods[request.method], request.search)
    row = next((row for row in result.table if download_id_for(row) == request.download_id), None)
    if row is None:
        raise HTTPException(
            status_code=404, detail="This product is no longer in the results. Run the search again."
        )

    temp = TemporaryDirectory(prefix="astro-lc-")
    directory = Path(temp.name).resolve()
    response = None
    try:
        # Download directly from MAST so the original FITS bytes reach the browser
        # without Lightkurve opening the product or applying a quality mask.
        if isinstance(request, TesscutDownload):
            target = request.search.target
            coordinates = (
                target.to_sky_coord()
                if isinstance(target, Coordinates)
                else MastClass().resolve_object(str(row["target_name"]))
            )
            manifest = TesscutClass().download_cutouts(
                coordinates=coordinates,
                size=request.cutout_size,
                sector=int(row["sequence_number"]),
                path=str(directory),
            )
            if len(manifest) == 0:
                raise OSError("MAST did not return a cutout.")
            path = Path(manifest[0]["Local Path"]).resolve()
        else:
            path = directory / Path(str(row["productFilename"])).name
            status, message, _ = ObservationsClass().download_file(
                str(row["dataURI"]), local_path=path, verbose=False
            )
            if status != "COMPLETE":
                if message and "504" in message:
                    raise TimeoutError(message)
                raise OSError(message or "MAST did not download the product.")

        if (
            not path.is_relative_to(directory)
            or not path.is_file()
            or not path.name.lower().endswith((".fits", ".fits.gz"))
        ):
            raise FileNotFoundError("MAST did not return a FITS file.")
        response = FileResponse(
            path,
            filename=path.name,
            media_type="application/gzip" if path.suffix.lower() == ".gz" else "application/fits",
            headers={"Cache-Control": "no-store"},
            background=BackgroundTask(temp.cleanup),
        )
        return response
    except (ArchiveTimeout, Timeout, TimeoutError) as exc:
        raise HTTPException(status_code=504, detail="MAST timed out preparing the FITS file.") from exc
    except HTTPError as exc:
        timed_out = exc.response is not None and exc.response.status_code == 504
        logger.warning("MAST download failed", exc_info=True)
        raise HTTPException(
            status_code=504 if timed_out else 502,
            detail=(
                "MAST timed out preparing the FITS file."
                if timed_out
                else "MAST could not download this product."
            ),
        ) from exc
    except (OSError, ValueError, InvalidQueryError, ResolverError, RemoteServiceError) as exc:
        logger.warning("MAST download failed", exc_info=True)
        raise HTTPException(status_code=502, detail="MAST could not download this product.") from exc
    finally:
        if response is None:
            temp.cleanup()
