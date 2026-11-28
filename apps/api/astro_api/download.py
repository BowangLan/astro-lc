import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from typing import Annotated, Literal

import lightkurve
from astroquery.exceptions import RemoteServiceError
from astroquery.exceptions import TimeoutError as ArchiveTimeout
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from lightkurve.search import SearchError
from lightkurve.targetpixelfile import TargetPixelFile
from lightkurve.utils import LightkurveError
from pydantic import Field, field_validator
from requests.exceptions import HTTPError, Timeout
from starlette.background import BackgroundTask

from .search import ProductSearch, SearchInput, TargetSearch, download_id_for, query_archive

router = APIRouter(prefix="/api/search", tags=["Search"])
logger = logging.getLogger(__name__)
# Lightkurve's download decorator redirects process-wide stdout.
download_lock = Lock()

CutoutSide = Annotated[int, Field(strict=True, ge=1, le=10_000)]


class ProductDownload(SearchInput):
    """Select an archived FITS product for
    [Lightkurve's download method](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.SearchResult.download.html).
    """

    method: Literal["lightcurve", "target-pixel-file"]
    search: ProductSearch
    download_id: str = Field(pattern=r"^[0-9a-f]{64}$")


class TesscutDownload(SearchInput):
    """Generate a TESS FFI cutout using
    [Lightkurve's download method](https://lightkurve.github.io/lightkurve/reference/api/lightkurve.SearchResult.download.html).
    """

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
    index = next(
        (i for i, row in enumerate(result.table) if download_id_for(row) == request.download_id),
        None,
    )
    if index is None:
        raise HTTPException(
            status_code=404, detail="This product is no longer in the results. Run the search again."
        )

    temp = TemporaryDirectory(prefix="astro-lc-")
    directory = Path(temp.name).resolve()
    response = None
    try:
        cutout_size = request.cutout_size if isinstance(request, TesscutDownload) else None
        with download_lock:
            product = result[index].download(download_dir=str(directory), cutout_size=cutout_size)
        path = downloaded_fits(directory, product)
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
        # Lightkurve translates TESSCut's timeout into an HTTPError without a response.
        timed_out = (
            exc.response.status_code == 504
            if exc.response is not None
            else isinstance(request, TesscutDownload)
        )
        logger.warning("MAST download failed", exc_info=True)
        raise HTTPException(
            status_code=504 if timed_out else 502,
            detail="MAST timed out preparing the FITS file." if timed_out else "MAST could not download this product.",
        ) from exc
    except (OSError, ValueError, SearchError, LightkurveError, RemoteServiceError) as exc:
        logger.warning("MAST download failed", exc_info=True)
        raise HTTPException(status_code=502, detail="MAST could not download this product.") from exc
    finally:
        if response is None:
            temp.cleanup()


def downloaded_fits(directory: Path, product: object) -> Path:
    # The pixel-file HDU points to the file Lightkurve selected, including for TESSCut.
    if isinstance(product, TargetPixelFile):
        try:
            filename = product.hdu.filename()
        finally:
            product.hdu.close()
        candidates = [Path(filename)] if filename else []
    else:
        candidates = list(directory.rglob("*")) if product is not None else []

    paths = [
        path.resolve()
        for path in candidates
        if path.name.lower().endswith((".fits", ".fits.gz")) and path.is_file()
    ]
    if len(paths) != 1 or not paths[0].is_relative_to(directory):
        raise FileNotFoundError("Lightkurve did not produce one FITS file in the download directory.")
    return paths[0]
