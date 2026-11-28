import asyncio
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi import HTTPException
from requests import Response
from requests.exceptions import Timeout

from astro_api.download import TesscutDownload, download_product
from astro_api.search import TargetSearch, search_tesscut
from astro_api.tesscut import _lookup


def response(payload, status=200):
    result = Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    return result


class TesscutSearchTest(unittest.TestCase):
    def setUp(self):
        _lookup.cache_clear()
        self.addCleanup(_lookup.cache_clear)
        session_class = self.enterContext(patch("astro_api.tesscut.requests.Session"))
        self.session = session_class.return_value.__enter__.return_value
        self.session.get.return_value = response(
            {"resolvedCoordinate": [{"searchString": "pi mensae", "ra": 84.291195, "decl": -80.469121}]}
        )

    def test_polls_pages_and_preserves_legacy_order_and_identity(self):
        sector_one = {
            "target_name": "TESS FFI",
            "sequence_number": 1,
            "t_min": 58324.81304390046,
            "t_exptime": 1425.599428,
        }
        sector_four = {**sector_one, "sequence_number": 4, "t_exptime": 1425.599419}
        self.session.post.side_effect = [
            response({"status": "EXECUTING"}),
            response(
                {
                    "status": "COMPLETE",
                    "data": [sector_one, {**sector_one, "target_name": "261136679"}],
                    "paging": {"page": 1, "pagesFiltered": 2},
                }
            ),
            response(
                {
                    "status": "COMPLETE",
                    "data": [sector_four, sector_one],
                    "paging": {"page": 2, "pagesFiltered": 2},
                }
            ),
        ]
        request = TargetSearch(target="Pi Mensae", sector=[1, 4])
        with patch("astro_api.tesscut.sleep"):
            result = search_tesscut(request)

        self.assertEqual([row.sequence_number for row in result.results], [4, 1, 1])
        self.assertEqual([row.row_index for row in result.results], [0, 1, 2])
        self.assertEqual(
            result.results[1].model_dump(),
            {
                "row_index": 1,
                "download_id": "0fcd72028dd5eacc2d55bfe0c52432dc374e1cb5d9b2176b1ad8237f2ac224c5",
                "target_name": "Pi Mensae",
                "mission": "TESS Sector 01",
                "author": "TESScut",
                "year": 2018,
                "exptime_seconds": 1425.599428,
                "distance_arcseconds": 0.0,
                "product_filename": "TESScut",
                "description": "TESS FFI Cutout (sector 1)",
                "data_uri": None,
                "obs_id": None,
                "sequence_number": 1,
            },
        )
        requests = [
            json.loads(call.kwargs["data"]["request"]) for call in self.session.post.call_args_list
        ]
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(requests[2], {**requests[0], "page": 2})
        self.assertEqual(requests[0]["service"], "Mast.Caom.Filtered.Position")
        self.assertEqual(
            requests[0]["params"],
            {
                "columns": "*",
                "filters": [
                    {"paramName": "project", "separator": ";", "values": ["TESS"]},
                    {"paramName": "sequence_number", "values": ["1", "4"]},
                    {"paramName": "t_exptime", "values": [{"min": 0, "max": 9999}]},
                ],
                "position": "84.291195, -80.469121, 2.777777777777778e-08",
            },
        )
        self.assertEqual(search_tesscut(request), result)
        self.session.get.assert_called_once()
        self.assertEqual(self.session.post.call_count, 3)

    def test_missing_science_metadata_remains_null(self):
        self.session.post.return_value = response(
            {
                "status": "COMPLETE",
                "data": [{"target_name": "TESS FFI", "sequence_number": 1, "t_min": None}],
            }
        )
        (product,) = search_tesscut(TargetSearch(target="Pi Mensae", sector=None)).results
        self.assertIsNone(product.year)
        self.assertIsNone(product.exptime_seconds)

    def test_mast_empty_page_returns_empty_results(self):
        self.session.post.return_value = response(
            {"status": "COMPLETE", "data": [], "paging": {"page": 0, "pagesFiltered": 0}}
        )
        self.assertEqual(search_tesscut(TargetSearch(target="Pi Mensae", sector=999)).results, [])

    def test_unresolved_target_returns_empty_results(self):
        self.session.get.return_value = response({"resolvedCoordinate": []})
        self.assertEqual(search_tesscut(TargetSearch(target="Unknown target")).results, [])
        self.session.post.assert_not_called()

    def test_upstream_errors_and_timeouts_remain_retryable(self):
        self.session.post.side_effect = [
            response({"status": "ERROR", "msg": "Query failed"}),
            response({}, 504),
            Timeout("Read timed out"),
            response({"status": "COMPLETE", "data": []}),
        ]
        request = TargetSearch(target="Pi Mensae")
        with self.assertLogs("astro_api.search", level="WARNING"):
            for status in (502, 504, 504):
                with self.subTest(status=status), self.assertRaises(HTTPException) as failure:
                    search_tesscut(request)
                self.assertEqual(failure.exception.status_code, status)
        self.assertEqual(search_tesscut(request).results, [])

    def test_download_reuses_search_coordinates_and_sector(self):
        self.session.post.return_value = response(
            {
                "status": "COMPLETE",
                "data": [
                    {"target_name": "TESS FFI", "sequence_number": 1},
                    {"target_name": "TESS FFI", "sequence_number": 4},
                ],
            }
        )
        search = TargetSearch(target="Pi Mensae", sector=[1, 4])
        _, product = search_tesscut(search).results
        request = TesscutDownload(method="tesscut", search=search, download_id=product.download_id)

        def cutout_file(**kwargs):
            path = Path(kwargs["path"]) / "cutout.fits"
            path.touch()
            return [{"Local Path": str(path)}]

        with patch("astro_api.download.TesscutClass") as tesscut_class:
            with self.assertRaises(HTTPException) as failure:
                download_product(request.model_copy(update={"download_id": "0" * 64}))
            self.assertEqual(failure.exception.status_code, 404)
            tesscut_class.assert_not_called()

            download = tesscut_class.return_value.download_cutouts
            download.side_effect = cutout_file
            result = download_product(request)
            self.addCleanup(lambda: asyncio.run(result.background()))
            download.assert_called_once()
            call = download.call_args.kwargs
            self.assertEqual(call["coordinates"].ra.deg, 84.291195)
            self.assertEqual(call["coordinates"].dec.deg, -80.469121)
            self.assertEqual(call["sector"], 4)
            self.assertEqual(result.filename, "cutout.fits")
        self.session.get.assert_called_once()
        self.session.post.assert_called_once()
