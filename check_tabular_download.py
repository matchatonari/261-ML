"""Regression checks for invalid caches and transient download failures; no network."""

import io
import unittest
import urllib.error
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from modules.tabular_experiments import download_data


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.payload = (Path(__file__).resolve().parent / "data/tabular/dataset.zip").read_bytes()
        self.sleep = patch("modules.tabular_experiments.time.sleep").start()
        self.addCleanup(patch.stopall)

    def test_valid_cache_avoids_network(self):
        (self.folder / "dataset.zip").write_bytes(self.payload)
        with patch("modules.tabular_experiments.urllib.request.urlopen") as request:
            data, _ = download_data(self.folder)
        request.assert_not_called()
        self.assertGreater(len(data), 0)

    def test_invalid_cache_is_replaced_after_html_response(self):
        (self.folder / "dataset.zip").write_bytes(b"broken")
        with (
            patch(
                "modules.tabular_experiments.urllib.request.urlopen",
                side_effect=[io.BytesIO(b"<html>Unavailable</html>"), io.BytesIO(self.payload)],
            ) as request,
            self.assertWarns(UserWarning),
        ):
            download_data(self.folder)
        self.assertEqual(request.call_count, 2)
        self.assertEqual((self.folder / "dataset.zip").read_bytes(), self.payload)
        self.assertEqual(list(self.folder.glob("*.tmp")), [])

    def test_failure_is_bounded_and_does_not_cache_html(self):
        with patch(
            "modules.tabular_experiments.urllib.request.urlopen",
            side_effect=lambda *a, **k: io.BytesIO(b"<html>error</html>"),
        ) as request:
            with self.assertRaises(RuntimeError):
                download_data(self.folder)
        self.assertEqual(request.call_count, 3)
        self.assertFalse((self.folder / "dataset.zip").exists())

    def test_timeout_recovers(self):
        with patch(
            "modules.tabular_experiments.urllib.request.urlopen",
            side_effect=[TimeoutError(), io.BytesIO(self.payload)],
        ) as request:
            download_data(self.folder)
        self.assertEqual(request.call_count, 2)

    def test_permanent_http_error_is_not_retried(self):
        error = urllib.error.HTTPError("url", 403, "Forbidden", None, None)
        with patch(
            "modules.tabular_experiments.urllib.request.urlopen", side_effect=error
        ) as request:
            with self.assertRaises(urllib.error.HTTPError):
                download_data(self.folder)
        self.assertEqual(request.call_count, 1)

    def test_zip_without_workbook_is_not_cached(self):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("readme.txt", "not the dataset")
        with patch(
            "modules.tabular_experiments.urllib.request.urlopen",
            side_effect=lambda *a, **k: io.BytesIO(buffer.getvalue()),
        ):
            with self.assertRaises(RuntimeError):
                download_data(self.folder)
        self.assertFalse((self.folder / "dataset.zip").exists())


if __name__ == "__main__":
    unittest.main()
