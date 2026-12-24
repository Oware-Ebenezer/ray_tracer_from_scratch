"""Tests for the phone upload server (phone_upload.py), without running real renders."""

import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from PIL import Image

import phone_upload
from phone_upload import (PhoneUploadApp, PhotoError, make_handler, parse_progress,
                          prepare_photo, render_command)


def jpeg_bytes(size=(1600, 1200), color=(10, 120, 200), exif_gps=False):
    image = Image.new("RGB", size, color)
    buffer = io.BytesIO()
    kwargs = {}
    if exif_gps:
        exif = Image.Exif()
        exif[0x8825] = {2: (5.0, 33.0, 0.0)}   # GPSInfo: a latitude
        kwargs["exif"] = exif
    image.save(buffer, format="JPEG", **kwargs)
    return buffer.getvalue()


def fake_runner(job, update):
    update(90, 180)
    Image.new("RGB", (32, 18), (200, 100, 0)).save(job["output"])


def wait_for(app, job_id, states=("done", "error")):
    for _ in range(200):
        status = app.status(job_id)
        if status["state"] in states:
            return status
        time.sleep(0.02)
    raise AssertionError("job did not finish")


class TempDirTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()


class TestHelpers(TempDirTestCase):
    def test_prepare_photo_shrinks_and_saves_png(self):
        dest = self.tmp / "out" / "p.png"
        self.assertEqual(prepare_photo(jpeg_bytes(), dest, max_size=400), (400, 300))
        with Image.open(dest) as saved:
            self.assertEqual((saved.format, saved.size), ("PNG", (400, 300)))

    def test_prepare_photo_drops_location_metadata(self):
        self.assertIn(0x8825, Image.open(io.BytesIO(jpeg_bytes(exif_gps=True))).getexif())
        dest = self.tmp / "p.png"
        prepare_photo(jpeg_bytes(exif_gps=True), dest)
        with Image.open(dest) as saved:
            self.assertNotIn(0x8825, saved.getexif())

    def test_prepare_photo_rejects_non_images_empty_and_huge(self):
        with self.assertRaises(PhotoError):
            prepare_photo(b"definitely not a picture", self.tmp / "a.png")
        with self.assertRaises(PhotoError):
            prepare_photo(b"", self.tmp / "b.png")
        with mock.patch.object(phone_upload, "MAX_UPLOAD_BYTES", 10):
            with self.assertRaises(PhotoError):
                prepare_photo(jpeg_bytes(), self.tmp / "c.png")

    def test_parse_progress_reads_last_row_count(self):
        self.assertEqual(parse_progress(b"  5/180 rows   3s\r 95/180 rows  19s\r"), (95, 180))
        self.assertIsNone(parse_progress(b"Rendering..."))

    def test_render_command_uses_quality_and_photo(self):
        quick = render_command(self.tmp / "p.png", self.tmp / "r.png", "quick")
        sharp = render_command(self.tmp / "p.png", self.tmp / "r.png", "sharp")
        self.assertIn("--preview", quick)
        self.assertIn("--photo", quick)
        self.assertEqual(sharp[sharp.index("--width") + 1], "640")
        with self.assertRaises(ValueError):
            render_command("p", "r", "ultra")

    def test_failed_render_is_reported(self):
        def broken(job, update):
            raise RuntimeError("out of memory")

        app = PhoneUploadApp("k", self.tmp, runner=broken)
        job_id = app.submit(jpeg_bytes(), "quick")
        status = wait_for(app, job_id)
        self.assertEqual((status["state"], status["message"]), ("error", "out of memory"))
        self.assertIsNone(app.result_path(job_id))


class TestServer(TempDirTestCase):
    def setUp(self):
        super().setUp()
        self.app = PhoneUploadApp("secret-key", self.tmp, runner=fake_runner)
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app))
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_port}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        super().tearDown()

    def request(self, path, data=None):
        req = urllib.request.Request(self.base + path, data=data,
                                     method="POST" if data is not None else "GET")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read(), r.headers.get("Content-Type")
        except urllib.error.HTTPError as error:
            return error.code, error.read(), error.headers.get("Content-Type")

    def test_page_needs_the_key(self):
        self.assertEqual(self.request("/")[0], 404)
        self.assertEqual(self.request("/wrong-key/")[0], 404)
        status, body, kind = self.request("/secret-key/")
        self.assertEqual(status, 200)
        self.assertTrue(kind.startswith("text/html"))
        self.assertIn(b"/secret-key/upload", body)

    def test_upload_renders_and_serves_result(self):
        status, body, _ = self.request("/secret-key/upload?quality=quick", jpeg_bytes())
        self.assertEqual(status, 200)
        job_id = json.loads(body)["id"]
        wait_for(self.app, job_id)
        state = json.loads(self.request(f"/secret-key/status/{job_id}")[1])
        self.assertEqual((state["state"], state["done"], state["total"]), ("done", 90, 180))
        status, png, kind = self.request(f"/secret-key/result/{job_id}.png")
        self.assertEqual((status, kind), (200, "image/png"))
        self.assertEqual(Image.open(io.BytesIO(png)).size, (32, 18))

    def test_bad_upload_gets_a_readable_error(self):
        status, body, _ = self.request("/secret-key/upload", b"not an image")
        self.assertEqual(status, 400)
        self.assertIn("picture", json.loads(body)["message"])
        self.assertEqual(self.app.jobs, {})

    def test_unknown_job_and_unfinished_result(self):
        self.assertEqual(self.request("/secret-key/status/nope")[0], 404)
        self.assertEqual(self.request("/secret-key/result/nope.png")[0], 404)


if __name__ == "__main__":
    unittest.main()
