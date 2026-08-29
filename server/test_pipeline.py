"""
Via - Pipeline Integration Tests

Tests the server pipeline (routing, sampling, validation rules, crop
ordering, aggregation, cache eviction) using a mock Ollama server.
Does NOT require Ollama to be running.

Usage:
    python test_pipeline.py
"""

import json
import re
import sys
import threading
import unittest
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

# Import server.py from this file's own directory, so the suite runs the
# same way from the repo root and from inside server/.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as srv


def fake_jpeg(w=srv.COMPARE_W, h=srv.COMPARE_H, shade=128):
    img = np.full((h, w, 3), shade, dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", img)
    return buf.tobytes()


class MockOllamaHandler(BaseHTTPRequestHandler):
    """Mock Ollama server that returns a configurable verdict."""

    response_verdict = {
        "verdict": "improved",
        "confidence": "high",
        "changes_observed": ["facade repainted", "storefront restored"],
        "obstruction": "none",
        "obstruction_cause": "",
    }
    last_request = None

    def do_GET(self):
        if "/api/tags" in self.path:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "models": [{"name": srv.OLLAMA_MODEL, "size": 3000000000}]
            }).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if "/api/chat" in self.path:
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length > 0 else {}
            MockOllamaHandler.last_request = body

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({
                "message": {
                    "content": json.dumps(MockOllamaHandler.response_verdict)
                }
            }).encode())
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass


class TestServerPipeline(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.mock_ollama = HTTPServer(("127.0.0.1", 0), MockOllamaHandler)
        cls.ollama_port = cls.mock_ollama.server_address[1]
        cls.ollama_thread = threading.Thread(
            target=cls.mock_ollama.serve_forever, daemon=True
        )
        cls.ollama_thread.start()
        srv.OLLAMA_URL = f"http://127.0.0.1:{cls.ollama_port}"
        cls.app = srv.app.test_client()
        cls.app.testing = True

    @classmethod
    def tearDownClass(cls):
        cls.mock_ollama.shutdown()

    def setUp(self):
        MockOllamaHandler.response_verdict = {
            "verdict": "improved",
            "confidence": "high",
            "changes_observed": ["facade repainted", "storefront restored"],
            "obstruction": "none",
            "obstruction_cause": "",
        }
        MockOllamaHandler.last_request = None

    # ── Health ──

    def test_health_check(self):
        r = self.app.get("/health")
        data = r.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["ollama"], "connected")
        self.assertEqual(data["model"], srv.OLLAMA_MODEL)
        self.assertFalse(data["demo"])

    def test_health_check_ollama_down(self):
        old_url = srv.OLLAMA_URL
        srv.OLLAMA_URL = "http://127.0.0.1:1"
        try:
            r = self.app.get("/health")
            self.assertEqual(r.get_json()["ollama"], "not_connected")
        finally:
            srv.OLLAMA_URL = old_url

    # ── Search: no silent demo fallback ──

    def test_search_failure_is_an_error_not_demo_data(self):
        with patch.object(srv.streetview, "search_panoramas",
                          side_effect=RuntimeError("network down")):
            r = self.app.post("/search", json={"lat": 41.89, "lon": 12.54})
        self.assertEqual(r.status_code, 500)
        data = r.get_json()
        self.assertIn("error", data)
        self.assertNotIn("panoramas", data)

    def test_sample_block_marks_failed_points_no_imagery(self):
        with patch.object(srv.streetview, "search_panoramas",
                          side_effect=RuntimeError("network down")):
            r = self.app.post("/sample-block", json={
                "a": {"lat": 41.8929, "lon": 12.5417},
                "b": {"lat": 41.8935, "lon": 12.5429},
            })
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertGreater(len(data["points"]), 0)
        for pt in data["points"]:
            self.assertFalse(pt["has_imagery"])
            self.assertEqual(pt["panoramas"], [])

    # ── Sampling geometry ──

    def test_straight_path_spacing_and_endpoints(self):
        path = [(41.8929, 12.5417), (41.8935, 12.5429)]
        dist, pts = srv._resample_path(path, srv.SAMPLE_INTERVAL_METERS)
        self.assertAlmostEqual(pts[0]["lat"], 41.8929)
        self.assertAlmostEqual(pts[-1]["lon"], 12.5429)
        # spacing between consecutive points must be at most the interval
        for i in range(len(pts) - 1):
            step = srv._haversine_m(pts[i]["lat"], pts[i]["lon"],
                                    pts[i + 1]["lat"], pts[i + 1]["lon"])
            self.assertLessEqual(step, srv.SAMPLE_INTERVAL_METERS + 0.01)

    # ── Sampling along the street ──

    # An L shape: 100 m due east, then 100 m due north.
    BENT_PATH = [(41.8900, 12.5400), (41.8900, 12.5412048), (41.8908993, 12.5412048)]

    def test_curved_path_resamples_onto_the_polyline(self):
        """Points are evenly spaced by arc length and stay on the path."""
        total, pts = srv._resample_path(self.BENT_PATH, 20)
        self.assertAlmostEqual(total, 200, delta=2)
        self.assertEqual(len(pts), 11)  # 200 m at 20 m spacing, ends included

        # ends are preserved exactly
        self.assertAlmostEqual(pts[0]["lat"], self.BENT_PATH[0][0])
        self.assertAlmostEqual(pts[-1]["lon"], self.BENT_PATH[-1][1])

        # every consecutive gap is the same, within a meter
        gaps = [srv._haversine_m(pts[i]["lat"], pts[i]["lon"],
                                 pts[i + 1]["lat"], pts[i + 1]["lon"])
                for i in range(len(pts) - 1)]
        for gap in gaps:
            self.assertAlmostEqual(gap, 20, delta=1.0)

        # and every point lies on one of the two legs, not on the diagonal
        # shortcut a chord interpolation would have taken
        corner_lat, corner_lon = self.BENT_PATH[1]
        for p in pts:
            on_leg_one = abs(p["lat"] - corner_lat) < 1e-6
            on_leg_two = abs(p["lon"] - corner_lon) < 1e-6
            self.assertTrue(on_leg_one or on_leg_two,
                            f"point drifted off the path: {p}")

    @staticmethod
    def _angle_gap(a, b):
        """Smallest angle between two headings, so 359.9 and 0 are close."""
        return abs((a - b + 180) % 360 - 180)

    def test_side_headings_differ_across_a_bend(self):
        """Per-point sides follow the bend; one global bearing would not."""
        _, pts = srv._resample_path(self.BENT_PATH, 20)
        first = srv._side_headings(pts[0]["bearing"])
        last = srv._side_headings(pts[-1]["bearing"])

        # first leg runs east, so its sides face north and south
        self.assertLess(self._angle_gap(first["left"], 0), 1)
        self.assertLess(self._angle_gap(first["right"], 180), 1)
        # second leg runs north, so its sides face west and east
        self.assertLess(self._angle_gap(last["left"], 270), 1)
        self.assertLess(self._angle_gap(last["right"], 90), 1)

        # the single A-to-B bearing the old code used would have given
        # every point the same pair of headings
        chord = srv._side_headings(srv._initial_bearing(
            self.BENT_PATH[0][0], self.BENT_PATH[0][1],
            self.BENT_PATH[-1][0], self.BENT_PATH[-1][1]))
        self.assertGreater(self._angle_gap(first["left"], last["left"]), 45)
        self.assertGreater(self._angle_gap(chord["left"], first["left"]), 10)

    def test_route_failure_falls_back_to_straight_line(self):
        with patch.object(srv.requests, "get",
                          side_effect=srv.requests.exceptions.Timeout()):
            with patch.object(srv, "_search_dated_panoramas", return_value=[]):
                r = self.app.post("/sample-block", json={
                    "a": {"lat": 41.8929, "lon": 12.5417},
                    "b": {"lat": 41.8935, "lon": 12.5429},
                })
        data = r.get_json()
        self.assertEqual(data["geometry"], "straight")
        self.assertGreater(len(data["points"]), 1)
        # straight line, so every point shares the block bearing
        bearings = {p["bearing"] for p in data["points"]}
        self.assertEqual(len(bearings), 1)

    def test_route_success_reports_route_geometry(self):
        leg = [[12.5400, 41.8900], [12.5412048, 41.8900],
               [12.5412048, 41.8908993]]
        fake = unittest.mock.Mock()
        fake.raise_for_status = lambda: None
        fake.json = lambda: {"routes": [{"geometry": {"coordinates": leg}}]}

        with patch.object(srv.requests, "get", return_value=fake):
            with patch.object(srv, "_search_dated_panoramas", return_value=[]):
                r = self.app.post("/sample-block", json={
                    "a": {"lat": 41.8900, "lon": 12.5400},
                    "b": {"lat": 41.8908993, "lon": 12.5412048},
                })
        data = r.get_json()
        self.assertEqual(data["geometry"], "route")
        # follows the L, so it is longer than the straight line between ends
        self.assertAlmostEqual(data["distance_m"], 200, delta=2)
        self.assertGreater(len({p["bearing"] for p in data["points"]}), 1)

    def test_detour_route_is_rejected(self):
        """A route far longer than the straight line is treated as a detour."""
        # A long way around: south, east, then back north.
        detour = [[12.5400, 41.8900], [12.5400, 41.8850], [12.5500, 41.8850],
                  [12.5500, 41.8900], [12.5412048, 41.8900]]
        fake = unittest.mock.Mock()
        fake.raise_for_status = lambda: None
        fake.json = lambda: {"routes": [{"geometry": {"coordinates": detour}}]}
        with patch.object(srv.requests, "get", return_value=fake):
            self.assertIsNone(srv._fetch_route_geometry(
                41.8900, 12.5400, 41.8900, 12.5412048))

    def test_empty_route_response_falls_back(self):
        fake = unittest.mock.Mock()
        fake.raise_for_status = lambda: None
        fake.json = lambda: {"routes": []}
        with patch.object(srv.requests, "get", return_value=fake):
            self.assertIsNone(srv._fetch_route_geometry(
                41.8929, 12.5417, 41.8935, 12.5429))

    def test_side_headings_perpendicular(self):
        sides = srv._side_headings(56.0)
        self.assertAlmostEqual(sides["left"], 326.0)
        self.assertAlmostEqual(sides["right"], 146.0)
        sides = srv._side_headings(10.0)
        self.assertAlmostEqual(sides["left"], 280.0)
        self.assertAlmostEqual(sides["right"], 100.0)

    # ── Verdict validation rules ──

    def test_unknown_verdict_maps_to_cannot_assess(self):
        v = srv.validate_verdict({"verdict": "gentrified", "confidence": "high"})
        self.assertEqual(v["verdict"], "cannot_assess")

    def test_severe_obstruction_forces_cannot_assess(self):
        v = srv.validate_verdict({
            "verdict": "declined",
            "confidence": "high",
            "changes_observed": ["boarded windows"],
            "obstruction": "severe",
            "obstruction_cause": "tree growth",
        })
        self.assertEqual(v["verdict"], "cannot_assess")
        self.assertEqual(v["obstruction_cause"], "tree growth")

    def test_verdict_without_evidence_downgraded(self):
        for verdict in ("improved", "declined"):
            v = srv.validate_verdict({
                "verdict": verdict,
                "confidence": "high",
                "changes_observed": [],
                "obstruction": "none",
            })
            self.assertEqual(v["verdict"], "same")
            self.assertEqual(v["confidence"], "low")
            self.assertIn("downgraded", v)

    def test_same_verdict_needs_no_evidence(self):
        v = srv.validate_verdict({
            "verdict": "same",
            "confidence": "medium",
            "changes_observed": [],
            "obstruction": "none",
        })
        self.assertEqual(v["verdict"], "same")
        self.assertEqual(v["confidence"], "medium")

    def test_garbage_input_validates(self):
        v = srv.validate_verdict("not even a dict")
        self.assertEqual(v["verdict"], "cannot_assess")
        self.assertEqual(v["confidence"], "low")
        self.assertEqual(v["changes_observed"], [])

    # ── Analyze pair ──

    def test_analyze_pair_end_to_end(self):
        with patch.object(srv, "_fetch_thumbnail_bytes",
                          return_value=fake_jpeg()):
            r = self.app.post("/analyze-pair", json={
                "early": {"pano_id": "p1", "heading": 146, "pitch": 0,
                          "year": "2008"},
                "late": {"pano_id": "p2", "heading": 151, "pitch": 3,
                         "year": "2025"},
            })
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertEqual(data["verdict"], "improved")
        self.assertEqual(data["year_early"], "2008")
        self.assertEqual(data["year_late"], "2025")
        self.assertTrue(data["image_early_url"].startswith("/image/"))
        self.assertEqual(data["prompt_version"], srv.PROMPT_VERSION)

        # the request carried both images and deterministic options
        body = MockOllamaHandler.last_request
        self.assertEqual(body["model"], srv.OLLAMA_MODEL)
        self.assertEqual(body["format"], "json")
        self.assertIs(body["stream"], False)
        self.assertEqual(body["options"]["temperature"], srv.OLLAMA_TEMPERATURE)
        self.assertEqual(body["options"]["seed"], srv.OLLAMA_SEED)
        self.assertEqual(len(body["messages"]), 1)
        self.assertEqual(len(body["messages"][0]["images"]), 2)
        content = body["messages"][0]["content"]
        self.assertIn("2008", content)
        self.assertIn("2025", content)
        self.assertIn("Return ONLY the JSON object.", content)

    def test_analyze_pair_crop_applied_to_both_after_align(self):
        """The same percentage crop is applied to both aligned frames."""
        shapes = []
        original = srv._compare_pair_vlm

        def capture(img_early, img_late, year_a, year_b):
            shapes.append(img_early.shape)
            shapes.append(img_late.shape)
            return original(img_early, img_late, year_a, year_b)

        with patch.object(srv, "_fetch_thumbnail_bytes",
                          return_value=fake_jpeg()):
            with patch.object(srv, "_compare_pair_vlm", side_effect=capture):
                r = self.app.post("/analyze-pair", json={
                    "early": {"pano_id": "p1", "heading": 146, "pitch": 0,
                              "year": "2008"},
                    "late": {"pano_id": "p2", "heading": 151, "pitch": 3,
                             "year": "2025"},
                    "crop": {"x": 0.25, "y": 0.0, "w": 0.5, "h": 1.0},
                })

        self.assertEqual(r.status_code, 200)
        # both frames cropped to half width, full height
        for shape in shapes:
            self.assertAlmostEqual(shape[1], srv.COMPARE_W // 2, delta=2)
            self.assertEqual(shape[0], srv.COMPARE_H)

    def test_analyze_pair_severe_obstruction_override(self):
        MockOllamaHandler.response_verdict = {
            "verdict": "declined",
            "confidence": "high",
            "changes_observed": ["boarded storefront"],
            "obstruction": "severe",
            "obstruction_cause": "construction scaffolding",
        }
        with patch.object(srv, "_fetch_thumbnail_bytes",
                          return_value=fake_jpeg()):
            r = self.app.post("/analyze-pair", json={
                "early": {"pano_id": "p1", "heading": 0, "pitch": 0},
                "late": {"pano_id": "p2", "heading": 0, "pitch": 0},
            })
        self.assertEqual(r.get_json()["verdict"], "cannot_assess")

    def test_analyze_pair_ollama_down_plain_message(self):
        old_url = srv.OLLAMA_URL
        srv.OLLAMA_URL = "http://127.0.0.1:1"
        try:
            with patch.object(srv, "_fetch_thumbnail_bytes",
                              return_value=fake_jpeg()):
                r = self.app.post("/analyze-pair", json={
                    "early": {"pano_id": "p1", "heading": 0, "pitch": 0},
                    "late": {"pano_id": "p2", "heading": 0, "pitch": 0},
                })
        finally:
            srv.OLLAMA_URL = old_url
        self.assertEqual(r.status_code, 502)
        self.assertIn("Ollama", r.get_json()["error"])

    # ── Demo mode ──

    def test_demo_mode_serves_bundled_frames_not_street_view(self):
        """With --demo, demo panoramas resolve to bundled placeholders."""
        srv.DEMO_MODE = True
        try:
            with patch.object(srv.requests, "get",
                              side_effect=AssertionError(
                                  "demo mode must not call Street View")):
                data = srv._fetch_thumbnail_bytes("demo-2014", 146, 0, 800, 400)
            img = srv._bytes_to_cv(data)
            self.assertEqual(img.shape[1], 800)
            self.assertEqual(img.shape[0], 400)
        finally:
            srv.DEMO_MODE = False

    def test_demo_mode_covers_every_listed_panorama(self):
        srv.DEMO_MODE = True
        try:
            for pano in srv.DEMO_PANORAMAS:
                data = srv._fetch_thumbnail_bytes(
                    pano["pano_id"], 0, 0, srv.COMPARE_W, srv.COMPARE_H)
                self.assertIsNotNone(srv._bytes_to_cv(data))
        finally:
            srv.DEMO_MODE = False

    def test_real_panoramas_untouched_by_demo_mode(self):
        """A real pano id still goes to the network even in demo mode."""
        srv.DEMO_MODE = True
        try:
            with patch.object(srv, "_fetch_thumbnail_bytes",
                              wraps=srv._fetch_thumbnail_bytes):
                with patch.object(srv.requests, "get") as mock_get:
                    mock_get.return_value.content = fake_jpeg()
                    mock_get.return_value.raise_for_status = lambda: None
                    srv._fetch_thumbnail_bytes("realpano123", 12, 0, 64, 32)
                    self.assertTrue(mock_get.called)
        finally:
            srv.DEMO_MODE = False

    def test_health_reports_demo_flag(self):
        srv.DEMO_MODE = True
        try:
            self.assertTrue(self.app.get("/health").get_json()["demo"])
        finally:
            srv.DEMO_MODE = False

    # ── Alignment confidence ──
    # The timeline's per-entry low_alignment flag is a copy of the
    # low_confidence flag the server sets here, so this is where the
    # threshold behavior is pinned down.

    def _align(self, ref, target, score):
        with patch.object(srv, "_fetch_thumbnail_bytes",
                          return_value=fake_jpeg()):
            with patch.object(srv, "_compute_ssim", return_value=score):
                return self.app.post("/auto-align", json={
                    "ref_pano_id": ref,
                    "target_pano_id": target,
                    "heading": 146.0,
                    "pitch": 0.0,
                }).get_json()

    def test_auto_align_flags_low_confidence_below_threshold(self):
        result = self._align("ref-low", "middle-low",
                             srv.LOW_ALIGNMENT_SSIM - 0.05)
        self.assertTrue(result["low_confidence"])
        self.assertLess(result["ssim_score"], srv.LOW_ALIGNMENT_SSIM)

    def test_auto_align_no_flag_above_threshold(self):
        result = self._align("ref-high", "middle-high",
                             srv.LOW_ALIGNMENT_SSIM + 0.20)
        self.assertFalse(result["low_confidence"])

    def test_auto_align_searches_widened_grid_on_central_frame(self):
        seen = []
        real_ssim = srv._compute_ssim

        def record_ssim(a, b):
            seen.append(a.shape)
            return real_ssim(a, b)

        with patch.object(srv, "_fetch_thumbnail_bytes",
                          return_value=fake_jpeg()):
            with patch.object(srv, "_compute_ssim", side_effect=record_ssim):
                self.app.post("/auto-align", json={
                    "ref_pano_id": "ref-grid",
                    "target_pano_id": "target-grid",
                    "heading": 146.0,
                    "pitch": 0.0,
                })

        expected_cells = len(srv.ALIGN_HEADING_OFFSETS) * len(srv.ALIGN_PITCH_OFFSETS)
        self.assertEqual(len(seen), expected_cells)
        # scored on the central portion of the frame, not the whole frame
        self.assertEqual(seen[0][1],
                         int(srv.COMPARE_W * srv.ALIGN_CENTER_FRACTION))

    # ── Crop helper ──

    def test_crop_region_function(self):
        img = np.full((100, 200, 3), 255, dtype=np.uint8)
        img[25:75, 50:150] = 128
        cropped = srv._crop_to_region(img, {"x": 0.25, "y": 0.25,
                                            "w": 0.5, "h": 0.5})
        self.assertEqual(cropped.shape[0], 50)
        self.assertEqual(cropped.shape[1], 100)
        self.assertTrue(np.all(cropped == 128))

    def test_crop_region_invalid_returns_original(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        result = srv._crop_to_region(img, {"x": 0.5, "y": 0.5,
                                           "w": 0.0, "h": 0.0})
        self.assertEqual(result.shape, img.shape)

    def test_central_region_for_alignment(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        center = srv._central_region(img, 0.6)
        self.assertEqual(center.shape[0], 60)
        self.assertEqual(center.shape[1], 120)

    # ── Aggregation rules ──

    def _records(self, improved=0, declined=0, same=0, cannot=0):
        recs = []
        recs += [{"verdict": "improved"}] * improved
        recs += [{"verdict": "declined"}] * declined
        recs += [{"verdict": "same"}] * same
        recs += [{"verdict": "cannot_assess",
                  "obstruction_cause": "tree growth"}] * cannot
        return recs

    def test_aggregate_improving(self):
        agg = srv.aggregate_results(self._records(improved=4, declined=2, same=1))
        self.assertEqual(agg["trajectory"], "improving")

    def test_aggregate_declining(self):
        agg = srv.aggregate_results(self._records(improved=1, declined=3, same=2))
        self.assertEqual(agg["trajectory"], "declining")

    def test_aggregate_stable_when_margin_under_two(self):
        agg = srv.aggregate_results(self._records(improved=3, declined=2, same=1))
        self.assertEqual(agg["trajectory"], "stable")

    def test_aggregate_insufficient_data(self):
        agg = srv.aggregate_results(self._records(improved=2, cannot=6))
        self.assertEqual(agg["trajectory"], "insufficient_data")
        self.assertEqual(agg["assessed"], 2)
        self.assertEqual(agg["not_assessed"], 6)
        self.assertEqual(agg["not_assessed_causes"]["tree growth"], 6)

    def test_aggregate_excludes_cannot_assess_from_math(self):
        # 3 improved vs 1 declined assessed; cannot_assess must not tip it
        agg = srv.aggregate_results(
            self._records(improved=3, declined=1, cannot=10))
        self.assertEqual(agg["trajectory"], "improving")

    def test_aggregate_endpoint(self):
        r = self.app.post("/aggregate", json={
            "results": self._records(improved=3, declined=1, same=1)})
        data = r.get_json()
        self.assertEqual(data["trajectory"], "improving")
        self.assertEqual(data["model"], srv.OLLAMA_MODEL)
        self.assertEqual(data["prompt_version"], srv.PROMPT_VERSION)

    # ── Prompt structure ──

    def test_prompt_structure(self):
        prompt = srv.VIA_PROMPT
        self.assertIn("{year_a}", prompt)
        self.assertIn("{year_b}", prompt)
        # enumeration before judgment
        self.assertLess(prompt.index("STEP 1"), prompt.index("STEP 2"))
        self.assertIn("List changes before", prompt)
        # verdicts defined in physical terms
        for word in ("improved", "declined", "same", "cannot_assess"):
            self.assertIn(word, prompt)
        # ignore list
        for word in ("vehicles", "people", "weather", "lighting", "season",
                     "trash bins", "market stalls", "scaffolding"):
            self.assertIn(word, prompt)
        # obstruction instruction
        self.assertIn("severe", prompt)
        self.assertIn("do not", prompt.lower())
        # schema and closing instruction
        self.assertIn('"verdict"', prompt)
        self.assertIn('"obstruction_cause"', prompt)
        self.assertTrue(prompt.strip().endswith("Return ONLY the JSON object."))

    def test_determinism_constants(self):
        self.assertEqual(srv.OLLAMA_TEMPERATURE, 0)
        self.assertIsInstance(srv.OLLAMA_SEED, int)

    # ── Image serving and cache ──

    def test_no_module_level_image_store(self):
        self.assertFalse(hasattr(srv, "_image_store"))

    def test_display_image_served_from_disk(self):
        img = np.full((50, 100, 3), 200, dtype=np.uint8)
        key = srv._store_display_image(img)
        r = self.app.get(f"/image/{key}")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.content_type, "image/png")
        self.assertGreater(len(r.data), 100)

    def test_image_key_validation(self):
        r = self.app.get("/image/../etc/passwd")
        self.assertIn(r.status_code, (404, 400))
        r = self.app.get("/image/view_notahexkey!")
        self.assertEqual(r.status_code, 404)

    def test_cache_eviction_oldest_first(self):
        import os
        import time
        old_cap = srv.CACHE_MAX_BYTES
        try:
            for p in srv._cache_files():
                p.unlink()
            # three ~40KB files under a 100KB cap: oldest must go
            payload = os.urandom(40 * 1024)
            paths = []
            for i in range(3):
                p = srv.CACHE_DIR / f"evict_test_{i}.jpg"
                p.write_bytes(payload)
                t = time.time() - (10 - i)
                os.utime(p, (t, t))
                paths.append(p)
            srv.CACHE_MAX_BYTES = 100 * 1024
            srv._evict_cache()
            self.assertFalse(paths[0].exists())
            self.assertTrue(paths[2].exists())
        finally:
            srv.CACHE_MAX_BYTES = old_cap
            for p in srv._cache_files():
                p.unlink()

    def test_clear_cache_endpoint(self):
        (srv.CACHE_DIR / "clear_test.jpg").write_bytes(b"x" * 100)
        r = self.app.post("/clear-cache")
        data = r.get_json()
        self.assertTrue(data["cleared"])
        self.assertGreaterEqual(data["files_removed"], 1)
        self.assertEqual(len(srv._cache_files()), 0)


class TestPromptBookSync(unittest.TestCase):
    """The prompt in server.py and the copy in docs/prompt-book.md must
    stay the same question. They are not byte-identical on purpose: the
    code doubles its braces because VIA_PROMPT is a format template, and
    the book hard-wraps for reading. This compares what the model
    actually receives, so an edit to one file without the other fails
    here instead of going unnoticed.
    """

    @staticmethod
    def _normalise(text):
        return " ".join(text.split())

    def test_prompt_book_matches_server_prompt(self):
        book_path = Path(__file__).resolve().parent.parent / "docs" / "prompt-book.md"
        self.assertTrue(book_path.exists(), "docs/prompt-book.md is missing")

        blocks = re.findall(r"```\w*\n(.*?)```", book_path.read_text(), re.S)
        self.assertTrue(blocks, "prompt-book.md has no fenced prompt block")

        served = srv.VIA_PROMPT.replace("{{", "{").replace("}}", "}")
        documented = blocks[0]

        self.assertEqual(
            self._normalise(documented),
            self._normalise(served),
            "docs/prompt-book.md no longer matches VIA_PROMPT in server.py. "
            "Update both in the same commit and bump PROMPT_VERSION.",
        )

    def test_prompt_version_is_recorded_in_the_book(self):
        book = (Path(__file__).resolve().parent.parent / "docs" / "prompt-book.md").read_text()
        self.assertIn(
            srv.PROMPT_VERSION, book,
            f"prompt-book.md does not mention version {srv.PROMPT_VERSION}",
        )
        
if __name__ == "__main__":
    unittest.main(verbosity=2)
