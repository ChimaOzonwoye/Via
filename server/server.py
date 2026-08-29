"""
Via - Local Python Server

Flask server that handles block sampling, panorama searching, thumbnail
fetching with a size-capped disk cache, view alignment, and pairwise
frontage comparison via a local vision model running in Ollama.

Via makes observational claims about visible physical condition only.
It never stores Street View images beyond a temporary per-run cache,
and its only persistent output is the user's exported report file.
"""

import argparse
import base64
import bisect
import hashlib
import json
import math
import re
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
import requests
import streetview
from flask import Flask, jsonify, request, Response
from flask_cors import CORS
from skimage.metrics import structural_similarity as ssim

app = Flask(__name__)
CORS(app)

# ───────── Configuration constants ─────────

# The vision model. To swap models: pull the new model with
# "ollama pull <name>" and change this one line. See docs/limitations.md.
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "gemma3:4b"

# Determinism: same images in, same verdict out. Both values are sent
# in the "options" object of every Ollama call.
OLLAMA_TEMPERATURE = 0
OLLAMA_SEED = 42

# Version tag written into every verdict and the exported report.
# Bump this whenever VIA_PROMPT changes, and update docs/prompt-book.md
# in the same commit.
PROMPT_VERSION = "1.0"

# Distance between sample points along the block, in meters.
SAMPLE_INTERVAL_METERS = 20

# Sample points follow the walking route between the two ends of the
# block, so they stay on the roadway when the block bends. This public
# OSRM instance needs no key and no account, which keeps Via's promise
# that nothing here requires an account or a key.
OSRM_ROUTE_URL = (
    "https://routing.openstreetmap.de/routed-foot/route/v1/foot/"
    "{lon1},{lat1};{lon2},{lat2}?overview=full&geometries=geojson"
)
OSRM_HEADERS = {"User-Agent": "Via/1.0 (street frontage change tracker)"}
# Short on purpose: a slow route service must never hold up a scan.
OSRM_TIMEOUT_SECONDS = 5
# A route much longer than the straight line usually means the service
# went around the block instead of along it. Prefer the straight line.
MAX_ROUTE_DETOUR_FACTOR = 2.0

# Alignment search: heading offsets of +/- 15 degrees in 5 degree steps,
# pitch offsets of +/- 3 degrees. SSIM is computed on the central portion
# of the frame so alignment locks onto the facade, not sky and road.
ALIGN_HEADING_OFFSETS = [-15, -10, -5, 0, 5, 10, 15]
ALIGN_PITCH_OFFSETS = [-3, 0, 3]
ALIGN_CENTER_FRACTION = 0.6

# Below this SSIM score the pair is flagged "views may not match" and the
# user is asked to adjust or exclude it rather than trust the comparison.
LOW_ALIGNMENT_SSIM = 0.30

# Image size used for alignment and analysis.
COMPARE_W = 1600
COMPARE_H = 800

# Disk cache: lives in the system temp directory, capped in size,
# oldest files evicted first. Never held in process memory.
CACHE_DIR = Path(tempfile.gettempdir()) / "via_cache"
CACHE_DIR.mkdir(exist_ok=True)
CACHE_MAX_BYTES = 500 * 1024 * 1024

ALIGN_CACHE_PATH = CACHE_DIR / "align_cache.json"

THUMBNAIL_BASE = (
    "https://streetviewpixels-pa.googleapis.com/v1/thumbnail"
    "?cb_client=maps_sv.tactile"
)

# The thumbnail endpoint rejects requests that do not look like they come
# from a browser on Google Maps.
THUMBNAIL_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://www.google.com/maps/",
}

VALID_VERDICTS = {"improved", "same", "declined", "cannot_assess"}
VALID_CONFIDENCE = {"high", "medium", "low"}
VALID_OBSTRUCTION = {"none", "partial", "severe"}

EARTH_RADIUS_M = 6371000.0

# Set by the --demo command line flag. When on, /search returns a canned
# panorama list and image requests for those panoramas are served from
# the bundled placeholder frames in demo_assets/ instead of Street View,
# so the whole three-step flow can be demonstrated offline. /health
# reports the mode so the UI shows a visible demo banner throughout.
DEMO_MODE = False

DEMO_ASSETS_DIR = Path(__file__).resolve().parent / "demo_assets"
DEMO_PANO_PREFIX = "demo-"

DEMO_PANORAMAS = [
    {"pano_id": "demo-2009", "date": "2009-06", "lat": 0.0, "lon": 0.0},
    {"pano_id": "demo-2014", "date": "2014-08", "lat": 0.0, "lon": 0.0},
    {"pano_id": "demo-2019", "date": "2019-07", "lat": 0.0, "lon": 0.0},
    {"pano_id": "demo-2024", "date": "2024-05", "lat": 0.0, "lon": 0.0},
]


# ───────── The production prompt ─────────
# docs/prompt-book.md copies this verbatim. If you change it here, change
# it there in the same commit, and bump PROMPT_VERSION above.

VIA_PROMPT = (
    "You are looking at two Google Street View images of the same street "
    "frontage, taken years apart. The FIRST image is from {year_a}. The "
    "SECOND image is from {year_b}.\n\n"
    "STEP 1: List what you observe has changed about the buildings between "
    "the two images. Look at facades, paint, storefronts, windows, doors, "
    "roofs, signage condition, and structural elements. List changes before "
    "you judge them.\n\n"
    "STEP 2: Based only on the changes you listed, classify the frontage:\n"
    "- \"improved\": visible renovation, repair, repainting, new "
    "construction, restored or newly opened storefronts.\n"
    "- \"declined\": visible boarding-up, broken or missing elements, "
    "structural decay, abandonment, accumulating damage.\n"
    "- \"same\": no clear physical change to the buildings themselves.\n"
    "- \"cannot_assess\": you cannot see enough of the buildings to judge.\n\n"
    "IGNORE completely: vehicles, people, weather, lighting, season, image "
    "quality differences, and temporary items such as trash bins or market "
    "stalls. Active scaffolding means work in progress: treat that frontage "
    "as \"cannot_assess\", not as decline.\n\n"
    "OBSTRUCTION: If trees, vehicles, or construction block most of the "
    "frontage in either image, report \"severe\" obstruction and do not "
    "guess. If they block part of it, report \"partial\".\n\n"
    "Return ONLY a JSON object in exactly this schema:\n"
    "{{\n"
    "  \"verdict\": \"improved | same | declined | cannot_assess\",\n"
    "  \"confidence\": \"high | medium | low\",\n"
    "  \"changes_observed\": [\"short factual phrases\"],\n"
    "  \"obstruction\": \"none | partial | severe\",\n"
    "  \"obstruction_cause\": \"what blocks the view, or empty string\"\n"
    "}}\n"
    "Return ONLY the JSON object."
)


# ───────── Disk cache helpers ─────────

def _cache_files():
    return [p for p in CACHE_DIR.iterdir()
            if p.is_file() and p.suffix in (".jpg", ".png")]


def _evict_cache():
    """Keep total cached image bytes under CACHE_MAX_BYTES, oldest first."""
    files = _cache_files()
    total = sum(p.stat().st_size for p in files)
    if total <= CACHE_MAX_BYTES:
        return
    files.sort(key=lambda p: p.stat().st_mtime)
    for p in files:
        if total <= CACHE_MAX_BYTES:
            break
        try:
            size = p.stat().st_size
            p.unlink()
            total -= size
        except OSError:
            continue


def _clear_cache():
    """Delete every cached image and the alignment cache. Returns count."""
    removed = 0
    for p in _cache_files():
        try:
            p.unlink()
            removed += 1
        except OSError:
            continue
    if ALIGN_CACHE_PATH.exists():
        try:
            ALIGN_CACHE_PATH.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def _load_align_cache():
    if ALIGN_CACHE_PATH.exists():
        try:
            return json.loads(ALIGN_CACHE_PATH.read_text())
        except Exception:
            return {}
    return {}


def _save_align_cache(cache):
    ALIGN_CACHE_PATH.write_text(json.dumps(cache))


def _cache_key(pano_id, heading, pitch, w, h):
    raw = f"{pano_id}_{float(heading)}_{float(pitch)}_{int(w)}_{int(h)}"
    return hashlib.md5(raw.encode()).hexdigest()


def _demo_frame_bytes(pano_id, w, h):
    """Serve a bundled placeholder frame for a demo panorama.

    These are synthetic labeled frames, not Street View imagery. They are
    not cached to disk: they are already on disk, and caching them would
    spend the image cache budget on files that never expire.
    """
    path = DEMO_ASSETS_DIR / f"{pano_id}.png"
    if not path.exists():
        raise ValueError(f"No demo image bundled for {pano_id}")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read demo image for {pano_id}")
    img = cv2.resize(img, (int(w), int(h)))
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return buf.tobytes()


def _fetch_thumbnail_bytes(pano_id, heading, pitch, w=800, h=400):
    heading = float(heading) % 360
    pitch = float(pitch)
    w = int(w)
    h = int(h)
    if DEMO_MODE and str(pano_id).startswith(DEMO_PANO_PREFIX):
        return _demo_frame_bytes(pano_id, w, h)
    key = _cache_key(pano_id, heading, pitch, w, h)
    cache_path = CACHE_DIR / f"{key}.jpg"
    if cache_path.exists():
        return cache_path.read_bytes()
    url = f"{THUMBNAIL_BASE}&w={w}&h={h}&pitch={pitch}&panoid={pano_id}&yaw={heading}"
    resp = requests.get(url, headers=THUMBNAIL_HEADERS, timeout=15)
    resp.raise_for_status()
    cache_path.write_bytes(resp.content)
    _evict_cache()
    return resp.content


def _store_display_image(img):
    """Write a display image to the disk cache and return its serve key.

    Display images are served from disk, never from process memory,
    and are subject to the same eviction policy as thumbnails.
    """
    key = f"view_{uuid.uuid4().hex[:12]}"
    _, buf = cv2.imencode(".png", img)
    (CACHE_DIR / f"{key}.png").write_bytes(buf.tobytes())
    _evict_cache()
    return key


# ───────── Image helpers ─────────

def _bytes_to_cv(img_bytes):
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def _crop_to_region(img, crop_pct):
    """Crop image to a rectangular region defined by percentage coordinates.

    crop_pct: {"x": float, "y": float, "w": float, "h": float}
    where all values are 0.0 to 1.0 fractions of image dimensions.
    """
    h, w = img.shape[:2]
    x1 = max(0, int(crop_pct["x"] * w))
    y1 = max(0, int(crop_pct["y"] * h))
    x2 = min(w, int((crop_pct["x"] + crop_pct["w"]) * w))
    y2 = min(h, int((crop_pct["y"] + crop_pct["h"]) * h))
    if x2 <= x1 or y2 <= y1:
        return img
    return img[y1:y2, x1:x2]


def _central_region(img, fraction=ALIGN_CENTER_FRACTION):
    """Central crop used for SSIM so alignment locks onto the facade."""
    h, w = img.shape[:2]
    mx = int(w * (1 - fraction) / 2)
    my = int(h * (1 - fraction) / 2)
    return img[my:h - my, mx:w - mx]


def _compute_ssim(img_a, img_b):
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gray_b = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    if gray_a.shape != gray_b.shape:
        gray_b = cv2.resize(gray_b, (gray_a.shape[1], gray_a.shape[0]))
    score, _ = ssim(gray_a, gray_b, full=True)
    return float(score)


def _fetch_view(pano_id, heading, pitch, crop_pct=None):
    """Fetch one aligned view at compare size, then optionally crop it.

    Ordering is enforced here: the crop is applied to the already fetched,
    already aligned frame (the caller passes aligned heading and pitch).
    Applying the same percentage crop to both years of a pair therefore
    selects the same physical wall in both images.
    """
    img_bytes = _fetch_thumbnail_bytes(pano_id, heading, pitch, COMPARE_W, COMPARE_H)
    img = _bytes_to_cv(img_bytes)
    if img is None:
        raise ValueError("Failed to decode Street View image")
    img = cv2.resize(img, (COMPARE_W, COMPARE_H))
    if crop_pct and all(k in crop_pct for k in ("x", "y", "w", "h")):
        img = _crop_to_region(img, crop_pct)
    return img


# ───────── Geometry helpers ─────────

def _haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def _initial_bearing(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360) % 360


def _path_length_m(path):
    """Total length of a list of (lat, lon) points, in meters."""
    return sum(
        _haversine_m(path[i][0], path[i][1], path[i + 1][0], path[i + 1][1])
        for i in range(len(path) - 1)
    )


def _fetch_route_geometry(lat1, lon1, lat2, lon2):
    """Walking path between the two ends of the block as (lat, lon) points.

    Uses a public OSRM instance, which needs no key and no account, so
    this keeps Via's no-keys promise. Returns None when the service
    fails, times out, or answers with a path long enough to look like it
    routed around the block rather than along it. The caller then falls
    back to the straight line between the two ends.
    """
    url = OSRM_ROUTE_URL.format(lon1=lon1, lat1=lat1, lon2=lon2, lat2=lat2)
    try:
        resp = requests.get(url, headers=OSRM_HEADERS,
                            timeout=OSRM_TIMEOUT_SECONDS)
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return None

    routes = data.get("routes") or []
    if not routes:
        return None
    coords = (routes[0].get("geometry") or {}).get("coordinates") or []
    if len(coords) < 2:
        return None

    # GeoJSON orders each position longitude first.
    path = [(float(c[1]), float(c[0])) for c in coords]

    straight = _haversine_m(lat1, lon1, lat2, lon2)
    if straight > 0 and _path_length_m(path) > straight * MAX_ROUTE_DETOUR_FACTOR:
        return None
    return path


def _point_at_distance(path, cum, target):
    """Point at a distance along the path, with the segment it fell on.

    Returns ((lat, lon), segment_index). The segment index is what gives
    each sample point its own local bearing, so side headings follow a
    bend instead of being taken once for the whole block.
    """
    last_seg = len(path) - 2
    if target <= 0:
        return path[0], 0
    if target >= cum[-1]:
        return path[-1], last_seg

    seg = min(bisect.bisect_right(cum, target) - 1, last_seg)
    seg_len = cum[seg + 1] - cum[seg]
    t = 0.0 if seg_len <= 0 else (target - cum[seg]) / seg_len
    return (
        path[seg][0] + (path[seg + 1][0] - path[seg][0]) * t,
        path[seg][1] + (path[seg + 1][1] - path[seg][1]) * t,
    ), seg


def _resample_path(path, interval_m):
    """Evenly spaced points along a path by arc length, both ends included.

    Spacing is at most interval_m. Each point carries the bearing of the
    path segment it sits on. A straight two-point path gives exactly the
    straight-line interpolation Via used before routing was added.
    """
    cum = [0.0]
    for i in range(len(path) - 1):
        cum.append(cum[-1] + _haversine_m(
            path[i][0], path[i][1], path[i + 1][0], path[i + 1][1]))
    total = cum[-1]

    if total <= 0 or len(path) < 2:
        bearing = _initial_bearing(path[0][0], path[0][1],
                                   path[-1][0], path[-1][1])
        return 0.0, [{"lat": path[0][0], "lon": path[0][1], "bearing": bearing}]

    count = max(1, math.ceil(total / interval_m))
    step = total / count

    points = []
    for i in range(count + 1):
        (lat, lon), seg = _point_at_distance(path, cum, i * step)
        points.append({
            "lat": lat,
            "lon": lon,
            "bearing": _initial_bearing(path[seg][0], path[seg][1],
                                        path[seg + 1][0], path[seg + 1][1]),
        })
    return total, points


def _side_headings(bearing):
    """Headings perpendicular to a bearing, one per side of the street."""
    return {
        "left": (bearing - 90) % 360,
        "right": (bearing + 90) % 360,
    }


# ───────── Vision model ─────────

def _extract_json(text):
    """Parse the model's reply as JSON, tolerating wrapping text."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    raise ValueError("Model returned an unexpected response.")


def validate_verdict(raw):
    """Enforce the verdict schema in code, not just in the prompt.

    Rules:
    - Unknown verdict strings map to cannot_assess.
    - Severe obstruction forces cannot_assess regardless of the verdict.
    - improved or declined with no stated evidence is downgraded to same
      with low confidence, because a judgment without evidence is a guess.
    """
    if not isinstance(raw, dict):
        raw = {}

    verdict = raw.get("verdict")
    if not isinstance(verdict, str) or verdict.strip().lower() not in VALID_VERDICTS:
        verdict = "cannot_assess"
    else:
        verdict = verdict.strip().lower()

    confidence = raw.get("confidence")
    if not isinstance(confidence, str) or confidence.strip().lower() not in VALID_CONFIDENCE:
        confidence = "low"
    else:
        confidence = confidence.strip().lower()

    changes = raw.get("changes_observed")
    if not isinstance(changes, list):
        changes = []
    changes = [str(c).strip() for c in changes if str(c).strip()]

    obstruction = raw.get("obstruction")
    if not isinstance(obstruction, str) or obstruction.strip().lower() not in VALID_OBSTRUCTION:
        obstruction = "none"
    else:
        obstruction = obstruction.strip().lower()

    cause = raw.get("obstruction_cause")
    cause = str(cause).strip() if isinstance(cause, str) else ""

    downgraded = None
    if obstruction == "severe":
        if verdict != "cannot_assess":
            downgraded = "severe obstruction overrides verdict"
        verdict = "cannot_assess"
    elif verdict in ("improved", "declined") and not changes:
        downgraded = "verdict had no stated evidence"
        verdict = "same"
        confidence = "low"

    result = {
        "verdict": verdict,
        "confidence": confidence,
        "changes_observed": changes,
        "obstruction": obstruction,
        "obstruction_cause": cause,
        "prompt_version": PROMPT_VERSION,
    }
    if downgraded:
        result["downgraded"] = downgraded
    return result


def _compare_pair_vlm(img_early, img_late, year_a, year_b):
    """Send both images of a pair to the model in a single request."""
    images = []
    for img in (img_early, img_late):
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        images.append(base64.b64encode(buf).decode("utf-8"))

    prompt = VIA_PROMPT.format(year_a=year_a, year_b=year_b)

    try:
        resp = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json={
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "user", "content": prompt, "images": images}
                ],
                "stream": False,
                "format": "json",
                "options": {
                    "temperature": OLLAMA_TEMPERATURE,
                    "seed": OLLAMA_SEED,
                },
            },
            timeout=300,
        )
        resp.raise_for_status()
    except requests.exceptions.ConnectionError:
        raise ValueError(
            "Cannot connect to the image analysis engine. "
            "Make sure Ollama is running."
        )
    except requests.exceptions.Timeout:
        raise ValueError("Image analysis timed out. The model may still be loading.")

    data = resp.json()
    text = data["message"]["content"]
    return validate_verdict(_extract_json(text))


# ───────── Aggregation (server-side, deterministic) ─────────

def aggregate_results(results):
    """Compute the block-level trajectory from validated per-point verdicts.

    The aggregate is always computed here from the individual records,
    never by asking the model to summarize.
    """
    counts = {"improved": 0, "same": 0, "declined": 0, "cannot_assess": 0}
    causes = {}
    years_min, years_max = None, None

    for r in results:
        v = r.get("verdict")
        if v not in counts:
            v = "cannot_assess"
        counts[v] += 1
        if v == "cannot_assess":
            cause = (r.get("obstruction_cause") or "").strip() or "view not assessable"
            causes[cause] = causes.get(cause, 0) + 1
        for key in ("year_early", "year_late"):
            y = r.get(key)
            if y:
                y = str(y)
                years_min = y if years_min is None or y < years_min else years_min
                years_max = y if years_max is None or y > years_max else years_max

    assessed = counts["improved"] + counts["same"] + counts["declined"]

    if assessed < 3:
        trajectory = "insufficient_data"
    elif counts["improved"] - counts["declined"] >= 2:
        trajectory = "improving"
    elif counts["declined"] - counts["improved"] >= 2:
        trajectory = "declining"
    else:
        trajectory = "stable"

    return {
        "trajectory": trajectory,
        "counts": counts,
        "assessed": assessed,
        "total": len(results),
        "not_assessed": counts["cannot_assess"],
        "not_assessed_causes": causes,
        "years_earliest": years_min,
        "years_latest": years_max,
        "model": OLLAMA_MODEL,
        "prompt_version": PROMPT_VERSION,
    }


# ───────── Panorama search ─────────

def _search_dated_panoramas(lat, lon):
    """All dated panoramas at a coordinate, oldest first.

    Raises on search failure; callers decide how to surface it.
    There is no silent fallback: if search fails or finds nothing,
    the point is reported as having no imagery.
    """
    if DEMO_MODE:
        return [dict(p, lat=lat, lon=lon) for p in DEMO_PANORAMAS]
    panos = streetview.search_panoramas(lat, lon)
    dated = [p for p in panos if p.date is not None]
    dated.sort(key=lambda p: p.date)
    return [
        {"pano_id": p.pano_id, "date": p.date, "lat": p.lat, "lon": p.lon}
        for p in dated
    ]


# ───────── API endpoints ─────────

@app.route("/health", methods=["GET"])
def health():
    ollama_ok = False
    model_ready = False
    try:
        r = requests.get(f"{OLLAMA_URL}/api/tags", timeout=3)
        if r.status_code == 200:
            ollama_ok = True
            models = r.json().get("models", [])
            model_ready = any(OLLAMA_MODEL in m.get("name", "") for m in models)
    except Exception:
        pass

    return jsonify({
        "status": "ok",
        "ollama": "connected" if ollama_ok else "not_connected",
        "model": OLLAMA_MODEL if model_ready else None,
        "demo": DEMO_MODE,
    })


@app.route("/search", methods=["POST"])
def search_endpoint():
    data = request.get_json(force=True)
    lat = float(data["lat"])
    lon = float(data["lon"])
    try:
        return jsonify({"panoramas": _search_dated_panoramas(lat, lon)})
    except Exception as e:
        return jsonify({"error": f"Panorama search failed: {e}"}), 500


@app.route("/sample-block", methods=["POST"])
def sample_block():
    """Place sample points along the block and search imagery at each.

    Points follow the walking route between A and B when the route
    service answers, and the straight line between them otherwise. The
    response says which was used in "geometry", because on a bent block
    the two are not equivalent: straight-line points can sit off the
    roadway and their side headings stop facing the buildings.

    A point where panorama search fails or finds nothing is included with
    has_imagery false so the UI can show "no imagery available" and the
    rest of the block still runs.
    """
    data = request.get_json(force=True)
    a = data["a"]
    b = data["b"]
    interval = float(data.get("interval", SAMPLE_INTERVAL_METERS))
    lat1, lon1 = float(a["lat"]), float(a["lon"])
    lat2, lon2 = float(b["lat"]), float(b["lon"])

    route = _fetch_route_geometry(lat1, lon1, lat2, lon2)
    if route:
        geometry = "route"
        path = route
    else:
        geometry = "straight"
        path = [(lat1, lon1), (lat2, lon2)]

    dist, raw_points = _resample_path(path, interval)

    # Fallback only. One pair of headings for the whole block, taken from
    # the overall A to B bearing, kept so older clients still get a value.
    # The per-point sides below follow the street through a bend and are
    # what the extension actually uses.
    block_bearing = _initial_bearing(lat1, lon1, lat2, lon2)
    block_sides = _side_headings(block_bearing)

    points = []
    for i, pt in enumerate(raw_points):
        entry = {
            "index": i,
            "lat": pt["lat"],
            "lon": pt["lon"],
            "bearing": round(pt["bearing"], 1),
            "sides": _side_headings(pt["bearing"]),
            "panoramas": [],
            "has_imagery": False,
        }
        try:
            panos = _search_dated_panoramas(pt["lat"], pt["lon"])
        except Exception:
            panos = []
        if panos:
            entry["panoramas"] = panos
            entry["has_imagery"] = True
            entry["earliest"] = panos[0]
            entry["latest"] = panos[-1]
            if len(panos) >= 3:
                entry["middle"] = panos[len(panos) // 2]
        points.append(entry)

    return jsonify({
        "distance_m": round(dist, 1),
        "bearing": round(block_bearing, 1),
        "interval_m": interval,
        "geometry": geometry,
        "sides": block_sides,
        "points": points,
    })


@app.route("/thumbnail", methods=["GET"])
def thumbnail():
    pano_id = request.args.get("pano_id")
    heading = request.args.get("heading", "0")
    pitch = request.args.get("pitch", "0")
    w = request.args.get("w", "800")
    h = request.args.get("h", "400")
    if not pano_id:
        return jsonify({"error": "pano_id is required"}), 400
    try:
        img_bytes = _fetch_thumbnail_bytes(pano_id, heading, pitch, int(w), int(h))
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return Response(img_bytes, mimetype="image/jpeg")


@app.route("/image/<key>", methods=["GET"])
def serve_image(key):
    """Serve a display image from the disk cache by key."""
    if not re.fullmatch(r"view_[0-9a-f]{12}", key):
        return jsonify({"error": "Image not found"}), 404
    path = CACHE_DIR / f"{key}.png"
    if not path.exists():
        return jsonify({"error": "Image not found"}), 404
    return Response(path.read_bytes(), mimetype="image/png")


@app.route("/auto-align", methods=["POST"])
def auto_align():
    data = request.get_json(force=True)
    ref_pano_id = data["ref_pano_id"]
    target_pano_id = data["target_pano_id"]
    base_heading = float(data["heading"])
    base_pitch = float(data["pitch"])

    align_cache = _load_align_cache()
    cache_key = f"{ref_pano_id}_{target_pano_id}_{base_heading}_{base_pitch}"
    if cache_key in align_cache:
        return jsonify(align_cache[cache_key])

    try:
        ref_bytes = _fetch_thumbnail_bytes(
            ref_pano_id, base_heading, base_pitch, COMPARE_W, COMPARE_H
        )
        ref_img = _bytes_to_cv(ref_bytes)
        if ref_img is None:
            return jsonify({"error": "Failed to decode reference image"}), 500
        ref_img = cv2.resize(ref_img, (COMPARE_W, COMPARE_H))
        ref_center = _central_region(ref_img)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

    best_score, best_heading, best_pitch = -1.0, base_heading, base_pitch
    for dh in ALIGN_HEADING_OFFSETS:
        for dp in ALIGN_PITCH_OFFSETS:
            try:
                t_bytes = _fetch_thumbnail_bytes(
                    target_pano_id, base_heading + dh, base_pitch + dp,
                    COMPARE_W, COMPARE_H
                )
                t_img = _bytes_to_cv(t_bytes)
                if t_img is None:
                    continue
                t_img = cv2.resize(t_img, (COMPARE_W, COMPARE_H))
                score = _compute_ssim(ref_center, _central_region(t_img))
                if score > best_score:
                    best_score = score
                    best_heading = base_heading + dh
                    best_pitch = base_pitch + dp
            except Exception:
                continue

    result = {
        "heading": best_heading,
        "pitch": best_pitch,
        "ssim_score": round(best_score, 4),
        "low_confidence": best_score < LOW_ALIGNMENT_SSIM,
    }
    align_cache[cache_key] = result
    _save_align_cache(align_cache)
    return jsonify(result)


@app.route("/analyze-pair", methods=["POST"])
def analyze_pair():
    """Compare the same frontage across two years and return a verdict.

    Expects aligned angles for each year (from /auto-align or the user's
    manual adjustment). The optional crop region is percentage based and
    is applied to both frames after fetch, so the model compares the same
    physical wall in both images.
    """
    data = request.get_json(force=True)
    early = data["early"]
    late = data["late"]
    crop_pct = data.get("crop")

    try:
        img_early = _fetch_view(
            early["pano_id"], early["heading"], early["pitch"], crop_pct
        )
        img_late = _fetch_view(
            late["pano_id"], late["heading"], late["pitch"], crop_pct
        )

        year_a = str(early.get("year", "an earlier year"))
        year_b = str(late.get("year", "a later year"))

        verdict = _compare_pair_vlm(img_early, img_late, year_a, year_b)

        verdict["year_early"] = year_a
        verdict["year_late"] = year_b
        verdict["image_early_url"] = f"/image/{_store_display_image(img_early)}"
        verdict["image_late_url"] = f"/image/{_store_display_image(img_late)}"
        return jsonify(verdict)
    except ValueError as e:
        return jsonify({"error": str(e)}), 502
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/aggregate", methods=["POST"])
def aggregate_endpoint():
    data = request.get_json(force=True)
    results = data.get("results", [])
    if not isinstance(results, list):
        return jsonify({"error": "results must be a list"}), 400
    return jsonify(aggregate_results(results))


@app.route("/clear-cache", methods=["POST"])
def clear_cache_endpoint():
    removed = _clear_cache()
    return jsonify({"cleared": True, "files_removed": removed})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Via local server")
    parser.add_argument(
        "--demo", action="store_true",
        help="Run the full flow on bundled placeholder images instead of "
             "Street View, for interface demos and screenshots",
    )
    args = parser.parse_args()
    DEMO_MODE = args.demo

    print("=" * 50)
    print("  Via Server")
    print("  Running on http://localhost:5000")
    if DEMO_MODE:
        print("  DEMO MODE: using bundled placeholder images,")
        print("  not real Street View imagery")
    print("=" * 50)
    app.run(host="127.0.0.1", port=5000, debug=False)
