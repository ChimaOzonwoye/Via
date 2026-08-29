"""
Via - Panorama Reprojection Benchmark

A measurement script, not part of the server and not imported by it.

It answers one question: is it worth fetching each panorama once as tiles
and generating every view locally by reprojection, instead of asking the
thumbnail endpoint for one rendered view at a time?

For one real pair of panorama ids it runs the alignment search Via
performs today and the same search done by local reprojection, and
reports for each: HTTP requests, bytes transferred, wall clock time, and
the best SSIM score reached. The panorama path is measured at zoom 3 and
zoom 4 separately.

The reprojected views are rendered at the same size as the server's
COMPARE_W by COMPARE_H output. The thumbnail endpoint does not document
its field of view, and a panorama's own orientation is not the compass,
so the script first calibrates both against a reference thumbnail and
reports how closely the two paths can be made to agree. That agreement
number is the go or no-go for routing production traffic through
reprojection.

Usage:
    python bench_panorama.py
    python bench_panorama.py <early_pano_id> <late_pano_id> <heading>

Last measured, on the Rome 2008 and 2025 pair at heading 146:

    approach              reqs     bytes    wall   best SSIM   framing
    thumbnail (current)     22   1.93 MB   13.2s      0.3971       n/a
    panorama zoom 3         64   1.22 MB   32.4s      0.3813    0.4494
    panorama zoom 4        256   3.25 MB  130.1s      0.3539    0.4492

The conclusion was not to route production traffic through reprojection.
Requests rose from 22 to 64 at zoom 3 and to 256 at zoom 4, wall clock
rose with them, and zoom 4 moved more bytes than the thumbnails it was
meant to replace. Only zoom 3 saved bytes, and only about a third.

The blocking result is the framing column: a view reprojected from the
panorama and a thumbnail requested at the same angles agree to SSIM 0.45,
far below the 0.9 an equivalent view would need. Until that gap is
understood, the two paths do not render the same thing, so one cannot
stand in for the other. The calibrated field of view landed at 94 degrees
at both zooms, and the panorama yaw offsets agreed to within about 9
degrees, so the sweep is finding a real optimum rather than noise. The
likely causes are in the projection model, not the search: the thumbnail
endpoint may not be a plain pinhole render at one field of view, or the
pitch or roll convention may differ.

The half of the premise that did hold: once a panorama is in memory,
views really are close to free. The 21-cell grid took 1.0s with no
requests, and a 31x7 grid took 10s with no requests. On this pair the
finer grid found no better alignment than the coarse one, so the prize
that motivated the change did not appear here either.
"""

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import server as srv
import streetview
from streetview import download as sv_download
from streetview.tools import crop_bottom_and_right_black_border

# Same Rome pair the determinism test uses: 2008 and 2025 at Largo Preneste.
DEFAULT_EARLY = "47x1tHcNc-nd5wD3i-aQEw"
DEFAULT_LATE = "Dpgy8eH_lXO4vkldh5-wvw"
DEFAULT_HEADING = 146.0
DEFAULT_PITCH = 0.0

ZOOM_LEVELS = [3, 4]

# Coarse then fine sweep for the two unknowns: the thumbnail endpoint's
# horizontal field of view, and where the panorama's own zero heading sits.
FOV_COARSE = range(60, 131, 10)
YAW_COARSE = range(-180, 180, 10)


# ───────── HTTP accounting ─────────

class Meter:
    """Counts requests and bytes for whatever runs inside it."""

    def __init__(self):
        self.requests = 0
        self.bytes = 0

    def note(self, payload):
        self.requests += 1
        self.bytes += len(payload)


_meter = Meter()
_real_get = requests.get


def _counting_get(url, **kwargs):
    # The tile endpoint refuses requests that do not look like a browser
    # on Google Maps, the same way the thumbnail endpoint does, and the
    # streetview package sends no headers at all.
    if "streetviewpixels-pa.googleapis.com" in str(url):
        kwargs.setdefault("headers", srv.THUMBNAIL_HEADERS)
    resp = _real_get(url, **kwargs)
    _meter.note(resp.content)
    return resp


def _tile_url(pano_id, zoom, x, y):
    """Tile URL with the client parameter the endpoint requires.

    The streetview package builds this URL without cb_client, and the
    endpoint answers 403 without it. Together with the missing headers
    above, that means the package's get_panorama cannot reach live
    imagery unmodified; Via would have to carry both fixes.
    """
    return (
        "https://streetviewpixels-pa.googleapis.com/v1/tile"
        f"?cb_client=maps_sv.tactile&panoid={pano_id}&x={x}&y={y}&zoom={zoom}"
    )


def _install_patches():
    requests.get = _counting_get
    sv_download.requests.get = _counting_get
    sv_download.make_download_url = _tile_url


# ───────── Reprojection ─────────

def reproject(pano, heading, pitch, hfov_deg, w, h, yaw_offset=0.0):
    """Render one pinhole view out of an equirectangular panorama.

    Inverse mapping with bilinear sampling: for every output pixel, work
    out which direction it looks in, then read that direction out of the
    panorama.
    """
    pano_h, pano_w = pano.shape[:2]
    f = (w / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)

    u = np.arange(w, dtype=np.float32) - (w - 1) / 2.0
    v = (h - 1) / 2.0 - np.arange(h, dtype=np.float32)
    x, y = np.meshgrid(u, v)
    z = np.full_like(x, f)

    p = math.radians(pitch)
    cp, sp = math.cos(p), math.sin(p)
    y, z = y * cp - z * sp, y * sp + z * cp

    a = math.radians(heading + yaw_offset)
    ca, sa = math.cos(a), math.sin(a)
    x, z = x * ca + z * sa, -x * sa + z * ca

    norm = np.sqrt(x * x + y * y + z * z)
    lon = np.arctan2(x, z)
    lat = np.arcsin(np.clip(y / norm, -1.0, 1.0))

    map_x = (((lon / (2 * np.pi)) + 0.5) * pano_w).astype(np.float32)
    map_y = ((0.5 - lat / np.pi) * pano_h).astype(np.float32)
    return cv2.remap(pano, map_x, map_y, cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_WRAP)


def fetch_panorama(pano_id, zoom):
    """Stitched, border-cropped panorama as an OpenCV image."""
    img = streetview.get_panorama(pano_id, zoom=zoom, multi_threaded=False)
    img = crop_bottom_and_right_black_border(img)
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


# ───────── The two paths ─────────

def thumbnail_search(ref_pano, target_pano, heading, pitch):
    """The alignment search exactly as the server runs it today."""
    start = time.time()
    before = (_meter.requests, _meter.bytes)

    ref = srv._bytes_to_cv(srv._fetch_thumbnail_bytes(
        ref_pano, heading, pitch, srv.COMPARE_W, srv.COMPARE_H))
    ref = cv2.resize(ref, (srv.COMPARE_W, srv.COMPARE_H))
    ref_center = srv._central_region(ref)

    best = -1.0
    for dh in srv.ALIGN_HEADING_OFFSETS:
        for dp in srv.ALIGN_PITCH_OFFSETS:
            img = srv._bytes_to_cv(srv._fetch_thumbnail_bytes(
                target_pano, heading + dh, pitch + dp,
                srv.COMPARE_W, srv.COMPARE_H))
            img = cv2.resize(img, (srv.COMPARE_W, srv.COMPARE_H))
            best = max(best, srv._compute_ssim(
                ref_center, srv._central_region(img)))

    return {
        "requests": _meter.requests - before[0],
        "bytes": _meter.bytes - before[1],
        "seconds": time.time() - start,
        "best_ssim": best,
        "reference": ref,
    }


def calibrate(pano, reference_view, heading, pitch):
    """Find the field of view and pano orientation matching a thumbnail.

    Returns (hfov, yaw_offset, ssim). This costs no requests: the
    panorama is already in memory and every candidate view is local.
    """
    ref_center = srv._central_region(reference_view)
    small = (srv.COMPARE_W // 4, srv.COMPARE_H // 4)
    ref_small = cv2.resize(ref_center, small)

    best = (-1.0, 90.0, 0.0)
    for hfov in FOV_COARSE:
        for yaw in YAW_COARSE:
            view = reproject(pano, heading, pitch, hfov,
                             srv.COMPARE_W // 4, srv.COMPARE_H // 4, yaw)
            score = srv._compute_ssim(
                ref_small, cv2.resize(srv._central_region(view), small))
            if score > best[0]:
                best = (score, float(hfov), float(yaw))

    # refine around the coarse winner, at full size
    _, hfov0, yaw0 = best
    best = (-1.0, hfov0, yaw0)
    for hfov in np.arange(hfov0 - 6, hfov0 + 6.1, 2.0):
        for yaw in np.arange(yaw0 - 6, yaw0 + 6.1, 1.0):
            view = reproject(pano, heading, pitch, float(hfov),
                             srv.COMPARE_W, srv.COMPARE_H, float(yaw))
            score = srv._compute_ssim(ref_center, srv._central_region(view))
            if score > best[0]:
                best = (score, float(hfov), float(yaw))
    return best[1], best[2], best[0]


def panorama_search(ref_pano_id, target_pano_id, heading, pitch, zoom,
                    reference_view):
    """The same search, but every view rendered locally from two panoramas."""
    start = time.time()
    before = (_meter.requests, _meter.bytes)

    ref_pano = fetch_panorama(ref_pano_id, zoom)
    target_pano = fetch_panorama(target_pano_id, zoom)
    fetch_seconds = time.time() - start
    fetched = (_meter.requests - before[0], _meter.bytes - before[1])

    hfov, yaw_offset, agreement = calibrate(
        ref_pano, reference_view, heading, pitch)

    ref_view = reproject(ref_pano, heading, pitch, hfov,
                         srv.COMPARE_W, srv.COMPARE_H, yaw_offset)
    ref_center = srv._central_region(ref_view)

    grid_start = time.time()
    best_grid = -1.0
    for dh in srv.ALIGN_HEADING_OFFSETS:
        for dp in srv.ALIGN_PITCH_OFFSETS:
            view = reproject(target_pano, heading + dh, pitch + dp, hfov,
                             srv.COMPARE_W, srv.COMPARE_H, yaw_offset)
            best_grid = max(best_grid, srv._compute_ssim(
                ref_center, srv._central_region(view)))
    grid_seconds = time.time() - grid_start

    # The point of the change: with the panorama in memory a finer search
    # costs no extra requests, only local time.
    fine_start = time.time()
    best_fine = -1.0
    for dh in np.arange(-15, 15.1, 1.0):
        for dp in np.arange(-3, 3.1, 1.0):
            view = reproject(target_pano, heading + float(dh),
                             pitch + float(dp), hfov,
                             srv.COMPARE_W, srv.COMPARE_H, yaw_offset)
            best_fine = max(best_fine, srv._compute_ssim(
                ref_center, srv._central_region(view)))
    fine_seconds = time.time() - fine_start

    return {
        "zoom": zoom,
        "pano_size": f"{ref_pano.shape[1]}x{ref_pano.shape[0]}",
        "requests": fetched[0],
        "bytes": fetched[1],
        "fetch_seconds": fetch_seconds,
        "seconds": fetch_seconds + grid_seconds,
        "grid_seconds": grid_seconds,
        "fine_seconds": fine_seconds,
        "best_ssim": best_grid,
        "best_ssim_fine": best_fine,
        "hfov": hfov,
        "yaw_offset": yaw_offset,
        "agreement_ssim": agreement,
    }


# ───────── Report ─────────

def mb(n):
    return f"{n / (1024 * 1024):.2f} MB"


def main():
    early, late = DEFAULT_EARLY, DEFAULT_LATE
    heading, pitch = DEFAULT_HEADING, DEFAULT_PITCH
    if len(sys.argv) >= 3:
        early, late = sys.argv[1], sys.argv[2]
    if len(sys.argv) >= 4:
        heading = float(sys.argv[3])

    _install_patches()

    # Measure cold: a warm disk cache would flatter the thumbnail path.
    srv._clear_cache()

    print("Via panorama reprojection benchmark")
    print(f"  reference panorama: {late}")
    print(f"  target panorama:    {early}")
    print(f"  base heading {heading}, pitch {pitch}")
    print(f"  views rendered at {srv.COMPARE_W}x{srv.COMPARE_H}, "
          f"search grid {len(srv.ALIGN_HEADING_OFFSETS)}"
          f"x{len(srv.ALIGN_PITCH_OFFSETS)}")
    print()

    print("Running thumbnail path (one HTTP request per view)...")
    thumb = thumbnail_search(late, early, heading, pitch)
    print(f"  done in {thumb['seconds']:.1f}s, best SSIM {thumb['best_ssim']:.4f}")

    panos = []
    for zoom in ZOOM_LEVELS:
        print(f"Running panorama path at zoom {zoom} (tiles, then local views)...")
        try:
            panos.append(panorama_search(late, early, heading, pitch, zoom,
                                         thumb["reference"]))
            print(f"  done in {panos[-1]['seconds']:.1f}s, "
                  f"best SSIM {panos[-1]['best_ssim']:.4f}")
        except Exception as e:
            print(f"  failed: {e}")

    print()
    print("=" * 78)
    print(f"{'approach':<22} {'reqs':>6} {'bytes':>10} {'wall':>8} "
          f"{'best SSIM':>10} {'fine SSIM':>10}")
    print("-" * 78)
    print(f"{'thumbnail (current)':<22} {thumb['requests']:>6} "
          f"{mb(thumb['bytes']):>10} {thumb['seconds']:>7.1f}s "
          f"{thumb['best_ssim']:>10.4f} {'n/a':>10}")
    for p in panos:
        label = f"panorama zoom {p['zoom']}"
        print(f"{label:<22} {p['requests']:>6} {mb(p['bytes']):>10} "
              f"{p['seconds']:>7.1f}s {p['best_ssim']:>10.4f} "
              f"{p['best_ssim_fine']:>10.4f}")
    print("=" * 78)
    print()

    for p in panos:
        print(f"zoom {p['zoom']} detail:")
        print(f"  stitched panorama   {p['pano_size']}")
        print(f"  tile fetch          {p['fetch_seconds']:.1f}s "
              f"for {p['requests']} requests")
        print(f"  21-cell grid, local {p['grid_seconds']:.1f}s, 0 requests")
        print(f"  finer 31x7 grid     {p['fine_seconds']:.1f}s, 0 requests")
        print(f"  calibrated field of view {p['hfov']:.0f} degrees, "
              f"pano yaw offset {p['yaw_offset']:.0f} degrees")
        print(f"  agreement with the thumbnail view: "
              f"SSIM {p['agreement_ssim']:.4f}")
        print(f"  {'PASS' if p['agreement_ssim'] > 0.9 else 'BELOW 0.9'}"
              f" against the 0.9 bar for identical framing")
        print()


if __name__ == "__main__":
    main()
