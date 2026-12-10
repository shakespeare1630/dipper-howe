"""Photo-elevation pitch at the side cameras, for the module to ship that tilt.pitch leaves level (pipeline.ship_pitch):
no model calls, renders and arithmetic only.

tilt.pitch fits the photo at the front camera (azimuth 0). The judge also looks from 30 degrees left and right, and a
photo taken from above and a little to one side can fit there although it fits no elevation at azimuth 0. side_pitch
reads the same photo-elevation fit at those two cameras:
1. Photo mask: the photo box-resized to a 512-px long side (tilt.py step 8's size); the edge read of step 8 (0.8-px
   Gaussian blur, the largest channel change between the two neighbours across and down, halved); edge = max(3, 4 x
   max(1, the median edge read on the 12-px border band)); walls = edge read >= edge, grown by one pixel (3 x 3); ground =
   the 4-connected parts off the walls that reach the border, grown twice into pixels under the edge; the object is the
   rest, closed (3 x 3 grow, then shrink), keeping its 4-connected parts of at least 1/25 of the largest; joined with
   step 8's own photo mask when there is one. No mask below 400 pixels or on more than 15% of the 6-px rim.
2. Frame of the photo mask: step 8's (tilt.fallback_frame: 128 x 128 samples centred on the mask's centroid, the mask
   filling 18% of the frame, dark = under the median channel sum of the sampled mask).
3. One white-background render of the module, 15 views at 256 px: azimuths 0, 30 and 330 x elevations 0, 10, 20, 30
   and 40 degrees above. Per azimuth, step 8's fit on its five views: score = silhouette IoU + 1/2 dark IoU, rounded to
   4 decimals; the best elevation (ties to the lower); gain = best score - score at elevation 0 of the same azimuth. An
   azimuth fires when the best elevation is 10 or more, its silhouette IoU at least 1/2 and the gain at least 3/100.
4. Among the firing azimuths, the one with the highest best score (ties: 0, then 30, then 330). When that is azimuth 0,
   the module stays level (the front camera's fit is tilt.pitch's own). Else the pitch of tilt.PITCH for its best
   elevation: 8, 15 or 22 degrees.
5. Low: tilt.py step 4's far-camera front and side renders; the pitch is kept only for height <= 0.65 x max(width,
   depth).
6. The pitched module rendered with the shipped-module check's own options (the front render of the module is the one
   fitted_last made): kept only if the mean silhouette area of those four views grows at most x1.20.
The pitched module is tilt.pitched_source(module, pitch): the same one statement tilt.pitch writes. A module that
already carries a pitch statement, or has no bake line, is left as it is. At most 4 renders. A rejected render or any
failure of this module's own code returns the module as it was; transport failures that a replay would not see
(tilt.PASS_THROUGH) propagate exactly as from every other render of the pipeline. The fit uses IEEE double arithmetic in
a fixed order and Pillow's box resize, Gaussian blur and 3 x 3 rank filters, as tilt.py step 8, so the same photo and
render bytes give the same decision on every machine and in a replay."""
from __future__ import annotations

import io
import re
from fractions import Fraction

import numpy as np
from PIL import Image, ImageFilter
from witness_client import RenderOptions, RenderRejected

from . import tilt

AZIMUTHS = (0, 30, 330)  # the judge's front, front-left and front-right cameras (renderer theta), in tie order
EDGE_TIMES = 4  # edge = max(EDGE_FLOOR, EDGE_TIMES x max(1, median edge read on the border band))
EDGE_FLOOR = 3.0
SIDE_WHITE = RenderOptions(thetas=tuple(float(a) for a in AZIMUTHS for _ in tilt.ELEVATIONS),
                           phis=tuple(-float(e) for _ in AZIMUTHS for e in tilt.ELEVATIONS), img_size=tilt.WORK, gap=0,
                           bg_color="ffffff", lighting="neutral")
_STATEMENT = re.compile(r"  root\.rotation\.set\((\d+) \* Math\.PI / 180, 0, 0\);\n")


def photo_mask(image: bytes) -> tuple[np.ndarray | None, np.ndarray, dict]:
    """Step 1: (the 512-px object mask or None, the int64 RGB photo at that size, what was read)."""
    with Image.open(io.BytesIO(image)) as opened:
        photo = opened.convert("RGB")
    scale = tilt.FB_SIDE / max(photo.size)
    size = (max(tilt.FB_MIN_SIDE, round(photo.width * scale)), max(tilt.FB_MIN_SIDE, round(photo.height * scale)))
    rgb = np.asarray(photo.resize(size, Image.Resampling.BOX)).astype(np.int64)
    h, w = rgb.shape[:2]
    soft = np.asarray(Image.fromarray(rgb.astype(np.uint8)).filter(ImageFilter.GaussianBlur(tilt.FB_BLUR))).astype(np.int32)
    across = np.zeros((h, w), np.int32)
    down = np.zeros((h, w), np.int32)
    across[:, 1:-1] = np.abs(soft[:, 2:] - soft[:, :-2]).max(axis=-1)
    down[1:-1, :] = np.abs(soft[2:, :] - soft[:-2, :]).max(axis=-1)
    change = np.maximum(across, down) / 2
    noise = float(np.median(change[tilt._fb_ring(h, w, tilt.FB_BAND)]))
    edge = max(EDGE_FLOOR, EDGE_TIMES * max(1.0, noise))
    walls = tilt._fb_rank(change >= edge, True)
    labels, _ = tilt._fb_parts(~walls)
    touching = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    ground = np.isin(labels, touching[touching > 0])
    for _ in range(2):
        ground = (tilt._fb_rank(ground, True) & (change < edge)) | ground
    labels, sizes = tilt._fb_parts(tilt._fb_rank(tilt._fb_rank(~ground, True), False))
    read = {"noise": round(noise, 3), "edge": round(edge, 3)}
    if len(sizes) <= 1:
        return None, rgb, {**read, "reason": "no object part"}
    big = max(sizes[1:])
    mask = np.isin(labels, [i for i in range(1, len(sizes)) if tilt.FB_PART * sizes[i] >= big])
    own, _, _ = tilt.fallback_mask(image)
    if own is not None:
        mask = mask | own
    rim = float(mask[tilt._fb_ring(h, w, tilt.FB_RIM)].mean())
    count = int(mask.sum())
    read.update(area=round(count / mask.size, 5), rim=round(rim, 5))
    if count < tilt.FB_MIN_PIXELS or rim > tilt.FB_MAX_RIM:
        return None, rgb, {**read, "reason": "small mask" if count < tilt.FB_MIN_PIXELS else "mask on the rim"}
    return mask, rgb, {**read, "reason": "ok"}


def side_fits(goal: tuple[np.ndarray, np.ndarray], white: bytes) -> dict[int, dict]:
    """Step 3: per azimuth the scores by elevation, the best elevation, its silhouette IoU, the gain and whether it fires."""
    views = tilt.tiles(white, len(AZIMUTHS) * len(tilt.ELEVATIONS), tilt.WORK, 0)
    out = {}
    for i, azimuth in enumerate(AZIMUTHS):
        scores, fits = {}, {}
        for j, elevation in enumerate(tilt.ELEVATIONS):
            view = views[i * len(tilt.ELEVATIONS) + j].astype(np.int64)
            framed = tilt.fallback_frame(view, (view < tilt.OBJECT_LEVEL).any(axis=-1))
            fit = tilt._fb_iou(framed[0], goal[0]) if framed is not None else 0.0
            inner = tilt._fb_iou(framed[1], goal[1]) if framed is not None else 0.0
            scores[elevation] = round(fit + tilt.FB_DARK * inner, tilt.FB_DIGITS)
            fits[elevation] = fit
        best = max(tilt.ELEVATIONS, key=lambda e: (scores[e], -e))  # ties go to the lower elevation
        gain = round(scores[best] - scores[0], tilt.FB_DIGITS)
        fires = (best >= tilt.MIN_ELEVATION and best in tilt.PITCH and fits[best] >= tilt.FB_FIT_MIN
                 and gain >= tilt.FB_GAIN_MIN)
        out[azimuth] = {"scores": scores, "best": best, "fit": fits[best], "gain": gain, "fires": bool(fires)}
    return out


def side_pitch(render: tilt.Render, image: bytes, source: str, front: bytes, front_options: RenderOptions,
               info: dict | None = None) -> str:
    """The module to ship: `source` pitched when a side camera's fit holds (steps 1-6 above), else `source` unchanged.
    `front` is `source` rendered with `front_options`. Never raises, except the transport failures in tilt.PASS_THROUGH.
    `info` (optional) receives what was read and why."""
    info = {} if info is None else info
    try:
        return _side(render, image, source, front, front_options, info)
    except tilt.PASS_THROUGH:
        raise
    except RenderRejected as rejection:
        info["outcome"] = "kept: render rejected"
        info["rejection"] = str(rejection)[:300]
        return source
    except Exception as error:  # noqa: BLE001  the pass only ever turns the module; it must never cost one
        info["outcome"] = f"kept: {type(error).__name__}"
        info["error"] = str(error)[:300]
        return source


def _side(render: tilt.Render, image: bytes, source: str, front: bytes, front_options: RenderOptions, info: dict) -> str:
    if _STATEMENT.search(source):
        info["outcome"] = "kept: pitch statement"
        return source
    if tilt.pitched_source(source, 8) is None:
        info["outcome"] = "kept: no bake line"
        return source
    mask, rgb, read = photo_mask(image)
    info["photo"] = read
    if mask is None:
        info["outcome"] = "kept: no photo mask (" + read["reason"] + ")"
        return source
    goal = tilt.fallback_frame(rgb, mask)
    if goal is None:
        info["outcome"] = "kept: no photo frame"
        return source
    fits = side_fits(goal, render(source, SIDE_WHITE))
    info["fits"] = fits
    firing = [a for a in AZIMUTHS if fits[a]["fires"]]
    if not firing:
        info["outcome"] = "kept: no camera fires"
        return source
    azimuth = max(firing, key=lambda a: (fits[a]["scores"][fits[a]["best"]], -AZIMUTHS.index(a)))
    info["azimuth"] = azimuth
    if azimuth == 0:
        info["outcome"] = "kept: front camera"
        return source
    degrees = tilt.PITCH[fits[azimuth]["best"]]
    info["pitch"] = degrees
    white, black = render(source, tilt.SIZE_WHITE), render(source, tilt.SIZE_BLACK)
    masks = [tilt.coverage(w, b)[0] for w, b in zip(tilt.tiles(white, 2, tilt.WORK, 0), tilt.tiles(black, 2, tilt.WORK, 0),
                                                    strict=True)]
    ratio = tilt.size_ratio(*masks)
    info["height_ratio"] = ratio
    if ratio is None or ratio > tilt.LOW:
        info["outcome"] = "kept: not low"
        return source
    turned = tilt.pitched_source(source, degrees)
    views = len(front_options.thetas)
    before = tilt.front_areas(front, views, front_options.img_size, front_options.gap)
    after = tilt.front_areas(render(turned, front_options), views, front_options.img_size, front_options.gap)
    if min(before) == 0:
        info["outcome"] = "kept: empty front view"
        return source
    area = sum((Fraction(x, y) for x, y in zip(after, before, strict=True)), Fraction(0)) / views
    info["area_ratio"] = area
    if area > tilt.AREA_CAP:
        info["outcome"] = "kept: area cap"
        return source
    info["outcome"] = "pitched"
    return turned
