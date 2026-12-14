import os
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

try:
    from scipy.ndimage import gaussian_filter1d as _scipy_gaussian1d
    from scipy.ndimage import maximum_filter1d as _scipy_max1d
except Exception:
    _scipy_gaussian1d = None
    _scipy_max1d = None

from .ae_export import TrackResult
from .filters import corners_to_homography, detect_cut_indices, detect_homography_cuts
from .video_io import (
    FFmpegAlphaReader,
    detect_reference_mask_mode,
    exact_seek_capture,
    extract_rgb_and_mask,
    has_alpha_channel,
    looks_like_reference_video,
    probe_video,
)


ALPHA_EDGE_MODES: Dict[str, str] = {
    "off": "Off (Keep 1:1 reference framing)",
    "hybrid": "Smart Hybrid: Cover side entries & half-body zooms + Feather minor cuts (Recommended)",
    "feather": "Option 1: Dynamic Edge Feather only (AE .jsx + Render)",
    "cover": "Option 2: Full Auto-Zoom Cover (All clipped edges)",
}

# Edge ordering everywhere: 0=Left, 1=Right, 2=Top, 3=Bottom
EDGE_NAMES: Tuple[str, str, str, str] = ("Left", "Right", "Top", "Bottom")
# After Effects ADBE Linear Wipe angles (0° = Bottom->Top, 90° = Left->Right, 180° = Top->Bottom, 270° = Right->Left)
AE_LINEAR_WIPE_ANGLES: Tuple[float, float, float, float] = (90.0, 270.0, 180.0, 0.0)


def target_supports_edge_mitigation(video_path: str) -> Tuple[bool, str]:
    """
    Returns `(supported, mask_mode)` for clipped-border mitigation:
      - Native alpha videos (.mov ProRes 4444, alpha .webm): `(True, "mov_alpha")`
      - Cutout videos on solid black/chroma (e.g. CoAlpha .mp4): `(True, det_mode)`
      - Full-scene opaque videos: `(False, "")`
    """
    if not video_path or not os.path.exists(video_path):
        return False, ""
    if has_alpha_channel(video_path):
        return True, "mov_alpha"
    if looks_like_reference_video(video_path):
        det_m, _ = detect_reference_mask_mode(video_path)
        return True, det_m
    return False, ""


def _max_filter_1d(arr: np.ndarray, radius: int) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    r = int(radius)
    if r <= 0 or len(a) <= 1:
        return a.copy()
    size = 2 * r + 1
    if _scipy_max1d is not None:
        return _scipy_max1d(a, size=size, mode="nearest")
    pad = np.pad(a, r, mode="edge")
    out = np.empty_like(a)
    for i in range(len(a)):
        out[i] = np.max(pad[i : i + size])
    return out


def _gaussian_1d(arr: np.ndarray, sigma: float, truncate: float = 4.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    sig = float(sigma)
    if sig <= 1e-4 or len(a) <= 1:
        return a.copy()
    if _scipy_gaussian1d is not None:
        return _scipy_gaussian1d(a, sigma=sig, mode="nearest", truncate=truncate)
    rad = max(1, int(round(truncate * sig)))
    xs = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (xs / sig) ** 2)
    k /= float(np.sum(k))
    pad = np.pad(a, rad, mode="edge")
    return np.convolve(pad, k, mode="valid")


def _result_homography_at(result: TrackResult, idx: int) -> np.ndarray:
    w, h = float(result.width), float(result.height)
    if result.kind == "corner_pin_3d":
        return corners_to_homography(result.data[idx], result.width, result.height)
    px, py, sc_pct = result.data[idx]
    s = max(0.05, float(sc_pct) / 100.0)
    return np.array(
        [[s, 0.0, float(px) - s * (w * 0.5)], [0.0, s, float(py) - s * (h * 0.5)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def compute_warp_scales(result: TrackResult) -> np.ndarray:
    """Per-frame linear warp scale sqrt(warped_area / (W*H)) of the stabilized transform."""
    n = result.num_frames
    if n == 0:
        return np.zeros((0,), dtype=np.float64)
    if result.kind == "transform_2d":
        return np.maximum(0.05, np.abs(result.data[:, 2].astype(np.float64)) / 100.0)
    W, H = float(max(result.width, 1)), float(max(result.height, 1))
    # Corners order: [UL, UR, LL, LR] -> quad area = 0.5*(|v1 x v2| + |v3 x v4|)
    ul = result.data[:, 0]
    ur = result.data[:, 1]
    ll = result.data[:, 2]
    lr = result.data[:, 3]
    a1 = np.abs((ur[:, 0] - ul[:, 0]) * (ll[:, 1] - ul[:, 1]) - (ur[:, 1] - ul[:, 1]) * (ll[:, 0] - ul[:, 0]))
    a2 = np.abs((ll[:, 0] - lr[:, 0]) * (ur[:, 1] - lr[:, 1]) - (ll[:, 1] - lr[:, 1]) * (ur[:, 0] - lr[:, 0]))
    area = 0.5 * (a1 + a2)
    return np.sqrt(np.maximum(area, 1.0) / (W * H))


def _detect_result_cuts(result: TrackResult) -> List[int]:
    """
    Detects only true discontinuous camera cuts (ignores fast continuous zooms/pans)
    so Option 1 / Option 2 / Hybrid dilation envelopes never step-jump mid-zoom.
    """
    n = result.num_frames
    if n < 6:
        return []
    if result.kind == "corner_pin_3d":
        Hs = np.empty((n, 3, 3), dtype=np.float64)
        for i in range(n):
            try:
                Hs[i] = corners_to_homography(result.data[i], result.width, result.height)
            except Exception:
                Hs[i] = np.eye(3, dtype=np.float64)
        if result.pivots is not None and len(result.pivots) == n:
            pivs = np.asarray(result.pivots, dtype=np.float64)
        else:
            pivs = np.tile(np.array([result.width * 0.5, result.height * 0.5], dtype=np.float64), (n, 1))
        raw_cuts = detect_homography_cuts(Hs, pivs, pos_thr=140.0, scale_thr=0.18, rot_thr_deg=12.0)
    else:
        raw_cuts = detect_cut_indices(result.data, sensitivity=0.35)
    cleaned: List[int] = []
    for c in sorted(int(x) for x in raw_cuts if 0 < int(x) < n):
        if not cleaned or (c - cleaned[-1]) >= 5:
            cleaned.append(c)
    return cleaned


def scan_alpha_border_touches(
    video_path: str,
    num_frames: int,
    width: int,
    height: int,
    start_sec: float = 0.0,
    fps: float = 25.0,
    work_w: int = 640,
    alpha_thresh: int = 215,
    mask_mode: str = "",
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    """
    Scans a native-alpha (.mov / alpha .webm) or cutout (.mp4 black/chroma) target video
    at 640x360 and records per-frame solid-body border contact info (strictly ignoring outer
    translucent coach glow halos by testing only the outer 1-pixel frame edge with high opacity):
      - touch_mask (N, 4) bool: whether solid foreground touches (L, R, T, B)
      - touch_px (N, 4) float32: solid contact length in output pixels along (L, R, T, B)
      - touch_spans (N, 4, 2) float32: [u0, u1] active contact extent in output pixels
      - coach_bbox (N, 4) float32: [x0, y0, x1, y1] foreground bbox in output pixels
    """
    n = int(num_frames)
    W, H = int(width), int(height)
    touch_mask = np.zeros((n, 4), dtype=bool)
    touch_px = np.zeros((n, 4), dtype=np.float32)
    touch_spans = np.full((n, 4, 2), -1.0, dtype=np.float32)
    coach_bbox = np.full((n, 4), -1.0, dtype=np.float32)

    if n <= 0 or not video_path or not os.path.exists(video_path):
        return {
            "scan_ver": 2,
            "video_path": video_path,
            "start_sec": float(start_sec),
            "fps": float(fps),
            "num_frames": n,
            "width": W,
            "height": H,
            "mask_mode": mask_mode or "mov_alpha",
            "touch_mask": touch_mask,
            "touch_px": touch_px,
            "touch_spans": touch_spans,
            "coach_bbox": coach_bbox,
            "sx": 1.0,
            "sy": 1.0,
        }

    eff_mask_mode = mask_mode
    if not eff_mask_mode:
        _, eff_mask_mode = target_supports_edge_mitigation(video_path)
    eff_mask_mode = eff_mask_mode or "mov_alpha"

    meta = probe_video(video_path)
    aw = max(64, min(int(work_w), int(meta.width or W)))
    ah = max(36, int(round(aw * float(meta.height or H) / max(float(meta.width or W), 1.0))))
    sx = float(W) / float(aw)
    sy = float(H) / float(ah)
    fps_src = float(meta.fps or fps)
    resample = abs(fps_src - float(fps)) > 0.05

    min_px_v = max(6, int(round(ah * 0.025)))
    min_px_h = max(8, int(round(aw * 0.015)))

    if log_cb:
        kind_lbl = "native alpha" if eff_mask_mode == "mov_alpha" else f"cutout ({eff_mask_mode})"
        log_cb(f"Scanning {kind_lbl} borders ({n} frames @ {aw}x{ah}, solid α>{alpha_thresh})...")

    def _record_fg(i: int, fg: np.ndarray, solid_edge: Optional[np.ndarray] = None):
        if not np.any(fg):
            return
        ys_all = np.where(np.any(fg, axis=1))[0]
        xs_all = np.where(np.any(fg, axis=0))[0]
        coach_bbox[i] = [
            float(xs_all[0]) * sx,
            float(ys_all[0]) * sy,
            float(xs_all[-1] + 1) * sx,
            float(ys_all[-1] + 1) * sy,
        ]

        # Test ONLY the strict 1-pixel outer border row/column on solid high-opacity pixels
        # so translucent outer coach glow halos (15-25px outside the body) NEVER false-trigger.
        se = fg if solid_edge is None else solid_edge

        bL = se[:, 0]
        cL = int(bL.sum())
        if cL >= min_px_v:
            ys = np.where(bL)[0]
            touch_mask[i, 0] = True
            touch_px[i, 0] = float(cL) * sy
            touch_spans[i, 0] = [float(ys[0]) * sy, float(ys[-1] + 1) * sy]

        bR = se[:, -1]
        cR = int(bR.sum())
        if cR >= min_px_v:
            ys = np.where(bR)[0]
            touch_mask[i, 1] = True
            touch_px[i, 1] = float(cR) * sy
            touch_spans[i, 1] = [float(ys[0]) * sy, float(ys[-1] + 1) * sy]

        bT = se[0, :]
        cT = int(bT.sum())
        if cT >= min_px_h:
            xs = np.where(bT)[0]
            touch_mask[i, 2] = True
            touch_px[i, 2] = float(cT) * sx
            touch_spans[i, 2] = [float(xs[0]) * sx, float(xs[-1] + 1) * sx]

        bB = se[-1, :]
        cB = int(bB.sum())
        if cB >= min_px_h:
            xs = np.where(bB)[0]
            touch_mask[i, 3] = True
            touch_px[i, 3] = float(cB) * sx
            touch_spans[i, 3] = [float(xs[0]) * sx, float(xs[-1] + 1) * sx]

    if eff_mask_mode == "mov_alpha":
        ard = FFmpegAlphaReader(
            video_path,
            meta.width,
            meta.height,
            start_sec=float(start_sec),
            out_fps=(float(fps) if resample else 0.0),
            out_size=(aw, ah),
            threads=4,
            duration_sec=(n + 4) / max(float(fps), 1e-6),
        )
        try:
            for i in range(n):
                ok, _, alp = ard.read()
                if not ok or alp is None:
                    break
                solid = alp > alpha_thresh
                _record_fg(i, solid, solid)
        finally:
            ard.release()
    else:
        cap = cv2.VideoCapture(video_path)
        try:
            base_src = int(round(float(start_sec) * fps_src))
            exact_seek_capture(cap, base_src)
            src_pos = 0
            for i in range(n):
                if resample:
                    tgt_pos = int(round((i / max(float(fps), 1e-6)) * fps_src))
                    while src_pos < tgt_pos:
                        if not cap.grab():
                            break
                        src_pos += 1
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                src_pos += 1
                rgb_s, mk = extract_rgb_and_mask(fr, mask_mode=eff_mask_mode, target_size=(aw, ah))
                fg_m = mk > 127
                if eff_mask_mode == "auto_black":
                    # Exclude faint outer glow halo on black-background cutouts
                    solid_m = fg_m & (np.max(rgb_s, axis=2) > 42)
                else:
                    solid_m = fg_m
                _record_fg(i, fg_m, solid_m)
        finally:
            cap.release()

    return {
        "scan_ver": 2,
        "video_path": os.path.abspath(video_path),
        "start_sec": float(start_sec),
        "fps": float(fps),
        "num_frames": n,
        "width": W,
        "height": H,
        "mask_mode": eff_mask_mode,
        "touch_mask": touch_mask,
        "touch_px": touch_px,
        "touch_spans": touch_spans,
        "coach_bbox": coach_bbox,
        "sx": sx,
        "sy": sy,
    }


def compute_exposed_edge_gaps(
    result: TrackResult,
    edge_scan: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Projects each frame's alpha-touched source border segments through `result.data[i]`.

    Returns:
      - gaps: (N, 4) float64 — exposed inward gap in output pixels for (L, R, T, B); >= 0.
      - edge_coords: (N, 4) float64 — worst projected border position (x_L, x_R, y_T, y_B).
      - warped_centers: (N, 2) float64 — projected coach center (cx, cy) in output pixels.
    """
    n = result.num_frames
    W, H = float(result.width), float(result.height)
    touch_mask = np.asarray(edge_scan["touch_mask"], dtype=bool)
    touch_spans = np.asarray(edge_scan["touch_spans"], dtype=np.float64)
    coach_bbox = np.asarray(edge_scan.get("coach_bbox", np.full((n, 4), -1.0)), dtype=np.float64)
    sx_pad = float(edge_scan.get("sx", 6.0))
    sy_pad = float(edge_scan.get("sy", 6.0))

    gaps = np.zeros((n, 4), dtype=np.float64)
    edge_coords = np.tile(np.array([0.0, W, 0.0, H], dtype=np.float64), (n, 1))
    warped_centers = np.tile(np.array([W * 0.5, H * 0.5], dtype=np.float64), (n, 1))

    m = min(n, len(touch_mask))
    for i in range(m):
        if result.pivots is not None and i < len(result.pivots):
            warped_centers[i] = [float(result.pivots[i, 0]), float(result.pivots[i, 1])]

        has_any = bool(np.any(touch_mask[i]))
        has_box = bool(i < len(coach_bbox) and coach_bbox[i, 2] > coach_bbox[i, 0])
        if not has_any and not has_box:
            continue

        Hm = _result_homography_at(result, i)
        if not np.all(np.isfinite(Hm)):
            continue

        def _proj(pts_xy: List[List[float]]) -> np.ndarray:
            p = np.asarray(pts_xy, dtype=np.float64).reshape(-1, 1, 2)
            return cv2.perspectiveTransform(p, Hm).reshape(-1, 2)

        if has_box:
            cx_s = 0.5 * (coach_bbox[i, 0] + coach_bbox[i, 2])
            cy_s = 0.5 * (coach_bbox[i, 1] + coach_bbox[i, 3])
            qc = _proj([[cx_s, cy_s]])[0]
            if np.all(np.isfinite(qc)):
                warped_centers[i] = [float(qc[0]), float(qc[1])]

        if touch_mask[i, 0]:  # LEFT (x = 0)
            v0 = max(0.0, float(touch_spans[i, 0, 0]) - sy_pad)
            v1 = min(H, float(touch_spans[i, 0, 1]) + sy_pad)
            q = _proj([[0.0, v0], [0.0, 0.5 * (v0 + v1)], [0.0, v1]])
            x_l = float(np.max(q[:, 0]))
            edge_coords[i, 0] = x_l
            gaps[i, 0] = max(0.0, x_l)

        if touch_mask[i, 1]:  # RIGHT (x = W)
            v0 = max(0.0, float(touch_spans[i, 1, 0]) - sy_pad)
            v1 = min(H, float(touch_spans[i, 1, 1]) + sy_pad)
            q = _proj([[W, v0], [W, 0.5 * (v0 + v1)], [W, v1]])
            x_r = float(np.min(q[:, 0]))
            edge_coords[i, 1] = x_r
            gaps[i, 1] = max(0.0, W - x_r)

        if touch_mask[i, 2]:  # TOP (y = 0)
            u0 = max(0.0, float(touch_spans[i, 2, 0]) - sx_pad)
            u1 = min(W, float(touch_spans[i, 2, 1]) + sx_pad)
            q = _proj([[u0, 0.0], [0.5 * (u0 + u1), 0.0], [u1, 0.0]])
            y_t = float(np.max(q[:, 1]))
            edge_coords[i, 2] = y_t
            gaps[i, 2] = max(0.0, y_t)

        if touch_mask[i, 3]:  # BOTTOM (y = H)
            u0 = max(0.0, float(touch_spans[i, 3, 0]) - sx_pad)
            u1 = min(W, float(touch_spans[i, 3, 1]) + sx_pad)
            q = _proj([[u0, H], [0.5 * (u0 + u1), H], [u1, H]])
            y_b = float(np.min(q[:, 1]))
            edge_coords[i, 3] = y_b
            gaps[i, 3] = max(0.0, H - y_b)

    return gaps, edge_coords, warped_centers


# ------------------ Smart Hybrid Span Classifier ------------------

def _estimate_stabilized_body_metrics(
    result: TrackResult,
    edge_scan: Dict[str, object],
) -> Tuple[bool, float, float]:
    """
    Estimates the stabilized coach's normal floor Y-coordinate (`floor_y`) and full-body
    height (`body_h`) from frames where neither top nor bottom borders are touched.
    Used to distinguish genuine half-body/leg zooms (cut well above `floor_y`) from
    minor shoe/sole grazes near the floor line regardless of camera framing height.
    """
    n = result.num_frames
    H = float(max(result.height, 1))
    cb = edge_scan.get("coach_bbox")
    tm = edge_scan.get("touch_mask")
    if cb is None or tm is None or n == 0:
        return False, H * 0.93, H * 0.65
    cb_arr = np.asarray(cb, dtype=np.float64)
    tm_arr = np.asarray(tm, dtype=bool)
    m = min(n, len(cb_arr), len(tm_arr))
    if m == 0:
        return False, H * 0.93, H * 0.65

    unt = (cb_arr[:m, 3] > cb_arr[:m, 1] + 0.08 * H) & (~tm_arr[:m, 2]) & (~tm_arr[:m, 3])
    idx = np.where(unt)[0]
    if len(idx) < 15:
        return False, H * 0.93, H * 0.65

    step = max(1, len(idx) // 350)
    fy: List[float] = []
    bh: List[float] = []
    for i in idx[::step]:
        Hm = _result_homography_at(result, int(i))
        if not np.all(np.isfinite(Hm)):
            continue
        cx = 0.5 * (cb_arr[i, 0] + cb_arr[i, 2])
        pts = cv2.perspectiveTransform(
            np.array([[[cx, cb_arr[i, 1]], [cx, cb_arr[i, 3]]]], dtype=np.float64), Hm
        ).reshape(2, 2)
        if np.all(np.isfinite(pts)) and pts[1, 1] > pts[0, 1] + 0.08 * H:
            fy.append(float(pts[1, 1]))
            bh.append(float(pts[1, 1] - pts[0, 1]))

    if len(fy) < 12:
        return False, H * 0.93, H * 0.65
    floor_y = float(np.median(fy))
    body_h = max(0.25 * H, float(np.median(bh)))
    return True, floor_y, body_h


def classify_clipped_spans_for_hybrid(
    gaps: np.ndarray,
    edge_coords: np.ndarray,
    edge_scan: Dict[str, object],
    warp_scales: np.ndarray,
    width: int,
    height: int,
    fps: float = 25.0,
    cuts: Optional[List[int]] = None,
    trigger_px: float = 1.5,
    body_metrics: Optional[Tuple[bool, float, float]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, object]]]:
    """
    Classifies every contiguous clipped border span into:
      - `cover_mask` (N, 4) bool: genuine side entries/exits (Left/Right) or sustained
        half-body/leg zooms (Bottom, cut >= 8% of full-body height above the floor line)
        -> handled cleanly by Option 2 (Auto-Zoom Cover).
      - `feather_mask` (N, 4) bool: minor shoe/sole grazes near the floor, raised hands,
        brief fingertip touches, or short edge brushes -> handled smoothly by Option 1
        (Edge Feather) without causing abrupt zooms.
    """
    n = int(gaps.shape[0])
    cover_mask = np.zeros((n, 4), dtype=bool)
    feather_mask = np.zeros((n, 4), dtype=bool)
    reports: List[Dict[str, object]] = []
    if n == 0:
        return cover_mask, feather_mask, reports

    W, H = float(max(width, 1)), float(max(height, 1))
    touch_spans = np.asarray(edge_scan.get("touch_spans", np.full((n, 4, 2), -1.0)), dtype=np.float64)
    if "touch_px" in edge_scan:
        touch_px = np.asarray(edge_scan["touch_px"], dtype=np.float64)
    else:
        touch_px = np.maximum(0.0, touch_spans[:, :, 1] - touch_spans[:, :, 0])

    has_bm, floor_y, body_h = body_metrics if body_metrics is not None else (False, H * 0.93, H * 0.65)

    valid_cuts = sorted({int(c) for c in (cuts or []) if 0 < int(c) < n})
    bounds = [0] + valid_cuts + [n]
    bridge_f = max(4, int(round(0.20 * max(fps, 1.0))))
    min_side_dur = max(5, int(round(0.20 * max(fps, 1.0))))
    min_bot_dur = max(10, int(round(0.40 * max(fps, 1.0))))
    min_top_dur = max(12, int(round(0.48 * max(fps, 1.0))))

    for k in range(4):
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            idx = np.where(gaps[b0:b1, k] > float(trigger_px))[0]
            if len(idx) == 0:
                continue
            spans: List[List[int]] = []
            for rel_i in idx:
                fi = b0 + int(rel_i)
                if not spans or fi > spans[-1][1] + bridge_f:
                    spans.append([fi, fi])
                else:
                    spans[-1][1] = fi

            for a, b in spans:
                sl = slice(a, b + 1)
                act = gaps[sl, k] > float(trigger_px)
                g_act = gaps[sl, k][act]
                dur = b - a + 1
                n_act = int(np.sum(act))
                g_max = float(np.max(g_act))
                g_p80 = float(np.percentile(g_act, 80))
                tc_act = touch_px[sl, k][act] if a < len(touch_px) else np.zeros(1)
                tc_max = float(np.max(tc_act)) if len(tc_act) else 0.0
                sp_act = np.maximum(0.0, touch_spans[sl, k, 1] - touch_spans[sl, k, 0])[act] if a < len(touch_spans) else np.zeros(1)
                sp_max = float(np.max(sp_act)) if len(sp_act) else 0.0
                ws_min = float(np.min(warp_scales[sl][act])) if len(warp_scales) >= b + 1 else 1.0

                cut_body_pct = 0.0
                is_cover = False
                reason = "minor_brush"
                if k in (0, 1):  # LEFT / RIGHT — Side entry or exit (exclude extreme >42%W center-crossing corner fly-ins)
                    if (
                        tc_max >= 0.14 * H
                        and n_act >= min_side_dur
                        and 0.018 * W <= g_max <= 0.42 * W
                        and ws_min <= 1.25
                    ):
                        is_cover = True
                        reason = "side_entry"
                elif k == 3:  # BOTTOM — Half-body / leg zoom vs shoe-sole graze near floor
                    yb_act = edge_coords[sl, 3][act]
                    yb_min = float(np.min(yb_act))
                    yb_p20 = float(np.percentile(yb_act, 20))
                    cut_max_frac = (floor_y - yb_min) / max(body_h, 1.0)
                    cut_p80_frac = (floor_y - yb_p20) / max(body_h, 1.0)
                    cut_body_pct = 100.0 * cut_max_frac
                    if has_bm:
                        if (
                            cut_max_frac >= 0.080
                            and cut_p80_frac >= 0.060
                            and g_max >= 0.070 * H
                            and n_act >= min_bot_dur
                            and (tc_max >= 0.075 * H or sp_max >= 0.10 * H)
                            and ws_min <= 0.94
                        ):
                            is_cover = True
                            reason = "half_body_zoom"
                    else:
                        if (
                            g_max >= 0.105 * H
                            and g_p80 >= 0.085 * H
                            and n_act >= min_bot_dur
                            and (tc_max >= 0.075 * H or sp_max >= 0.10 * H)
                            and ws_min <= 0.93
                        ):
                            is_cover = True
                            reason = "half_body_zoom"
                else:  # TOP — Default feather unless extreme sustained ceiling drop-in
                    if g_max >= 0.14 * H and n_act >= min_top_dur and tc_max >= 0.14 * W and ws_min <= 0.90:
                        is_cover = True
                        reason = "top_drop_in"

                if is_cover:
                    cover_mask[sl, k] = True
                else:
                    feather_mask[sl, k] = True

                reports.append({
                    "side": EDGE_NAMES[k],
                    "side_idx": k,
                    "start": a,
                    "end": b,
                    "dur": dur,
                    "n_act": n_act,
                    "gap_max": round(g_max, 1),
                    "gap_p80": round(g_p80, 1),
                    "tc_max": round(tc_max, 1),
                    "span_max": round(sp_max, 1),
                    "warp_s_min": round(ws_min, 3),
                    "cut_body_pct": round(cut_body_pct, 1),
                    "action": "cover" if is_cover else "feather",
                    "reason": reason,
                })

    return cover_mask, feather_mask, reports


# ------------------ Option 1: Edge-Aware Dynamic Feather ------------------

def compute_option1_feather_schedule(
    gaps: np.ndarray,
    width: int,
    height: int,
    fps: float = 25.0,
    cuts: Optional[List[int]] = None,
    feather_frac: float = 0.032,
    trigger_px: float = 1.5,
) -> np.ndarray:
    """
    Computes Option 1 (Dynamic Edge Feather) per-frame schedule (v1.22 tightened):
      shape (N, 4, 2) float32 -> [comp_pct, feather_px] for (Left, Right, Top, Bottom).

    - Untouched frames (outside smooth fade ramps) have exact [0.0, 0.0].
    - Feather band stays surgical and tight: minor grazes get ~14-22 px and deeper cutoffs
      cap at ~36 px (T/B) / ~42 px (L/R) so ankles, shoes, and non-clipped limbs stay crisp.
    - Wipe center sits at `0.64 * feather_px` (`d <= 0.14 * feather_px` is strict 0% alpha),
      eliminating the hard .mov border completely even under bicubic warp/AE Corner Pin.
    """
    n = int(gaps.shape[0])
    sched = np.zeros((n, 4, 2), dtype=np.float32)
    if n == 0:
        return sched

    W, H = float(max(width, 1)), float(max(height, 1))
    max_feather = (
        max(18.0, min(46.0, W * feather_frac * 0.68)),  # Left (~42px at 1920)
        max(18.0, min(46.0, W * feather_frac * 0.68)),  # Right
        max(16.0, min(38.0, H * feather_frac)),         # Top (~35px at 1080)
        max(16.0, min(38.0, H * feather_frac)),         # Bottom
    )
    dims = (W, W, H, H)

    rad = max(2, int(round(0.16 * max(fps, 1.0))))
    sig = max(1.2, 0.08 * max(fps, 1.0))

    valid_cuts = sorted({int(c) for c in (cuts or []) if 0 < int(c) < n})
    bounds = [0] + valid_cuts + [n]

    for k in range(4):
        g = np.asarray(gaps[:, k], dtype=np.float64)
        # Tight adaptive strength: minor grazes (~2..35px) get 0.38..0.60x (~14-22px); deep cuts cap at 1.0x (~35-42px)
        raw_s = np.where(
            g > float(trigger_px),
            np.clip(0.38 + 0.62 * (g - float(trigger_px)) / (0.14 * dims[k]), 0.38, 1.0),
            0.0,
        )
        if float(np.max(raw_s)) <= 1e-6:
            continue

        sm = np.zeros(n, dtype=np.float64)
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg = raw_s[b0:b1]
            if float(np.max(seg)) <= 1e-6:
                continue
            env = _max_filter_1d(seg, rad)
            seg_sm = _gaussian_1d(env, sig, truncate=3.5)
            res = np.maximum(0.0, seg - seg_sm)
            if float(np.max(res)) > 1e-4:
                seg_sm = np.minimum(1.0, seg_sm + 1.02 * _gaussian_1d(_max_filter_1d(res, max(2, rad // 2)), max(1.0, sig * 0.5)))
            seg_sm[seg_sm < 0.012] = 0.0
            sm[b0:b1] = np.clip(seg_sm, 0.0, 1.0)

        f_px = sm * max_feather[k]
        # 0.64 * f_px puts a 0.14 * f_px (~2.5-5.5px) strict 0% alpha dead-zone right at the hard cut border
        comp_pct = np.where(f_px > 0.5, 100.0 * (0.64 * f_px) / dims[k], 0.0)
        f_px = np.where(f_px > 0.5, f_px, 0.0)
        sched[:, k, 0] = comp_pct.astype(np.float32)
        sched[:, k, 1] = f_px.astype(np.float32)

    return sched


def compute_feather_spans(
    touch_spans: np.ndarray,
    sched: np.ndarray,
    width: int,
    height: int,
    fps: float = 25.0,
    cuts: Optional[List[int]] = None,
) -> np.ndarray:
    """
    Propagates and dilates per-frame border contact spans [u0, u1] across active feather ramps
    so rendered/preview feathering applies strictly around the clipped coach segment without
    blurring other coaches or non-touching limbs near the same border.
    Returns (N, 4, 2) float32; [-1, -1] means full-border fallback.
    """
    n = int(sched.shape[0])
    out = np.full((n, 4, 2), -1.0, dtype=np.float32)
    if n == 0 or touch_spans is None or len(touch_spans) == 0:
        return out
    m = min(n, len(touch_spans))
    ts = np.asarray(touch_spans[:m], dtype=np.float64)
    # Lateral dimension perpendicular to each edge: L/R -> H, T/B -> W
    lat_dims = (float(height), float(height), float(width), float(width))
    rad = max(4, int(round(0.28 * max(fps, 1.0))))
    valid_cuts = sorted({int(c) for c in (cuts or []) if 0 < int(c) < m})
    bounds = [0] + valid_cuts + [m]

    for k in range(4):
        act = sched[:m, k, 0] > 0.01
        if not np.any(act):
            continue
        has_sp = ts[:, k, 1] > ts[:, k, 0]
        if not np.any(has_sp):
            continue
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg_act = act[b0:b1]
            if not np.any(seg_act):
                continue
            seg_has = has_sp[b0:b1]
            if not np.any(seg_has):
                continue
            u0 = np.where(seg_has, ts[b0:b1, k, 0], lat_dims[k])
            u1 = np.where(seg_has, ts[b0:b1, k, 1], 0.0)
            # Temporal min on u0 (= -max(-u0)) and max on u1 so ramps cover full contact extent
            u0_dil = -_max_filter_1d(-u0, rad)
            u1_dil = _max_filter_1d(u1, rad)
            ok_d = seg_act & (u1_dil > u0_dil)
            if np.any(ok_d):
                # Fill any tail ramp frames slightly outside `rad` via nearest valid span in segment
                v_idx = np.where(ok_d)[0]
                xs_s = np.arange(b1 - b0, dtype=np.float64)
                u0_f = np.interp(xs_s, v_idx, u0_dil[v_idx])
                u1_f = np.interp(xs_s, v_idx, u1_dil[v_idx])
                sel = np.where(seg_act)[0]
                out[b0 + sel, k, 0] = np.clip(u0_f[sel], 0.0, lat_dims[k]).astype(np.float32)
                out[b0 + sel, k, 1] = np.clip(u1_f[sel], 0.0, lat_dims[k]).astype(np.float32)
    return out


def apply_directional_alpha_feather(
    alpha_u8: np.ndarray,
    frame_feather: np.ndarray,
    frame_spans: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Multiplies a uint8 alpha channel (H, W) by tight, seam-free directional feather ramps
    matching After Effects ADBE Linear Wipe for frame_feather shape (4, 2) [comp_pct, feather_px].
    When `frame_spans` (4, 2) [u0, u1] is provided, feathering is localized strictly around the
    clipped segment [u0, u1] with a smooth lateral blend so untouched limbs/coaches stay crisp.
    """
    if frame_feather is None or not np.any(frame_feather[:, 0] > 1e-4):
        return alpha_u8

    h, w = alpha_u8.shape[:2]
    out_f = alpha_u8.astype(np.float32)

    for k in range(4):
        comp_pct = float(frame_feather[k, 0])
        feather_px = float(frame_feather[k, 1])
        if comp_pct <= 1e-4 and feather_px <= 1e-4:
            continue
        dim_len = float(w if k in (0, 1) else h)
        lat_len = float(h if k in (0, 1) else w)
        center = (comp_pct / 100.0) * dim_len
        half_f = max(feather_px * 0.5, 1.0)
        if k == 0:  # LEFT
            d = np.arange(w, dtype=np.float32) + 0.5
        elif k == 1:  # RIGHT
            d = (float(w) - 0.5) - np.arange(w, dtype=np.float32)
        elif k == 2:  # TOP
            d = np.arange(h, dtype=np.float32) + 0.5
        else:  # BOTTOM
            d = (float(h) - 0.5) - np.arange(h, dtype=np.float32)

        t = np.clip((d - (center - half_f)) / (2.0 * half_f), 0.0, 1.0)
        ramp = t * t * (3.0 - 2.0 * t)

        # Optional lateral localization to clipped segment [u0, u1]
        use_lat = (
            frame_spans is not None
            and len(frame_spans) > k
            and float(frame_spans[k, 1]) > float(frame_spans[k, 0]) + 1.0
        )
        if use_lat:
            # Scale span if alpha_u8 resolution differs from full output resolution
            u0 = float(frame_spans[k, 0])
            u1 = float(frame_spans[k, 1])
            pad_lat = max(20.0, min(36.0, feather_px * 0.9))
            blend_lat = max(24.0, min(42.0, feather_px * 1.1))
            u_coord = np.arange(int(lat_len), dtype=np.float32) + 0.5
            # Smooth lateral weight = 1 inside [u0 - pad, u1 + pad], smoothly decaying to 0 over blend_lat
            t_lo = np.clip((u_coord - (u0 - pad_lat - blend_lat)) / blend_lat, 0.0, 1.0)
            t_hi = np.clip(((u1 + pad_lat + blend_lat) - u_coord) / blend_lat, 0.0, 1.0)
            lat_w = (t_lo * t_lo * (3.0 - 2.0 * t_lo)) * (t_hi * t_hi * (3.0 - 2.0 * t_hi))
            if k in (0, 1):
                # ramp: (w,), lat_w: (h,) -> 2D multiplier = 1 - lat_w * (1 - ramp)
                out_f *= (1.0 - lat_w[:, None] * (1.0 - ramp[None, :]))
            else:
                # ramp: (h,), lat_w: (w,)
                out_f *= (1.0 - lat_w[None, :] * (1.0 - ramp[:, None]))
        else:
            if k in (0, 1):
                out_f *= ramp[None, :]
            else:
                out_f *= ramp[:, None]

    return np.clip(np.rint(out_f), 0, 255).astype(np.uint8)


def apply_directional_bgr_feather(
    frame_bgr: np.ndarray,
    frame_feather: np.ndarray,
    frame_spans: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Applies directional edge feather over black directly on a BGR preview/cutout frame."""
    if frame_feather is None or not np.any(frame_feather[:, 0] > 1e-4):
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask = apply_directional_alpha_feather(mask, frame_feather, frame_spans=frame_spans)
    return np.clip(frame_bgr.astype(np.float32) * (mask.astype(np.float32)[:, :, None] / 255.0), 0, 255).astype(np.uint8)


# ------------------ Option 2: Auto-Zoom Cover ------------------

def _propagate_nearest(values: np.ndarray, valid: np.ndarray, default_val: float) -> np.ndarray:
    n = len(values)
    idx = np.where(valid)[0]
    if len(idx) == 0:
        return np.full(n, float(default_val), dtype=np.float64)
    return np.interp(np.arange(n, dtype=np.float64), idx.astype(np.float64), values[idx])


def compute_option2_cover_transforms(
    gaps: np.ndarray,
    edge_coords: np.ndarray,
    warped_centers: np.ndarray,
    width: int,
    height: int,
    fps: float = 25.0,
    cuts: Optional[List[int]] = None,
    pad_px: float = 8.0,
    max_scale: float = 2.0,
    trigger_px: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Option 2 (Auto-Zoom Cover) isotropic 2D post-reframe C(i) = (s[i], tx[i], ty[i])
    composed on top of H(i) -> H_out(i) = C(i) @ H(i):
        (x', y') = (s * x + tx, s * y + ty)
    """
    n = int(gaps.shape[0])
    s_out = np.ones(n, dtype=np.float64)
    tx_out = np.zeros(n, dtype=np.float64)
    ty_out = np.zeros(n, dtype=np.float64)
    if n == 0:
        return s_out, tx_out, ty_out

    W, H = float(max(width, 1)), float(max(height, 1))
    pad = float(max(0.0, pad_px))
    s_cap = float(max(1.0, max_scale))
    trig = float(max(0.1, trigger_px))

    s_req = np.ones(n, dtype=np.float64)
    p_eff = np.zeros((n, 4), dtype=np.float64)
    for k in range(4):
        g = gaps[:, k]
        p_eff[:, k] = np.where(g > trig, pad * np.clip(g / 4.0, 0.5, 1.0), 0.0)

    has_L = gaps[:, 0] > trig
    has_R = gaps[:, 1] > trig
    has_T = gaps[:, 2] > trig
    has_B = gaps[:, 3] > trig

    for i in range(n):
        sx_i = 1.0
        sy_i = 1.0
        if has_L[i] and has_R[i]:
            span_x = max(float(edge_coords[i, 1] - edge_coords[i, 0]), 0.15 * W)
            sx_i = (W + p_eff[i, 0] + p_eff[i, 1]) / span_x
        elif has_L[i]:
            sx_i = (W + p_eff[i, 0]) / max(W - float(edge_coords[i, 0]), 0.15 * W)
        elif has_R[i]:
            sx_i = (W + p_eff[i, 1]) / max(float(edge_coords[i, 1]), 0.15 * W)

        if has_T[i] and has_B[i]:
            span_y = max(float(edge_coords[i, 3] - edge_coords[i, 2]), 0.15 * H)
            sy_i = (H + p_eff[i, 2] + p_eff[i, 3]) / span_y
        elif has_T[i]:
            sy_i = (H + p_eff[i, 2]) / max(H - float(edge_coords[i, 2]), 0.15 * H)
        elif has_B[i]:
            sy_i = (H + p_eff[i, 3]) / max(float(edge_coords[i, 3]), 0.15 * H)

        s_req[i] = float(np.clip(max(1.0, sx_i, sy_i), 1.0, s_cap))

    if float(np.max(s_req)) <= 1.0 + 1e-6:
        return s_out, tx_out, ty_out

    rad = max(5, int(round(0.36 * max(fps, 1.0))))
    sig = max(2.2, 0.18 * max(fps, 1.0))
    rad2 = max(3, rad // 2)
    sig2 = max(1.3, sig * 0.45)

    valid_cuts = sorted({int(c) for c in (cuts or []) if 0 < int(c) < n})
    bounds = [0] + valid_cuts + [n]

    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        seg_s = s_req[b0:b1]
        if float(np.max(seg_s)) <= 1.0 + 1e-6:
            continue

        m = b1 - b0
        log_req = np.log(seg_s)
        env = _max_filter_1d(log_req, rad)
        log_sm = _gaussian_1d(env, sig, truncate=4.0)

        res = np.maximum(0.0, log_req - log_sm)
        if float(np.max(res)) > 1e-5:
            add = 1.02 * _gaussian_1d(_max_filter_1d(res, rad2), sig2, truncate=4.0)
            log_sm = np.minimum(np.log(s_cap), log_sm + add)
        log_sm = np.minimum(np.log(s_cap), np.maximum(log_sm, log_req))
        log_sm[log_sm < 2e-4] = 0.0
        s_seg = np.exp(log_sm)

        cx_seg = np.clip(warped_centers[b0:b1, 0], 0.25 * W, 0.75 * W)
        cy_seg = np.clip(warped_centers[b0:b1, 1], 0.25 * H, 0.75 * H)

        hL = has_L[b0:b1]
        hR = has_R[b0:b1]
        hT = has_T[b0:b1]
        hB = has_B[b0:b1]

        ax_raw = cx_seg.copy()
        ay_raw = cy_seg.copy()
        ax_has_pref = np.zeros(m, dtype=bool)
        ay_has_pref = np.zeros(m, dtype=bool)

        for j in range(m):
            sj = float(s_seg[j])
            if sj <= 1.0 + 1e-6:
                continue
            denom = sj - 1.0
            if hL[j] and hR[j]:
                tx_lo = W + p_eff[b0 + j, 1] - sj * float(edge_coords[b0 + j, 1])
                tx_hi = -p_eff[b0 + j, 0] - sj * float(edge_coords[b0 + j, 0])
                ax_raw[j] = float(np.clip(-0.5 * (tx_lo + tx_hi) / denom, 0.0, W))
                ax_has_pref[j] = True
            elif hR[j]:
                ax_raw[j] = 0.0
                ax_has_pref[j] = True
            elif hL[j]:
                ax_raw[j] = W
                ax_has_pref[j] = True
            elif hT[j] or hB[j]:
                ax_raw[j] = float(cx_seg[j])
                ax_has_pref[j] = True

            if hT[j] and hB[j]:
                ty_lo = H + p_eff[b0 + j, 3] - sj * float(edge_coords[b0 + j, 3])
                ty_hi = -p_eff[b0 + j, 2] - sj * float(edge_coords[b0 + j, 2])
                ay_raw[j] = float(np.clip(-0.5 * (ty_lo + ty_hi) / denom, 0.0, H))
                ay_has_pref[j] = True
            elif hB[j]:
                ay_raw[j] = 0.0
                ay_has_pref[j] = True
            elif hT[j]:
                ay_raw[j] = H
                ay_has_pref[j] = True
            elif hL[j] or hR[j]:
                ay_raw[j] = float(cy_seg[j])
                ay_has_pref[j] = True

        ax_prop = _propagate_nearest(ax_raw, ax_has_pref, W * 0.5)
        ay_prop = _propagate_nearest(ay_raw, ay_has_pref, H * 0.5)
        ax_sm = np.clip(_gaussian_1d(ax_prop, sig, truncate=4.0), 0.0, W)
        ay_sm = np.clip(_gaussian_1d(ay_prop, sig, truncate=4.0), 0.0, H)

        tx_seg = (1.0 - s_seg) * ax_sm
        ty_seg = (1.0 - s_seg) * ay_sm

        dtx_pos = np.zeros(m, dtype=np.float64)
        dtx_neg = np.zeros(m, dtype=np.float64)
        dty_pos = np.zeros(m, dtype=np.float64)
        dty_neg = np.zeros(m, dtype=np.float64)

        for j in range(m):
            sj = float(s_seg[j])
            tx_lo = (1.0 - sj) * W
            tx_hi = 0.0
            if hR[j]:
                tx_lo = max(tx_lo, W + p_eff[b0 + j, 1] - sj * float(edge_coords[b0 + j, 1]))
            if hL[j]:
                tx_hi = min(tx_hi, -p_eff[b0 + j, 0] - sj * float(edge_coords[b0 + j, 0]))
            if tx_lo > tx_hi:
                mid = 0.5 * (tx_lo + tx_hi)
                tx_lo = tx_hi = mid
            if tx_seg[j] < tx_lo:
                dtx_pos[j] = tx_lo - tx_seg[j]
            elif tx_seg[j] > tx_hi:
                dtx_neg[j] = tx_seg[j] - tx_hi

            ty_lo = (1.0 - sj) * H
            ty_hi = 0.0
            if hB[j]:
                ty_lo = max(ty_lo, H + p_eff[b0 + j, 3] - sj * float(edge_coords[b0 + j, 3]))
            if hT[j]:
                ty_hi = min(ty_hi, -p_eff[b0 + j, 2] - sj * float(edge_coords[b0 + j, 2]))
            if ty_lo > ty_hi:
                mid = 0.5 * (ty_lo + ty_hi)
                ty_lo = ty_hi = mid
            if ty_seg[j] < ty_lo:
                dty_pos[j] = ty_lo - ty_seg[j]
            elif ty_seg[j] > ty_hi:
                dty_neg[j] = ty_seg[j] - ty_hi

        if float(np.max(dtx_pos)) > 1e-4:
            tx_seg += np.maximum(dtx_pos, 1.01 * _gaussian_1d(_max_filter_1d(dtx_pos, rad2), sig2))
        if float(np.max(dtx_neg)) > 1e-4:
            tx_seg -= np.maximum(dtx_neg, 1.01 * _gaussian_1d(_max_filter_1d(dtx_neg, rad2), sig2))
        if float(np.max(dty_pos)) > 1e-4:
            ty_seg += np.maximum(dty_pos, 1.01 * _gaussian_1d(_max_filter_1d(dty_pos, rad2), sig2))
        if float(np.max(dty_neg)) > 1e-4:
            ty_seg -= np.maximum(dty_neg, 1.01 * _gaussian_1d(_max_filter_1d(dty_neg, rad2), sig2))

        tx_seg = np.where(s_seg > 1.0 + 1e-6, np.clip(tx_seg, (1.0 - s_seg) * W, 0.0), 0.0)
        ty_seg = np.where(s_seg > 1.0 + 1e-6, np.clip(ty_seg, (1.0 - s_seg) * H, 0.0), 0.0)

        s_out[b0:b1] = s_seg
        tx_out[b0:b1] = tx_seg
        ty_out[b0:b1] = ty_seg

    return s_out, tx_out, ty_out


def apply_cover_transforms_to_data(
    data: np.ndarray,
    kind: str,
    s: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
) -> np.ndarray:
    """Composes isotropic post-reframe C(i) = (s[i], tx[i], ty[i]) onto 2D or 3D TrackResult data."""
    out = np.asarray(data, dtype=np.float64).copy()
    if kind == "corner_pin_3d":
        out[:, :, 0] = out[:, :, 0] * s[:, None] + tx[:, None]
        out[:, :, 1] = out[:, :, 1] * s[:, None] + ty[:, None]
    else:
        out[:, 0] = out[:, 0] * s + tx
        out[:, 1] = out[:, 1] * s + ty
        out[:, 2] = out[:, 2] * s
    return out


# ------------------ Unified Entry Point ------------------

def apply_alpha_edge_mitigation(
    result: TrackResult,
    mode: str = "off",
    cuts: Optional[List[int]] = None,
    edge_scan: Optional[Dict[str, object]] = None,
    pad_px: float = 8.0,
    max_scale: float = 2.0,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    """
    Applies 'hybrid' (Smart Cover + Feather), 'feather' (Option 1), 'cover' (Option 2),
    or 'off' to a TrackResult whose target video is a native-alpha or cutout coach video.

    Preserves `result.pre_edge_data` so switching modes live is lossless and instant
    (reusing `result.alpha_edge_cache`).
    """
    mode_key = (mode or "off").strip().lower()
    if mode_key not in ALPHA_EDGE_MODES:
        mode_key = "off"

    if result.pre_edge_data is not None and result.pre_edge_data.shape == result.data.shape:
        result.data = result.pre_edge_data.copy()
    else:
        result.pre_edge_data = result.data.copy()

    result.edge_feather = None
    result.edge_feather_spans = None
    result.alpha_edge_mode = "off"

    if mode_key == "off" or result.num_frames == 0:
        if result.auto_info is not None:
            result.auto_info["alpha_edge_mode"] = "off"
            result.auto_info.pop("alpha_edge_summary", None)
        return {"mode": "off", "exposed_frames": 0}

    if edge_scan is None:
        vpath = result.video_target_path
        supported, det_mask_mode = target_supports_edge_mitigation(vpath)
        if not supported:
            if log_cb:
                log_cb("Alpha edge mitigation skipped: target video is a full scene without alpha/cutout background.")
            if result.auto_info is not None:
                result.auto_info["alpha_edge_mode"] = "off"
                result.auto_info.pop("alpha_edge_summary", None)
            return {"mode": "off", "skipped": True, "exposed_frames": 0}

        cache = result.alpha_edge_cache
        abs_p = os.path.abspath(vpath)
        if (
            isinstance(cache, dict)
            and int(cache.get("scan_ver", 0)) >= 2
            and cache.get("video_path") == abs_p
            and int(cache.get("num_frames", -1)) == result.num_frames
            and abs(float(cache.get("start_sec", -1.0)) - float(result.start_target_sec)) < 1e-4
            and abs(float(cache.get("fps", -1.0)) - float(result.fps)) < 0.05
        ):
            edge_scan = cache
        else:
            edge_scan = scan_alpha_border_touches(
                vpath,
                num_frames=result.num_frames,
                width=result.width,
                height=result.height,
                start_sec=result.start_target_sec,
                fps=result.fps,
                mask_mode=det_mask_mode,
                log_cb=log_cb,
            )
            result.alpha_edge_cache = edge_scan

    gaps, edge_coords, warped_centers = compute_exposed_edge_gaps(result, edge_scan)
    exposed_mask = np.any(gaps > 1.5, axis=1)
    n_exposed = int(np.sum(exposed_mask))
    max_gap_before = float(np.max(gaps)) if gaps.size else 0.0

    if cuts is None:
        cuts = _detect_result_cuts(result)

    if mode_key == "feather":
        sched = compute_option1_feather_schedule(
            gaps, result.width, result.height, fps=result.fps, cuts=cuts
        )
        has_f = float(np.max(sched[:, :, 0])) > 0.01
        result.edge_feather = sched if has_f else None
        result.edge_feather_spans = (
            compute_feather_spans(edge_scan.get("touch_spans"), sched, result.width, result.height, fps=result.fps, cuts=cuts)
            if has_f
            else None
        )
        result.alpha_edge_mode = "feather"
        active_sides = [EDGE_NAMES[k] for k in range(4) if float(np.max(sched[:, k, 0])) > 0.01]
        active_frames = int(np.sum(np.any(sched[:, :, 0] > 0.01, axis=1)))
        summary_txt = (
            f"Option 1 Feather: {active_frames}F feathered ({', '.join(active_sides)})"
            if active_sides
            else "Option 1 Feather: 0 clipped edges exposed"
        )
        info = {
            "mode": "feather",
            "exposed_frames": n_exposed,
            "active_frames": active_frames,
            "active_sides": active_sides,
            "max_gap_before": max_gap_before,
            "summary": summary_txt,
        }
    elif mode_key == "hybrid":
        warp_scales = compute_warp_scales(result)
        body_metrics = _estimate_stabilized_body_metrics(result, edge_scan)
        cover_mask, feather_mask, span_reports = classify_clipped_spans_for_hybrid(
            gaps,
            edge_coords,
            edge_scan,
            warp_scales,
            result.width,
            result.height,
            fps=result.fps,
            cuts=cuts,
            body_metrics=body_metrics,
        )
        gaps_cover = np.where(cover_mask, gaps, 0.0)
        s, tx, ty = compute_option2_cover_transforms(
            gaps_cover,
            edge_coords,
            warped_centers,
            result.width,
            result.height,
            fps=result.fps,
            cuts=cuts,
            pad_px=pad_px,
            max_scale=max_scale,
        )
        result.data = apply_cover_transforms_to_data(result.data, result.kind, s, tx, ty)
        gaps_after_cover, _, _ = compute_exposed_edge_gaps(result, edge_scan)
        sched = compute_option1_feather_schedule(
            gaps_after_cover, result.width, result.height, fps=result.fps, cuts=cuts
        )
        has_f = float(np.max(sched[:, :, 0])) > 0.01
        result.edge_feather = sched if has_f else None
        result.edge_feather_spans = (
            compute_feather_spans(edge_scan.get("touch_spans"), sched, result.width, result.height, fps=result.fps, cuts=cuts)
            if has_f
            else None
        )
        result.alpha_edge_mode = "hybrid"

        n_cover_raw = int(np.sum(np.any(cover_mask & (gaps > 1.5), axis=1)))
        n_zoomed = int(np.sum(s > 1.0005))
        s_max_used = float(np.max(s)) if len(s) else 1.0
        cover_sides = [EDGE_NAMES[k] for k in range(4) if np.any(cover_mask[:, k])]
        feath_sides = [EDGE_NAMES[k] for k in range(4) if float(np.max(sched[:, k, 0])) > 0.01]
        n_feath = int(np.sum(np.any(sched[:, :, 0] > 0.01, axis=1)))
        max_gap_on_cover = float(np.max(gaps_after_cover[cover_mask])) if np.any(cover_mask) else 0.0

        parts = []
        if n_zoomed > 0:
            parts.append(f"Cover {n_cover_raw}F->{n_zoomed}F ({', '.join(cover_sides)}, max {s_max_used:.2f}x)")
        if n_feath > 0:
            parts.append(f"Feather {n_feath}F ({', '.join(feath_sides)})")
        summary_txt = (
            "Smart Hybrid: " + " + ".join(parts)
            if parts
            else "Smart Hybrid: 0 clipped edges exposed (1:1 untouched)"
        )
        info = {
            "mode": "hybrid",
            "exposed_frames": n_exposed,
            "cover_frames": n_cover_raw,
            "zoomed_frames": n_zoomed,
            "cover_sides": cover_sides,
            "feather_frames": n_feath,
            "feather_sides": feath_sides,
            "max_scale_used": s_max_used,
            "max_gap_before": max_gap_before,
            "max_gap_after_cover": max_gap_on_cover,
            "scale_curve": s,
            "tx_curve": tx,
            "ty_curve": ty,
            "span_reports": span_reports,
            "summary": summary_txt,
        }
    else:  # "cover"
        s, tx, ty = compute_option2_cover_transforms(
            gaps,
            edge_coords,
            warped_centers,
            result.width,
            result.height,
            fps=result.fps,
            cuts=cuts,
            pad_px=pad_px,
            max_scale=max_scale,
        )
        result.data = apply_cover_transforms_to_data(result.data, result.kind, s, tx, ty)
        result.alpha_edge_mode = "cover"
        gaps_after, _, _ = compute_exposed_edge_gaps(result, edge_scan)
        max_gap_after = float(np.max(gaps_after)) if gaps_after.size else 0.0
        n_zoomed = int(np.sum(s > 1.0005))
        s_max_used = float(np.max(s)) if len(s) else 1.0
        summary_txt = (
            f"Option 2 Cover: {n_exposed}F clipped -> {n_zoomed}F reframed "
            f"(max zoom {s_max_used:.2f}x, max gap {max_gap_before:.0f}px -> {max_gap_after:.1f}px)"
            if n_exposed > 0
            else "Option 2 Cover: 0 clipped edges exposed (1:1 untouched)"
        )
        info = {
            "mode": "cover",
            "exposed_frames": n_exposed,
            "zoomed_frames": n_zoomed,
            "max_scale_used": s_max_used,
            "max_gap_before": max_gap_before,
            "max_gap_after": max_gap_after,
            "scale_curve": s,
            "tx_curve": tx,
            "ty_curve": ty,
            "summary": summary_txt,
        }

    if result.auto_info is not None:
        result.auto_info["alpha_edge_mode"] = mode_key
        result.auto_info["alpha_edge_summary"] = info["summary"]
    if log_cb:
        log_cb(info["summary"])
    return info
