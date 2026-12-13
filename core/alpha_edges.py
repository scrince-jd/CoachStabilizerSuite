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
from .video_io import FFmpegAlphaReader, has_alpha_channel, probe_video


ALPHA_EDGE_MODES: Dict[str, str] = {
    "off": "Off (Keep 1:1 reference framing)",
    "feather": "Option 1: Dynamic Edge Feather (AE .jsx + Render)",
    "cover": "Option 2: Auto-Zoom Cover (Push clipped edges to border)",
}

# Edge ordering everywhere: 0=Left, 1=Right, 2=Top, 3=Bottom
EDGE_NAMES: Tuple[str, str, str, str] = ("Left", "Right", "Top", "Bottom")
# After Effects ADBE Linear Wipe angles (0° = Bottom->Top, 90° = Left->Right, 180° = Top->Bottom, 270° = Right->Left)
AE_LINEAR_WIPE_ANGLES: Tuple[float, float, float, float] = (90.0, 270.0, 180.0, 0.0)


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


def _detect_result_cuts(result: TrackResult) -> List[int]:
    """
    Detects only true discontinuous camera cuts (ignores fast continuous zooms/pans)
    so Option 1 / Option 2 dilation envelopes never step-jump mid-zoom.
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
    # Collapse burst detections within < 5 frames into a single cut boundary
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
    work_w: int = 320,
    alpha_thresh: int = 64,
    log_cb: Optional[Callable[[str], None]] = None,
) -> Dict[str, object]:
    """
    Scans a native-alpha target video (.mov / .webm) at low resolution (default 320x180)
    and records, per frame and per border (L, R, T, B), whether opaque coach pixels touch
    that border plus the active contact segment [u0, u1] in output pixel coordinates.
    """
    n = int(num_frames)
    W, H = int(width), int(height)
    touch_mask = np.zeros((n, 4), dtype=bool)
    touch_spans = np.full((n, 4, 2), -1.0, dtype=np.float32)
    coach_bbox = np.full((n, 4), -1.0, dtype=np.float32)

    if n <= 0 or not video_path or not os.path.exists(video_path):
        return {
            "video_path": video_path,
            "start_sec": float(start_sec),
            "fps": float(fps),
            "num_frames": n,
            "width": W,
            "height": H,
            "touch_mask": touch_mask,
            "touch_spans": touch_spans,
            "coach_bbox": coach_bbox,
            "sx": 1.0,
            "sy": 1.0,
        }

    meta = probe_video(video_path)
    aw = max(64, min(int(work_w), int(meta.width or W)))
    ah = max(36, int(round(aw * float(meta.height or H) / max(float(meta.width or W), 1.0))))
    sx = float(W) / float(aw)
    sy = float(H) / float(ah)
    resample = abs(float(meta.fps or fps) - float(fps)) > 0.05

    min_px_v = max(3, int(round(ah * 0.022)))
    min_px_h = max(4, int(round(aw * 0.0125)))

    if log_cb:
        log_cb(f"Scanning native alpha borders ({n} frames @ {aw}x{ah})...")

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
            fg = alp > alpha_thresh
            if not np.any(fg):
                continue

            ys_all = np.where(np.any(fg, axis=1))[0]
            xs_all = np.where(np.any(fg, axis=0))[0]
            coach_bbox[i] = [
                float(xs_all[0]) * sx,
                float(ys_all[0]) * sy,
                float(xs_all[-1] + 1) * sx,
                float(ys_all[-1] + 1) * sy,
            ]

            bL = np.any(fg[:, :2], axis=1)
            if int(bL.sum()) >= min_px_v:
                ys = np.where(bL)[0]
                touch_mask[i, 0] = True
                touch_spans[i, 0] = [float(ys[0]) * sy, float(ys[-1] + 1) * sy]

            bR = np.any(fg[:, -2:], axis=1)
            if int(bR.sum()) >= min_px_v:
                ys = np.where(bR)[0]
                touch_mask[i, 1] = True
                touch_spans[i, 1] = [float(ys[0]) * sy, float(ys[-1] + 1) * sy]

            bT = np.any(fg[:2, :], axis=0)
            if int(bT.sum()) >= min_px_h:
                xs = np.where(bT)[0]
                touch_mask[i, 2] = True
                touch_spans[i, 2] = [float(xs[0]) * sx, float(xs[-1] + 1) * sx]

            bB = np.any(fg[-2:, :], axis=0)
            if int(bB.sum()) >= min_px_h:
                xs = np.where(bB)[0]
                touch_mask[i, 3] = True
                touch_spans[i, 3] = [float(xs[0]) * sx, float(xs[-1] + 1) * sx]
    finally:
        ard.release()

    return {
        "video_path": os.path.abspath(video_path),
        "start_sec": float(start_sec),
        "fps": float(fps),
        "num_frames": n,
        "width": W,
        "height": H,
        "touch_mask": touch_mask,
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


# ------------------ Option 1: Edge-Aware Dynamic Feather ------------------

def compute_option1_feather_schedule(
    gaps: np.ndarray,
    width: int,
    height: int,
    fps: float = 25.0,
    cuts: Optional[List[int]] = None,
    feather_frac: float = 0.075,
    trigger_px: float = 1.5,
) -> np.ndarray:
    """
    Computes Option 1 (Dynamic Edge Feather) per-frame schedule:
      shape (N, 4, 2) float32 -> [comp_pct, feather_px] for (Left, Right, Top, Bottom).

    - Untouched frames (outside smooth fade ramps) have exact [0.0, 0.0].
    - Whenever an edge is active, `comp_pct = 100 * (0.52 * feather_px) / dim_len` so the
      hard .mov border always reaches 0% alpha (no visible seam even during fade-in/out).
    """
    n = int(gaps.shape[0])
    sched = np.zeros((n, 4, 2), dtype=np.float32)
    if n == 0:
        return sched

    W, H = float(max(width, 1)), float(max(height, 1))
    max_feather = (
        max(40.0, min(140.0, W * feather_frac * 0.72)),  # Left (~104px at 1920)
        max(40.0, min(140.0, W * feather_frac * 0.72)),  # Right
        max(36.0, min(120.0, H * feather_frac)),         # Top (~81px at 1080)
        max(36.0, min(120.0, H * feather_frac)),         # Bottom
    )
    dims = (W, W, H, H)

    rad = max(3, int(round(0.20 * max(fps, 1.0))))
    sig = max(1.5, 0.10 * max(fps, 1.0))

    valid_cuts = sorted({int(c) for c in (cuts or []) if 0 < int(c) < n})
    bounds = [0] + valid_cuts + [n]

    for k in range(4):
        g = np.asarray(gaps[:, k], dtype=np.float64)
        # Strength ramps continuously from 0 at trigger_px to 1 at trigger_px + 25 px
        raw_s = np.clip((g - float(trigger_px)) / 25.0, 0.0, 1.0)
        # Ensure even a small 2..25px exposed cut gets at least 0.45 strength so the seam vanishes
        raw_s = np.where(g > float(trigger_px), np.maximum(raw_s, 0.45), 0.0)
        if float(np.max(raw_s)) <= 1e-6:
            continue

        sm = np.zeros(n, dtype=np.float64)
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg = raw_s[b0:b1]
            if float(np.max(seg)) <= 1e-6:
                continue
            env = _max_filter_1d(seg, rad)
            seg_sm = _gaussian_1d(env, sig, truncate=3.5)
            # Guarantee smooth envelope covers every active frame cleanly
            res = np.maximum(0.0, seg - seg_sm)
            if float(np.max(res)) > 1e-4:
                seg_sm = np.minimum(1.0, seg_sm + 1.02 * _gaussian_1d(_max_filter_1d(res, max(2, rad // 2)), max(1.0, sig * 0.5)))
            seg_sm[seg_sm < 0.008] = 0.0
            sm[b0:b1] = np.clip(seg_sm, 0.0, 1.0)

        f_px = sm * max_feather[k]
        comp_pct = np.where(f_px > 0.5, 100.0 * (0.52 * f_px) / dims[k], 0.0)
        f_px = np.where(f_px > 0.5, f_px, 0.0)
        sched[:, k, 0] = comp_pct.astype(np.float32)
        sched[:, k, 1] = f_px.astype(np.float32)

    return sched


def apply_directional_alpha_feather(
    alpha_u8: np.ndarray,
    frame_feather: np.ndarray,
) -> np.ndarray:
    """
    Multiplies a uint8 alpha channel (H, W) by the smooth directional feather ramps
    matching After Effects ADBE Linear Wipe for frame_feather shape (4, 2) [comp_pct, feather_px].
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
        if k in (0, 1):
            out_f *= ramp[None, :]
        else:
            out_f *= ramp[:, None]

    return np.clip(np.rint(out_f), 0, 255).astype(np.uint8)


def apply_directional_bgr_feather(
    frame_bgr: np.ndarray,
    frame_feather: np.ndarray,
) -> np.ndarray:
    """Applies directional edge feather over black directly on a BGR preview frame."""
    if frame_feather is None or not np.any(frame_feather[:, 0] > 1e-4):
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask = apply_directional_alpha_feather(mask, frame_feather)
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

    Properties:
    - Exact identity (s=1, tx=0, ty=0) on untouched shots and outside smooth ramps.
    - Respects camera cuts (never pre-zooms across a hard cut).
    - Uses minimal opposite-border-anchored scale (e.g. top-anchored when bottom is cut,
      keeping heads/raised hands inside the frame; left-anchored when right is cut).
    - Guarantees zero exposed clipped edge pixels (up to `max_scale` cap) with C-infinity
      dilation + Gaussian envelope smoothing.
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

    # 1. Per-frame exact minimum scale s_req[i] and preferred anchor (ax, ay)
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

        # Residual smooth upper-envelope enforcement so log_sm >= log_req everywhere
        res = np.maximum(0.0, log_req - log_sm)
        if float(np.max(res)) > 1e-5:
            add = 1.02 * _gaussian_1d(_max_filter_1d(res, rad2), sig2, truncate=4.0)
            log_sm = np.minimum(np.log(s_cap), log_sm + add)
        # Final micro-floor (never dips below exact log_req due to numerical rounding)
        log_sm = np.minimum(np.log(s_cap), np.maximum(log_sm, log_req))
        # Clean sub-0.02% Gaussian tails back to exact 1.0
        log_sm[log_sm < 2e-4] = 0.0
        s_seg = np.exp(log_sm)

        # 2. Smooth dominant anchor (ax, ay) in [0, W] x [0, H] -> tx = (1 - s) * ax, ty = (1 - s) * ay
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

        # 3. Guarantee feasibility intervals [tx_lo, tx_hi] & [ty_lo, ty_hi] smoothly (zero peeking!)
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

        # Clamp back to no-new-edge-exposure bounds [ (1-s)*W, 0 ] x [ (1-s)*H, 0 ] and zero on s==1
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
    Applies Option 1 ('feather'), Option 2 ('cover'), or 'off' to a TrackResult whose
    target video has a native alpha channel.

    Preserves `result.pre_edge_data` so switching between 'off', 'feather', and 'cover'
    is lossless and instant (reusing `result.alpha_edge_cache`).
    """
    mode_key = (mode or "off").strip().lower()
    if mode_key not in ALPHA_EDGE_MODES:
        mode_key = "off"

    # Restore pre-edge baseline if a previous alpha-edge mitigation modified result.data
    if result.pre_edge_data is not None and result.pre_edge_data.shape == result.data.shape:
        result.data = result.pre_edge_data.copy()
    else:
        result.pre_edge_data = result.data.copy()

    result.edge_feather = None
    result.alpha_edge_mode = "off"

    if mode_key == "off" or result.num_frames == 0:
        if result.auto_info is not None:
            result.auto_info["alpha_edge_mode"] = "off"
            result.auto_info.pop("alpha_edge_summary", None)
        return {"mode": "off", "exposed_frames": 0}

    # Allow synthetic/pre-supplied edge_scan in unit tests; otherwise enforce native alpha target only
    if edge_scan is None:
        vpath = result.video_target_path
        if not vpath or not os.path.exists(vpath) or not has_alpha_channel(vpath):
            if log_cb:
                log_cb("Alpha edge mitigation skipped: target video has no native alpha channel.")
            if result.auto_info is not None:
                result.auto_info["alpha_edge_mode"] = "off"
                result.auto_info.pop("alpha_edge_summary", None)
            return {"mode": "off", "skipped": True, "exposed_frames": 0}

        cache = result.alpha_edge_cache
        abs_p = os.path.abspath(vpath)
        if (
            isinstance(cache, dict)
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
        result.edge_feather = sched if float(np.max(sched[:, :, 0])) > 0.01 else None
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
