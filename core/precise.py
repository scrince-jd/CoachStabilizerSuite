"""
Motor unificado GN-IC (Gauss-Newton Inverso-Composicional normalizado, v1.4)
para estabilizar video HD usando un thumbnail o video de referencia.

Características clave:
  * Evalúa la referencia en su resolución nativa (ej. 640x360 sin inventar bordes al reescalar)
    y muestrea directamente el video HD completo (1920x1080) solo en los píxeles de la máscara.
  * Alineación exacta de centros de píxel (`scale_matrix_centered`), eliminando el desvío de 1 px.
  * Selección adaptativa de canal para video YUV 4:2:0: usa luminancia pura `Y` (resolución
    completa, sin sesgo de croma 4:2:0 submuestreado y 3× más rápido) cuando `cc_Y >= 0.990`,
    y cambia automáticamente a ZNCC independiente por canal `BGR` cuando hay tintes de luz o
    diferencia de matriz de color (BT.601 vs BT.709).
  * Jacobiano en float32 (resolución lineal en float64) + muestreo estratificado por gradiente
    (`max_points=14000`): acelera ~4-6× en cuartetos/máscaras grandes manteniendo precisión <0.01 px.
  * Salto adaptativo de pasada gruesa cuando la predicción de velocidad ya encaja (`cc >= 0.94`).
  * Soporta 4 modelos en un mismo solver: `homography` (8 DOF), `affine` (6 DOF),
    `similarity` (4 DOF) y `pos_scale` (3 DOF: Posición + Escala uniforme).
  * Recorte parcial en bordes de pantalla, lectura en hilo paralelo, SIFT multi-escala (640/1280)
    y recuperación hacia atrás con caché JPEG comprimida en RAM.
"""
import queue
import threading
import time
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np

from .ae_export import TrackResult
from .auto_tune import (
    PeakProbeCollector,
    _zncc_1d,
    color_grad_mag,
    color_grad_mag_u8,
    compute_auto_conf_threshold,
    project_homography_local,
)
from .filters import (
    corners_to_homography,
    homography_to_corners,
    is_valid_homography,
)
from .video_io import (
    FFmpegAlphaReader,
    apply_clahe_bgr,
    exact_seek_capture,
    extract_rgb_and_mask,
    probe_video,
    scale_matrix_centered,
)


_DOF_MAP = {
    "homography": 8,
    "affine": 6,
    "similarity": 4,
    "pos_scale": 3,
    "translation": 2,
}


def _blur_hd_roi(
    hd_img: np.ndarray,
    H_hd_to_ref: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    is_color: bool,
    sigma: float = 1.0,
    margin: int = 64,
) -> Tuple[Optional[np.ndarray], int, int]:
    """Recorta, convierte a gris si aplica y aplica prefiltro Gaussiano solo en el ROI proyectado."""
    hh, hw = hd_img.shape[:2]
    try:
        Hinv = np.linalg.inv(H_hd_to_ref)
    except np.linalg.LinAlgError:
        return None, 0, 0

    bx0, bx1 = float(xs.min()), float(xs.max())
    by0, by1 = float(ys.min()), float(ys.max())
    corners = np.float32([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]]).reshape(-1, 1, 2)
    proj = cv2.perspectiveTransform(corners, Hinv).reshape(4, 2)
    if not np.all(np.isfinite(proj)):
        return None, 0, 0

    x0 = max(0, int(np.floor(proj[:, 0].min())) - margin)
    y0 = max(0, int(np.floor(proj[:, 1].min())) - margin)
    x1 = min(hw, int(np.ceil(proj[:, 0].max())) + margin)
    y1 = min(hh, int(np.ceil(proj[:, 1].max())) + margin)
    if x1 - x0 < 20 or y1 - y0 < 20:
        return None, 0, 0

    crop = hd_img[y0:y1, x0:x1]
    if not is_color and crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if sigma > 0.05:
        crop = cv2.GaussianBlur(crop, (0, 0), sigma)
    return crop, x0, y0


def gn_ic_align(
    hd_img: np.ndarray,
    ref_img: np.ndarray,
    mask_u8: np.ndarray,
    H_init: np.ndarray,
    motion: str = "homography",
    max_iter: int = 20,
    eps: float = 0.004,
    blur_sigma: float = 1.0,
    roi_margin: int = 64,
    min_vis: float = 0.30,
    max_points: int = 14000,
    start_cubic: bool = False,
) -> Tuple[float, Optional[np.ndarray], float]:
    """
    Alinea `hd_img` hacia `ref_img` maximizando ZNCC por canal estrictamente sobre `mask_u8 > 0`.
    `motion`: "homography" (8) | "affine" (6) | "similarity" (4) | "pos_scale" (3).
    `H_init`: matriz 3x3 que mapea coordenadas de `hd_img` -> `ref_img`.
    Devuelve (zncc, H_out, fraccion_visible).
    """
    ys, xs = np.where(mask_u8 > 0)
    M_all = len(xs)
    if M_all < 40:
        return -1.0, None, 0.0

    is_color = ref_img.ndim == 3 and ref_img.shape[2] > 1
    C = ref_img.shape[2] if is_color else 1

    cx, cy = float(xs.mean()), float(ys.mean())
    sc = float(max(np.std(xs), np.std(ys), 10.0))

    ref_f = ref_img.astype(np.float32, copy=False)
    gx_all = cv2.Sobel(ref_f, cv2.CV_32F, 1, 0, ksize=3, scale=sc / 8.0)
    gy_all = cv2.Sobel(ref_f, cv2.CV_32F, 0, 1, ksize=3, scale=sc / 8.0)

    # Muestreo estratificado por gradiente en máscaras muy grandes (ej. cuartetos ~43k px):
    # conserva 65% de bordes de mayor información + 35% uniforme para estadísticas ZNCC sin sesgo.
    if max_points > 0 and M_all > max_points:
        gxv, gyv = gx_all[ys, xs], gy_all[ys, xs]
        gmag = np.sum(gxv * gxv + gyv * gyv, axis=1) if is_color else (gxv * gxv + gyv * gyv)
        n_edge = int(max_points * 0.65)
        n_unif = max_points - n_edge
        top_idx = np.argpartition(gmag, -n_edge)[-n_edge:]
        step = max(1, M_all // max(n_unif, 1))
        uni_idx = np.arange(0, M_all, step, dtype=np.intp)[:n_unif]
        sel = np.unique(np.concatenate([top_idx, uni_idx]))
        xs, ys = xs[sel], ys[sel]

    hd_crop, ox, oy = _blur_hd_roi(hd_img, H_init, xs, ys, is_color=is_color, sigma=blur_sigma, margin=roi_margin)
    if hd_crop is None:
        return -1.0, None, 0.0
    ch_h, ch_w = hd_crop.shape[:2]

    u64 = ((xs - cx) / sc).astype(np.float64)
    v64 = ((ys - cy) / sc).astype(np.float64)
    u = u64.astype(np.float32)
    v = v64.astype(np.float32)
    N_inv = np.array([[sc, 0.0, cx], [0.0, sc, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    N_mat = np.array([[1.0 / sc, 0.0, -cx / sc], [0.0, 1.0 / sc, -cy / sc], [0.0, 0.0, 1.0]], dtype=np.float64)

    T_raw = ref_f[ys, xs] if is_color else ref_f[ys, xs][:, None]
    gx_raw = gx_all[ys, xs] if is_color else gx_all[ys, xs][:, None]
    gy_raw = gy_all[ys, xs] if is_color else gy_all[ys, xs][:, None]

    dof = _DOF_MAP.get(motion, 8)

    def build_model(mask_idx: Optional[np.ndarray]):
        if mask_idx is None:
            tr, gxr, gyr, uu, vv = T_raw, gx_raw, gy_raw, u, v
        else:
            tr = T_raw[mask_idx]
            gxr = gx_raw[mask_idx]
            gyr = gy_raw[mask_idx]
            uu = u[mask_idx]
            vv = v[mask_idx]
        m_cur = len(uu)
        Tm = tr - tr.mean(axis=0, keepdims=True)
        sd = np.sqrt(np.mean(Tm * Tm, axis=0, keepdims=True)) + np.float32(1e-6)
        cw = (sd.ravel() > 2.0).astype(np.float32)
        if cw.sum() == 0:
            return None
        cw /= cw.sum()
        sqcw = np.sqrt(cw)
        Tm = Tm / sd
        gxm = gxr / sd
        gym = gyr / sd

        J = np.empty((C, m_cur, dof), dtype=np.float32)
        for c in range(C):
            gxc, gyc = gxm[:, c], gym[:, c]
            Jc = J[c]
            if dof == 8:
                ug = uu * gxc + vv * gyc
                Jc[:, 0] = gxc * uu
                Jc[:, 1] = gxc * vv
                Jc[:, 2] = gxc
                Jc[:, 3] = gyc * uu
                Jc[:, 4] = gyc * vv
                Jc[:, 5] = gyc
                Jc[:, 6] = -uu * ug
                Jc[:, 7] = -vv * ug
            elif dof == 6:
                Jc[:, 0] = gxc * uu
                Jc[:, 1] = gxc * vv
                Jc[:, 2] = gxc
                Jc[:, 3] = gyc * uu
                Jc[:, 4] = gyc * vv
                Jc[:, 5] = gyc
            elif dof == 4:
                Jc[:, 0] = gxc * uu + gyc * vv
                Jc[:, 1] = -gxc * vv + gyc * uu
                Jc[:, 2] = gxc
                Jc[:, 3] = gyc
            elif dof == 3:
                Jc[:, 0] = gxc * uu + gyc * vv
                Jc[:, 1] = gxc
                Jc[:, 2] = gyc
            else:
                Jc[:, 0] = gxc
                Jc[:, 1] = gyc
            Jc -= Jc.mean(axis=0, keepdims=True)
            Jc *= sqcw[c]

        Jf = J.reshape(C * m_cur, dof)
        Tw = (Tm * sqcw[None, :]).T.reshape(C * m_cur)
        JtJ = (Jf.T @ Jf).astype(np.float64)
        db = np.maximum(np.diag(JtJ), 1.0)
        return Tm, cw, sqcw, Jf, Tw, JtJ, db

    full_model = build_model(None)
    if full_model is None:
        return -1.0, None, 0.0

    # cv2.remap limita cada dimensión a 32766: empaquetamos en tira 2D segura si k es grande
    def remap_points(px: np.ndarray, py: np.ndarray, interp: int) -> np.ndarray:
        k = len(px)
        if k <= 32000:
            return cv2.remap(hd_crop, px.reshape(1, k), py.reshape(1, k), interpolation=interp, borderMode=cv2.BORDER_REPLICATE).reshape(k, C)
        cols = 1024
        rows = (k + cols - 1) // cols
        pad = rows * cols - k
        if pad:
            px_p = np.pad(px, (0, pad), mode="edge").reshape(rows, cols)
            py_p = np.pad(py, (0, pad), mode="edge").reshape(rows, cols)
        else:
            px_p = px.reshape(rows, cols)
            py_p = py.reshape(rows, cols)
        return cv2.remap(hd_crop, px_p, py_p, interpolation=interp, borderMode=cv2.BORDER_REPLICATE).reshape(rows * cols, C)[:k]

    T_off = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    try:
        H_crop_inv = np.linalg.inv(H_init.astype(np.float64) @ T_off)
    except np.linalg.LinAlgError:
        return -1.0, None, 0.0
    H_crop_inv /= float(H_crop_inv[2, 2])
    P = H_crop_inv @ N_inv

    def sample(P_cur: np.ndarray, interp: int):
        dn = P_cur[2, 0] * u64 + P_cur[2, 1] * v64 + P_cur[2, 2]
        if np.any(np.abs(dn) < 1e-6):
            return None, -1.0, 0.0, None
        xh = ((P_cur[0, 0] * u64 + P_cur[0, 1] * v64 + P_cur[0, 2]) / dn).astype(np.float32)
        yh = ((P_cur[1, 0] * u64 + P_cur[1, 1] * v64 + P_cur[1, 2]) / dn).astype(np.float32)
        inb = (xh >= 1.0) & (xh < ch_w - 2.0) & (yh >= 1.0) & (yh < ch_h - 2.0)
        vis = float(inb.mean())
        if vis < min_vis:
            return None, -1.0, vis, None
        if vis > 0.998:
            Im = remap_points(xh, yh, interp).astype(np.float32)
            Tm, cw = full_model[0], full_model[1]
            idx = None
        else:
            idx = np.where(inb)[0]
            if len(idx) < 40:
                return None, -1.0, vis, None
            Im = remap_points(xh[idx], yh[idx], interp).astype(np.float32)
            sub = build_model(idx)
            if sub is None:
                return None, -1.0, vis, None
            Tm, cw = sub[0], sub[1]
        Im -= Im.mean(axis=0, keepdims=True)
        sd = np.sqrt(np.mean(Im * Im, axis=0, keepdims=True)) + np.float32(1e-6)
        Im /= sd
        cc = float(np.sum(np.mean(Im * Tm, axis=0, dtype=np.float64) * cw))
        return Im, cc, vis, idx

    is_cubic = bool(start_cubic)
    Im, cc, vis, idx = sample(P, cv2.INTER_CUBIC if is_cubic else cv2.INTER_LINEAR)
    if Im is None:
        return -1.0, None, vis

    # Gentle trust-region damping on projective steps dp[6:8] when the coach mask is narrow
    # (< 22% of frame width): prevents ill-conditioned 8-DOF perspective oscillation on solo coaches
    # while converging to exact 3D tilt on real perspective moves and leaving wide masks untouched.
    g_step_reg = 0.0
    if dof == 8:
        w_frac = float(xs.max() - xs.min() + 1) / float(max(ref_img.shape[1], 1))
        if w_frac < 0.22:
            g_step_reg = 0.015 * (((0.22 / max(w_frac, 0.05)) ** 2) - 1.0)

    lam = 1e-3
    for it in range(max_iter):
        if (not is_cubic) and it == 3:
            Im_c, cc_c, vis_c, idx_c = sample(P, cv2.INTER_CUBIC)
            if Im_c is not None:
                Im, cc, vis, idx = Im_c, cc_c, vis_c, idx_c
            is_cubic = True
        interp_use = cv2.INTER_CUBIC if is_cubic else cv2.INTER_LINEAR
        mdl = full_model if idx is None else build_model(idx)
        if mdl is None:
            break
        Tm, cw, sqcw, Jf, Tw, JtJ, db = mdl
        m_cur = Tm.shape[0]
        Iw = (Im * sqcw[None, :]).T.reshape(C * m_cur)
        err = Iw - Tw
        rhs = (Jf.T @ err).astype(np.float64)
        reg_diag = lam * db
        if g_step_reg > 0.0:
            base_d = float(np.mean(db[:6]))
            reg_diag = reg_diag.copy()
            reg_diag[6] += g_step_reg * base_d
            reg_diag[7] += g_step_reg * base_d
        try:
            dp = np.linalg.solve(JtJ + np.diag(reg_diag), rhs)
        except np.linalg.LinAlgError:
            break

        step_px = float(np.max(np.abs(dp)) * sc)
        if dof == 8:
            dW = np.array(
                [[1.0 + dp[0], dp[1], dp[2]], [dp[3], 1.0 + dp[4], dp[5]], [dp[6], dp[7], 1.0]],
                dtype=np.float64,
            )
        elif dof == 6:
            dW = np.array(
                [[1.0 + dp[0], dp[1], dp[2]], [dp[3], 1.0 + dp[4], dp[5]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        elif dof == 4:
            dW = np.array(
                [[1.0 + dp[0], -dp[1], dp[2]], [dp[1], 1.0 + dp[0], dp[3]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        elif dof == 3:
            dW = np.array(
                [[1.0 + dp[0], 0.0, dp[1]], [0.0, 1.0 + dp[0], dp[2]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        else:
            dW = np.array(
                [[1.0, 0.0, dp[0]], [0.0, 1.0, dp[1]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )

        try:
            P_new = P @ np.linalg.inv(dW)
        except np.linalg.LinAlgError:
            break
        P_new /= float(P_new[2, 2])

        Im2, cc2, vis2, idx2 = sample(P_new, interp_use)
        if Im2 is not None and cc2 >= cc - 1e-6:
            P, Im, cc, vis, idx = P_new, Im2, cc2, vis2, idx2
            lam = max(1e-5, lam * 0.3)
            if is_cubic and step_px < eps:
                break
        else:
            if is_cubic and step_px < eps:
                break
            lam *= 10.0
            if lam > 1e4:
                break

    try:
        H_crop = np.linalg.inv(P @ N_mat)
    except np.linalg.LinAlgError:
        return -1.0, None, vis

    T_off_inv = np.array([[1.0, 0.0, -float(ox)], [0.0, 1.0, -float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_out = H_crop @ T_off_inv
    if abs(H_out[2, 2]) < 1e-9 or not np.all(np.isfinite(H_out)):
        return -1.0, None, vis
    H_out /= float(H_out[2, 2])
    return cc, H_out, vis


def gn_ic_align_robust(
    hd_img: np.ndarray,
    ref_img: np.ndarray,
    mask_u8: np.ndarray,
    H_init: np.ndarray,
    motion: str = "homography",
    max_iter: int = 14,
    eps: float = 0.004,
    blur_sigma: float = 1.0,
    roi_margin: int = 64,
    min_vis: float = 0.30,
    max_points: int = 14000,
    tukey_c: float = 3.6,
    min_inlier_frac: float = 0.48,
    min_std_i: float = 3.5,
    H_alt: Optional[np.ndarray] = None,
) -> Tuple[float, Optional[np.ndarray], float, float]:
    """
    Pulido robusto IRLS (Tukey biweight + normalización afín ponderada por canal) para GN-IC.
    Rechaza automáticamente efectos opacos/luminosos en primer plano (llamas, cintas neón, humo,
    polvo, halos de borde) y sombras parciales que deforman la regresión L2 estándar.

    Guardias anti-divergencia:
      * Exige contraste real en inliers (`std >= min_std_i`) y escala MAD acotada (`sig <= 0.70`).
      * Exige fracción mínima de inliers (`inlier_frac >= min_inlier_frac`).
      * En modelos >= 6 DOF (`affine`/`homography`), exige cobertura espacial ponderada
        (`std_w(u) >= 0.58 * std(u)` y `std_w(v) >= 0.58 * std(v)`) para rechazar oclusiones
        unilaterales masivas (ej. ola cubriendo todas las piernas) y permitir interpolación limpia.
      * Si se pasa `H_alt` (ej. predicción limpia del frame previo), compara ambas semillas bajo
        la escala robusta para recuperarse cuando L2 fue arrastrado por un efecto brillante.
    Devuelve `(wcc_inliers, H_out, vis, inlier_frac)`.
    """
    ys, xs = np.where(mask_u8 > 0)
    M_all = len(xs)
    if M_all < 60:
        return -1.0, None, 0.0, 0.0

    is_color = ref_img.ndim == 3 and ref_img.shape[2] > 1
    C = ref_img.shape[2] if is_color else 1
    cx, cy = float(xs.mean()), float(ys.mean())
    sc = float(max(np.std(xs), np.std(ys), 10.0))

    ref_f = ref_img.astype(np.float32, copy=False)
    gx_all = cv2.Sobel(ref_f, cv2.CV_32F, 1, 0, ksize=3, scale=sc / 8.0)
    gy_all = cv2.Sobel(ref_f, cv2.CV_32F, 0, 1, ksize=3, scale=sc / 8.0)

    if max_points > 0 and M_all > max_points:
        gxv, gyv = gx_all[ys, xs], gy_all[ys, xs]
        gmag = np.sum(gxv * gxv + gyv * gyv, axis=1) if is_color else (gxv * gxv + gyv * gyv)
        n_edge = int(max_points * 0.65)
        n_unif = max_points - n_edge
        top_idx = np.argpartition(gmag, -n_edge)[-n_edge:]
        step = max(1, M_all // max(n_unif, 1))
        uni_idx = np.arange(0, M_all, step, dtype=np.intp)[:n_unif]
        sel = np.unique(np.concatenate([top_idx, uni_idx]))
        xs, ys = xs[sel], ys[sel]

    hd_crop, ox, oy = _blur_hd_roi(
        hd_img, H_init, xs, ys, is_color=is_color, sigma=blur_sigma, margin=max(roi_margin, 72)
    )
    if hd_crop is None:
        return -1.0, None, 0.0, 0.0
    ch_h, ch_w = hd_crop.shape[:2]

    u64 = ((xs - cx) / sc).astype(np.float64)
    v64 = ((ys - cy) / sc).astype(np.float64)
    u = u64.astype(np.float32)
    v = v64.astype(np.float32)
    su_base = max(float(np.std(u)), 1e-3)
    sv_base = max(float(np.std(v)), 1e-3)
    N_inv = np.array([[sc, 0.0, cx], [0.0, sc, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    N_mat = np.array([[1.0 / sc, 0.0, -cx / sc], [0.0, 1.0 / sc, -cy / sc], [0.0, 0.0, 1.0]], dtype=np.float64)

    T_raw = ref_f[ys, xs] if is_color else ref_f[ys, xs][:, None]
    gx_raw = gx_all[ys, xs] if is_color else gx_all[ys, xs][:, None]
    gy_raw = gy_all[ys, xs] if is_color else gy_all[ys, xs][:, None]

    Tm_full = T_raw - T_raw.mean(axis=0, keepdims=True)
    sd_T = np.sqrt(np.mean(Tm_full * Tm_full, axis=0, keepdims=True)) + np.float32(1e-6)
    cw = (sd_T.ravel() > 2.0).astype(np.float32)
    if cw.sum() == 0:
        return -1.0, None, 0.0, 0.0
    cw /= cw.sum()
    Tm_full = Tm_full / sd_T
    gxm_full = gx_raw / sd_T
    gym_full = gy_raw / sd_T

    dof = _DOF_MAP.get(motion, 8)
    m_all = len(u)
    J_full = np.empty((C, m_all, dof), dtype=np.float32)
    for c in range(C):
        gxc, gyc = gxm_full[:, c], gym_full[:, c]
        Jc = J_full[c]
        if dof == 8:
            ug = u * gxc + v * gyc
            Jc[:, 0] = gxc * u
            Jc[:, 1] = gxc * v
            Jc[:, 2] = gxc
            Jc[:, 3] = gyc * u
            Jc[:, 4] = gyc * v
            Jc[:, 5] = gyc
            Jc[:, 6] = -u * ug
            Jc[:, 7] = -v * ug
        elif dof == 6:
            Jc[:, 0] = gxc * u
            Jc[:, 1] = gxc * v
            Jc[:, 2] = gxc
            Jc[:, 3] = gyc * u
            Jc[:, 4] = gyc * v
            Jc[:, 5] = gyc
        elif dof == 4:
            Jc[:, 0] = gxc * u + gyc * v
            Jc[:, 1] = -gxc * v + gyc * u
            Jc[:, 2] = gxc
            Jc[:, 3] = gyc
        else:
            Jc[:, 0] = gxc * u + gyc * v
            Jc[:, 1] = gxc
            Jc[:, 2] = gyc

    def remap_pts(px: np.ndarray, py: np.ndarray) -> np.ndarray:
        k = len(px)
        if k <= 32000:
            return cv2.remap(
                hd_crop, px.reshape(1, k), py.reshape(1, k),
                interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
            ).reshape(k, C).astype(np.float32)
        cols = 1024
        rows = (k + cols - 1) // cols
        pad = rows * cols - k
        px_p = np.pad(px, (0, pad), mode="edge").reshape(rows, cols) if pad else px.reshape(rows, cols)
        py_p = np.pad(py, (0, pad), mode="edge").reshape(rows, cols) if pad else py.reshape(rows, cols)
        return cv2.remap(
            hd_crop, px_p, py_p,
            interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
        ).reshape(rows * cols, C)[:k].astype(np.float32)

    T_off = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)

    def _H_to_P(Hm: np.ndarray) -> Optional[np.ndarray]:
        try:
            Hi = np.linalg.inv(Hm.astype(np.float64) @ T_off)
            if abs(Hi[2, 2]) < 1e-9 or not np.all(np.isfinite(Hi)):
                return None
            Hi /= float(Hi[2, 2])
            return Hi @ N_inv
        except np.linalg.LinAlgError:
            return None

    def sample_raw(P_cur: np.ndarray):
        dn = P_cur[2, 0] * u64 + P_cur[2, 1] * v64 + P_cur[2, 2]
        if np.any(np.abs(dn) < 1e-6):
            return None, 0.0, None
        xh = ((P_cur[0, 0] * u64 + P_cur[0, 1] * v64 + P_cur[0, 2]) / dn).astype(np.float32)
        yh = ((P_cur[1, 0] * u64 + P_cur[1, 1] * v64 + P_cur[1, 2]) / dn).astype(np.float32)
        inb = (xh >= 1.0) & (xh < ch_w - 2.0) & (yh >= 1.0) & (yh < ch_h - 2.0)
        vis = float(inb.mean())
        if vis < min_vis:
            return None, vis, None
        if vis > 0.998:
            return remap_pts(xh, yh), vis, None
        idx = np.where(inb)[0]
        if len(idx) < 60:
            return None, vis, None
        return remap_pts(xh[idx], yh[idx]), vis, idx

    inv_tc = np.float32(1.0 / tukey_c)

    def fit_w(Ir: np.ndarray, Tm: np.ndarray, w_init: Optional[np.ndarray] = None, n_pass: int = 2):
        m = Ir.shape[0]
        w = np.ones(m, dtype=np.float32) if (w_init is None or len(w_init) != m) else w_init.copy()
        a = np.ones(C, dtype=np.float32)
        b = np.zeros(C, dtype=np.float32)
        r_mat = np.empty_like(Tm)
        sig = 0.14
        r = np.zeros(m, dtype=np.float32)
        for _ in range(n_pass):
            ws = float(w.sum()) + 1e-6
            for c in range(C):
                tc = Tm[:, c]
                ic = Ir[:, c]
                mt = float(np.dot(w, tc)) / ws
                mi = float(np.dot(w, ic)) / ws
                dt = tc - mt
                vt = float(np.dot(w, dt * dt)) + 1e-6
                ac = max(float(np.dot(w, dt * (ic - mi))) / vt, 1e-3)
                a[c] = ac
                b[c] = mi - ac * mt
                r_mat[:, c] = (ic - b[c]) / ac - tc
            r = np.abs(r_mat[:, 0]) if C == 1 else np.sqrt(np.sum((r_mat * r_mat) * cw[None, :], axis=1))
            sig = max(float(np.median(r)) * 1.4826, 0.14)
            q2 = np.minimum((r * (inv_tc / np.float32(sig))) ** 2, np.float32(1.0))
            w_new = np.float32(1.0) - q2
            w_new *= w_new
            if float(w_new.mean()) < 0.25:
                qc = r / np.float32(2.5 * sig)
                w_new = np.float32(1.0) / (np.float32(1.0) + qc * qc)
            w = w_new
        q2 = np.minimum((r * (inv_tc / np.float32(sig))) ** 2, np.float32(1.0))
        omt = np.float32(1.0) - q2
        loss = float(np.mean(np.float32(1.0) - omt * omt * omt))
        ws = float(w.sum()) + 1e-6
        wcc = 0.0
        low_si = 999.0
        for c in range(C):
            tc = Tm[:, c]
            ic = Ir[:, c]
            mt = float(np.dot(w, tc)) / ws
            mi = float(np.dot(w, ic)) / ws
            dt = tc - mt
            di = ic - mi
            vi = float(np.dot(w, di * di)) / ws
            if cw[c] > 0.0:
                low_si = min(low_si, float(np.sqrt(max(vi, 0.0))))
            dn = np.sqrt(float(np.dot(w, dt * dt)) * max(vi * ws, 0.0)) + 1e-8
            wcc += float(cw[c]) * float(np.dot(w, dt * di)) / dn
        return w, r_mat, a, b, sig, loss, wcc, low_si

    def eval_loss(Ir: np.ndarray, Tm: np.ndarray, a: np.ndarray, b: np.ndarray, sig: float) -> float:
        if C == 1:
            r = np.abs((Ir[:, 0] - b[0]) / a[0] - Tm[:, 0])
        else:
            acc = np.zeros(Ir.shape[0], dtype=np.float32)
            for c in range(C):
                d = (Ir[:, c] - b[c]) / a[c] - Tm[:, c]
                acc += cw[c] * (d * d)
            r = np.sqrt(acc)
        q2 = np.minimum((r * (inv_tc / np.float32(sig))) ** 2, np.float32(1.0))
        omt = np.float32(1.0) - q2
        return float(np.mean(np.float32(1.0) - omt * omt * omt))

    P = _H_to_P(H_init)
    if P is None:
        return -1.0, None, 0.0, 0.0
    Ir, vis, idx = sample_raw(P)
    if Ir is None:
        return -1.0, None, vis, 0.0
    Tm = Tm_full if idx is None else Tm_full[idx]
    w, r_mat, a, b, sig, loss, wcc, low_si = fit_w(Ir, Tm, n_pass=3)
    H_seed_used = H_init

    if H_alt is not None:
        Pa = _H_to_P(H_alt)
        if Pa is not None:
            Ira, visa, idxa = sample_raw(Pa)
            if Ira is not None:
                Tma = Tm_full if idxa is None else Tm_full[idxa]
                wa, rma, aa, ba, siga, lossa, wcca, lsia = fit_w(Ira, Tma, n_pass=3)
                if lsia >= min_std_i and (
                    (siga < sig * 0.90 and wcca >= wcc - 0.005)
                    or (wcca > wcc + 0.015 and float((wa > 0.25).mean()) >= 0.45)
                ):
                    P, Ir, vis, idx = Pa, Ira, visa, idxa
                    w, r_mat, a, b, sig, loss, wcc, low_si = wa, rma, aa, ba, siga, lossa, wcca, lsia
                    H_seed_used = H_alt

    if low_si < min_std_i or sig > 1.2:
        return -1.0, None, vis, 0.0

    lam = 1e-3
    for it in range(max_iter):
        Tm = Tm_full if idx is None else Tm_full[idx]
        J = J_full if idx is None else J_full[:, idx, :]
        if it > 0:
            if it % 2 == 1 or len(w) != len(Ir):
                w, r_mat, a, b, sig, loss, wcc, low_si = fit_w(Ir, Tm, w_init=w, n_pass=2)
            else:
                for c in range(C):
                    r_mat[:, c] = (Ir[:, c] - b[c]) / a[c] - Tm[:, c]
        ws = float(w.sum()) + 1e-6
        JtWJ = np.zeros((dof, dof), dtype=np.float64)
        rhs = np.zeros(dof, dtype=np.float64)
        for c in range(C):
            wc = w * cw[c]
            Jc = J[c]
            jmean = (wc @ Jc) / (ws * cw[c] + 1e-8)
            Jcz = Jc - jmean[None, :]
            Jw = Jcz * wc[:, None]
            JtWJ += (Jw.T @ Jcz).astype(np.float64)
            rhs += (Jw.T @ r_mat[:, c]).astype(np.float64)
        db = np.maximum(np.diag(JtWJ), 1.0)
        try:
            dp = np.linalg.solve(JtWJ + lam * np.diag(db), rhs)
        except np.linalg.LinAlgError:
            break
        step_px = float(np.max(np.abs(dp)) * sc)
        if dof == 8:
            dW = np.array(
                [[1.0 + dp[0], dp[1], dp[2]], [dp[3], 1.0 + dp[4], dp[5]], [dp[6], dp[7], 1.0]],
                dtype=np.float64,
            )
        elif dof == 6:
            dW = np.array(
                [[1.0 + dp[0], dp[1], dp[2]], [dp[3], 1.0 + dp[4], dp[5]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        elif dof == 4:
            dW = np.array(
                [[1.0 + dp[0], -dp[1], dp[2]], [dp[1], 1.0 + dp[0], dp[3]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        else:
            dW = np.array(
                [[1.0 + dp[0], 0.0, dp[1]], [0.0, 1.0 + dp[0], dp[2]], [0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
        try:
            P_new = P @ np.linalg.inv(dW)
        except np.linalg.LinAlgError:
            break
        P_new /= float(P_new[2, 2])
        Ir2, vis2, idx2 = sample_raw(P_new)
        if Ir2 is not None:
            Tm2 = Tm_full if idx2 is None else Tm_full[idx2]
            loss2 = eval_loss(Ir2, Tm2, a, b, sig)
            if loss2 <= loss + 1e-6:
                P, Ir, vis, idx, loss = P_new, Ir2, vis2, idx2, loss2
                lam = max(1e-5, lam * 0.3)
                if step_px < eps:
                    break
                continue
        lam *= 5.0
        if lam > 1e4:
            break

    Tm = Tm_full if idx is None else Tm_full[idx]
    w, _, _, _, sig, _, wcc, low_si = fit_w(Ir, Tm, w_init=w, n_pass=2)
    inlier_frac = float((w > 0.25).mean())
    if low_si < min_std_i or inlier_frac < min_inlier_frac or sig > 0.70:
        return -1.0, None, vis, inlier_frac

    if dof >= 6:
        uc = u if idx is None else u[idx]
        vc = v if idx is None else v[idx]
        ws = float(w.sum()) + 1e-6
        mu = float(np.dot(w, uc)) / ws
        mv = float(np.dot(w, vc)) / ws
        su = float(np.sqrt(max(float(np.dot(w, (uc - mu) ** 2)) / ws, 0.0)))
        sv = float(np.sqrt(max(float(np.dot(w, (vc - mv) ** 2)) / ws, 0.0)))
        if su < 0.58 * su_base or sv < 0.58 * sv_base:
            return -1.0, None, vis, inlier_frac

    try:
        H_crop = np.linalg.inv(P @ N_mat)
    except np.linalg.LinAlgError:
        return -1.0, None, vis, inlier_frac
    T_off_inv = np.array([[1.0, 0.0, -float(ox)], [0.0, 1.0, -float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_out = H_crop @ T_off_inv
    if abs(H_out[2, 2]) < 1e-9 or not np.all(np.isfinite(H_out)):
        return -1.0, None, vis, inlier_frac
    H_out /= float(H_out[2, 2])

    d_out = abs(float(np.linalg.det(H_out[:2, :2])))
    d_ref = max(abs(float(np.linalg.det(H_seed_used[:2, :2]))), 1e-10)
    if abs(d_out / d_ref - 1.0) > 0.30:
        return -1.0, None, vis, inlier_frac

    return float(wcc), H_out, float(vis), inlier_frac


def gn_ic_align_dark_halo(
    hd_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask_u8: np.ndarray,
    H_init: np.ndarray,
    motion: str = "pos_scale",
    erode_r: int = 4,
    p_init: float = 92.0,
    mul_init: float = 1.45,
    q_sig: float = 50.0,
    blur_sigma: float = 1.0,
    max_iter: int = 20,
    min_inlier_frac: float = 0.44,
    roi_margin: int = 72,
) -> Tuple[float, Optional[np.ndarray], float, float, float]:
    """
    Alineador GN-IC robusto (v1.14) para coaches muy oscurecidos (hasta ~1.5% de contraste 8-bit)
    rodeados por halos aditivos saturados (ej. borde magenta/blanco/verde `255` que sangra 3-5 px
    dentro del alfa) o atravesados por humo/chispas aditivas brillantes (ej. NaughtyGirl intro/outro).

    Combina:
      1. Máscara erosionada + ponderación por distancia al núcleo (`distanceTransform`).
      2. Pre-rechazo en iteración 0 de píxeles con bloom aditivo (`max(B,G,R) > p_init * mul + 12`).
      3. Normalización afín ponderada por canal (`vw >= 1.0`, ganancia `<= 65x`) con pesos `wcc_c^2`
         (suprime automáticamente canales saturados por bloom de color sin fijar ningún tono).
      4. Tukey biweight IRLS con escala acotada por cuantil (`q_sig`) en `pos_scale` (3-DOF) o
         `similarity` (4-DOF) para evitar deriva de perspectiva 8-DOF en baja señal.

    Devuelve `(wcc, H_out, vis, inlier_frac, min_spread)` en espacio `hd_bgr -> ref_bgr`.
    """
    if hd_bgr.ndim != 3 or ref_bgr.ndim != 3 or hd_bgr.shape[2] < 3 or ref_bgr.shape[2] < 3:
        return -1.0, None, 0.0, 0.0, 0.0
    rh, rw = ref_bgr.shape[:2]
    H_seed = np.asarray(H_init, dtype=np.float64).copy()
    if H_seed.shape != (3, 3) or not np.all(np.isfinite(H_seed)) or abs(H_seed[2, 2]) < 1e-9:
        return -1.0, None, 0.0, 0.0, 0.0
    H_seed /= float(H_seed[2, 2])

    mk_bin = (mask_u8 > 127).astype(np.uint8) * 255
    tot_all = int(cv2.countNonZero(mk_bin))
    if tot_all < 80:
        return -1.0, None, 0.0, 0.0, 0.0

    if erode_r > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(erode_r) + 1, 2 * int(erode_r) + 1))
        me = cv2.erode(mk_bin, ker, iterations=1)
        if int(cv2.countNonZero(me)) < 120:
            me = mk_bin
    else:
        me = mk_bin

    mb_all = me > 127
    ys_all, xs_all = np.where(mb_all)
    n_tot = int(ys_all.size)
    if n_tot < 80:
        return -1.0, None, 0.0, 0.0, 0.0

    dist = cv2.distanceTransform(mb_all.astype(np.uint8), cv2.DIST_L2, 3)
    dmax = float(dist.max())
    if dmax < 1.0:
        return -1.0, None, 0.0, 0.0, 0.0
    w_dist = np.clip(dist / max(2.5, min(6.0, dmax * 0.5)), 0.15, 1.0).astype(np.float32)

    # Recortar ROI en HD y convertir a float32 ANTES del blur Gaussiano para preservar contraste oscuro 8-bit
    hd_crop_u8, ox, oy = _blur_hd_roi(hd_bgr, H_seed, xs_all, ys_all, is_color=True, sigma=0.0, margin=roi_margin)
    if hd_crop_u8 is None:
        return -1.0, None, 0.0, 0.0, 0.0
    ch_h, ch_w = hd_crop_u8.shape[:2]
    hd_f = hd_crop_u8.astype(np.float32)
    if blur_sigma > 0.05:
        hd_f = cv2.GaussianBlur(hd_f, (0, 0), blur_sigma)
    ones_c = np.full((ch_h, ch_w), 255, dtype=np.uint8)
    ker3 = np.ones((3, 3), dtype=np.uint8)

    T_off = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_off_inv = np.array([[1.0, 0.0, -float(ox)], [0.0, 1.0, -float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_cur = H_seed @ T_off
    if abs(H_cur[2, 2]) < 1e-9 or not np.all(np.isfinite(H_cur)):
        return -1.0, None, 0.0, 0.0, 0.0
    H_cur /= float(H_cur[2, 2])

    ref_f = ref_bgr[:, :, :3].astype(np.float32, copy=False)
    gx_r = cv2.Sobel(ref_f, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy_r = cv2.Sobel(ref_f, cv2.CV_32F, 0, 1, ksize=3) * 0.125

    use_rot = (motion == "similarity")
    dof = 4 if use_rot else 3
    best_wcc, best_H, best_vis, best_inl, best_spread = -1.0, None, 0.0, 0.0, 0.0
    w_rob: Optional[np.ndarray] = None

    for it in range(max_iter):
        wh = cv2.warpPerspective(hd_f, H_cur, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        wv = cv2.erode(
            cv2.warpPerspective(ones_c, H_cur, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
            ker3,
        )
        mb = mb_all & (wv > 127)
        nv = int(np.count_nonzero(mb))
        vis = float(nv) / float(n_tot)
        if nv < 80 or vis < 0.55:
            break
        t = ref_f[mb]
        w = wh[mb, :3]
        wd0 = w_dist[mb]
        ys, xs = np.where(mb)

        if it == 0 or w_rob is None or len(w_rob) != nv:
            mx_c = np.max(w, axis=1)
            core = wd0 >= 0.70
            if int(np.count_nonzero(core)) < 40:
                core = np.ones(nv, dtype=bool)
            pv = float(np.percentile(mx_c[core], p_init))
            ok = mx_c <= (pv * float(mul_init) + 12.0)
            if int(np.count_nonzero(ok)) < max(40, int(0.22 * nv)):
                ok = mx_c <= (float(np.percentile(mx_c, min(60.0, p_init))) + 8.0)
            wt = wd0 * ok.astype(np.float32)
        else:
            wt = wd0 * w_rob

        wsum = float(wt.sum())
        if wsum < 25.0:
            break
        wn = wt / wsum
        ch_wcc = np.zeros(3, dtype=np.float64)
        errs = np.zeros((nv, 3), dtype=np.float32)
        for c in range(3):
            tc = t[:, c]
            wc = w[:, c]
            mt = float(np.dot(wn, tc))
            mw = float(np.dot(wn, wc))
            td = tc - mt
            wd_c = wc - mw
            vt = float(np.dot(wn, td * td))
            vw = float(np.dot(wn, wd_c * wd_c))
            cov = float(np.dot(wn, td * wd_c))
            if vt < 4.0 or vw < 1.0 or cov <= 0.0:
                continue
            ac = float(np.sqrt(vt / vw))
            if ac > 65.0:
                continue
            ch_wcc[c] = max(0.0, cov / float(np.sqrt(vt * vw)))
            errs[:, c] = (ac * wc + (mt - ac * mw)) - tc

        cw = ch_wcc * ch_wcc
        cw_sum = float(cw.sum())
        if cw_sum < 1e-4:
            break
        cw_n = cw / cw_sum
        wcc = float(np.sum(cw_n * ch_wcc))

        rmag = np.sqrt(np.sum((errs * errs) * cw_n[None, :].astype(np.float32), axis=1))
        act = wt > 0.05
        if int(np.count_nonzero(act)) < 35:
            act = np.ones(nv, dtype=bool)
        r_act = rmag[act]
        med_r = float(np.median(r_act))
        mad = float(np.median(np.abs(r_act - med_r)))
        if q_sig < 49.0:
            qr = float(np.percentile(r_act, q_sig))
            sig_r = max(4.5, min(1.4826 * mad * 1.15, qr * 1.35))
        else:
            sig_r = max(4.5, 1.4826 * mad * 1.15, med_r * 0.90)
        u = rmag / (4.685 * sig_r)
        w_rob = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0).astype(np.float32)
        inl = float(np.mean(w_rob > 0.15))
        wt_use = wd0 * w_rob
        wus = float(wt_use.sum())
        if wus < 20.0:
            break

        xs_f = xs.astype(np.float64)
        ys_f = ys.astype(np.float64)
        wt64 = wt_use.astype(np.float64)
        cx_v = float(np.dot(wt64, xs_f) / wus)
        cy_v = float(np.dot(wt64, ys_f) / wus)
        sx_all = max(float(np.std(xs_f)), 1.0)
        sy_all = max(float(np.std(ys_f)), 1.0)
        sx_r = float(np.sqrt(max(float(np.dot(wt64, (xs_f - cx_v) ** 2)) / wus, 0.0)) / sx_all)
        sy_r = float(np.sqrt(max(float(np.dot(wt64, (ys_f - cy_v) ** 2)) / wus, 0.0)) / sy_all)
        min_sp = min(sx_r, sy_r)

        if it >= 1 and inl >= min_inlier_frac and wcc > best_wcc:
            best_wcc = wcc
            best_H = H_cur.copy()
            best_vis = vis
            best_inl = inl
            best_spread = min_sp

        dx_v = xs_f - cx_v
        dy_v = ys_f - cy_v
        JTJ = np.zeros((dof, dof), dtype=np.float64)
        JTr = np.zeros(dof, dtype=np.float64)
        for c in range(3):
            cwc = float(cw_n[c])
            if cwc < 0.02:
                continue
            jx = gx_r[mb, c].astype(np.float64)
            jy = gy_r[mb, c].astype(np.float64)
            sw = wt64 * cwc
            if use_rot:
                J = np.column_stack([jx, jy, jx * dx_v + jy * dy_v, -jx * dy_v + jy * dx_v])
            else:
                J = np.column_stack([jx, jy, jx * dx_v + jy * dy_v])
            Jw = J * sw[:, None]
            JTJ += Jw.T @ J
            JTr += Jw.T @ errs[:, c].astype(np.float64)
        try:
            dp = np.linalg.solve(JTJ + np.eye(dof, dtype=np.float64) * 1e-2, JTr)
        except np.linalg.LinAlgError:
            break
        dx = float(np.clip(dp[0], -8.0, 8.0))
        dy = float(np.clip(dp[1], -8.0, 8.0))
        ds = float(np.clip(dp[2], -0.04, 0.04))
        dth = float(np.clip(dp[3], -0.04, 0.04)) if use_rot else 0.0
        sf = 1.0 + ds
        if use_rot:
            ct, st = float(np.cos(dth)), float(np.sin(dth))
            a00, a01 = sf * ct, -sf * st
            a10, a11 = sf * st, sf * ct
            tx = dx + cx_v - (a00 * cx_v + a01 * cy_v)
            ty = dy + cy_v - (a10 * cx_v + a11 * cy_v)
            M_upd = np.array([[a00, a01, tx], [a10, a11, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            M_upd = np.array([[sf, 0.0, dx - ds * cx_v], [0.0, sf, dy - ds * cy_v], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_cur = M_upd @ H_cur
        if abs(H_cur[2, 2]) < 1e-9 or not np.all(np.isfinite(H_cur)):
            break
        H_cur /= float(H_cur[2, 2])
        if abs(dx) < 0.004 and abs(dy) < 0.004 and abs(ds) < 1e-4 and abs(dth) < 1e-4:
            break

    if best_H is None:
        return -1.0, None, best_vis, best_inl, best_spread
    H_out = best_H @ T_off_inv
    if abs(H_out[2, 2]) < 1e-9 or not np.all(np.isfinite(H_out)):
        return -1.0, None, best_vis, best_inl, best_spread
    H_out /= float(H_out[2, 2])
    return float(best_wcc), H_out, float(best_vis), float(best_inl), float(best_spread)


def _try_dark_halo_hd(
    hd_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask_u8: np.ndarray,
    H_seed_hd: np.ndarray,
    H_ref_hd: np.ndarray,
    Sr: np.ndarray,
    Sr_inv: np.ndarray,
    W: int,
    Hh: int,
    piv_hd: Optional[Tuple[float, float]] = None,
    motion: str = "pos_scale",
    heavy_smoke: bool = False,
    blur_sigma: float = 1.0,
    max_step_px: float = 35.0,
    max_dlog_s: float = 0.04,
) -> Tuple[float, Optional[np.ndarray], float]:
    """
    Envuelve `gn_ic_align_dark_halo` en espacio HD completo con validación estricta anti-alucinación:
      - Nivel primario (`p_init=92, q_sig=50`): prueba `erode_r=4` y luego `erode_r=2` (`inl >= 0.50`).
      - Nivel humo denso (`heavy_smoke=True`, `p_init=55, q_sig=30`, `erode_r=2`): exige `inl >= 0.44`
        y dispersión espacial `min_spread >= 0.60` (evita deriva en capas con >55% ocluido).
      - Verifica suavidad de escala (`|Δlog s| <= max_dlog_s`) y traslación en espacio referencia.
    """
    m_use = "similarity" if motion == "similarity" else "pos_scale"
    piv_p = piv_hd if piv_hd is not None else (W * 0.5, Hh * 0.5)
    H_proj = project_homography_local(H_seed_hd, piv_p, m_use)
    H_ref_p = project_homography_local(H_ref_hd, piv_p, m_use)
    H_r0 = Sr @ H_proj
    if abs(H_r0[2, 2]) < 1e-9 or not np.all(np.isfinite(H_r0)):
        return -1.0, None, 0.0
    H_r0 /= float(H_r0[2, 2])

    rw = max(ref_bgr.shape[1], 1)
    er_big = max(2, int(round(4.0 * rw / 640.0)))
    er_sm = max(1, int(round(2.0 * rw / 640.0)))

    sc_ref = float(np.sqrt(max(abs(float(np.linalg.det(H_ref_p[:2, :2]))), 1e-8)))
    ctr = np.array([W * 0.5, Hh * 0.5, 1.0], dtype=np.float64)
    p_ref_c = H_ref_p @ ctr
    if abs(p_ref_c[2]) < 1e-9:
        return -1.0, None, 0.0
    p_ref_xy = p_ref_c[:2] / float(p_ref_c[2])

    tiers = [
        (er_big, 92.0, 1.45, 50.0, 0.50, 0.48),
        (er_sm, 92.0, 1.45, 50.0, 0.50, 0.48),
    ]
    if heavy_smoke:
        tiers.append((er_sm, 55.0, 1.45, 30.0, 0.44, 0.60))

    best_conf, best_H, best_vis = -1.0, None, 0.0
    for ti, (er, pi, mi, qs, min_inl, min_sp) in enumerate(tiers):
        if ti == 1 and best_conf >= 0.80:
            break
        if ti == 2 and best_conf >= 0.78:
            break
        wcc, Hr, vv, inl, sp = gn_ic_align_dark_halo(
            hd_bgr, ref_bgr, mask_u8, H_r0, motion=m_use,
            erode_r=er, p_init=pi, mul_init=mi, q_sig=qs,
            blur_sigma=blur_sigma, max_iter=20, min_inlier_frac=min_inl,
        )
        if Hr is None or wcc < 0.78 or inl < min_inl or sp < min_sp or vv < 0.70:
            continue
        H_hd = Sr_inv @ Hr
        if abs(H_hd[2, 2]) < 1e-9 or not np.all(np.isfinite(H_hd)):
            continue
        H_hd /= float(H_hd[2, 2])
        if not is_valid_homography(H_hd, W, Hh):
            continue
        sc_cur = float(np.sqrt(max(abs(float(np.linalg.det(H_hd[:2, :2]))), 1e-8)))
        if abs(np.log(max(sc_cur, 1e-6) / max(sc_ref, 1e-6))) > max_dlog_s:
            continue
        p_cur_c = H_hd @ ctr
        if abs(p_cur_c[2]) < 1e-9:
            continue
        dp_hd = float(np.linalg.norm((p_cur_c[:2] / float(p_cur_c[2])) - p_ref_xy))
        if dp_hd * min(1.0, sc_ref) > max_step_px:
            continue
        inl_conf = float(wcc * min(1.0, 0.65 + 0.55 * inl))
        if inl_conf > best_conf:
            best_conf, best_H, best_vis = inl_conf, H_hd, vv

    return best_conf, best_H, best_vis


def gn_ic_align_low_vis(
    hd_img: np.ndarray,
    ref_img: np.ndarray,
    mask_u8: np.ndarray,
    H_init: np.ndarray,
    allow_scale: bool = True,
    blur_sigma: float = 0.9,
    max_iter: int = 24,
    min_px: int = 30,
) -> Tuple[float, Optional[np.ndarray], float, int, float]:
    """
    Alineador GN-IC anclado (v1.14) para entradas y salidas por borde con visibilidad ultra-baja
    (`0.0025 <= vis < 0.45`, hasta ~30 px de referencia, ej. BoyWithLuv f=55 con 68 px de los
    3 sombreros asomando por el borde inferior).

    Parte de `H_init` extrapolada por velocidad (conservando inclinación/perspectiva 3D real) y
    refina 3-DOF `(dx, dy, ds)` si `nv >= 500` y el ancho visible cubre `>= 20%` del cuadro, o
    2-DOF `(dx, dy)` en franjas mínimas (`< 500` px) con máscara erosionada 3x3 contra bordes.
    Devuelve `(cc, H_out, vis, n_px, std_hd_max)` en espacio `hd_img -> ref_img`.
    """
    rh, rw = ref_img.shape[:2]
    hh, hw = hd_img.shape[:2]
    H_cur = np.asarray(H_init, dtype=np.float64).copy()
    if H_cur.shape != (3, 3) or not np.all(np.isfinite(H_cur)) or abs(H_cur[2, 2]) < 1e-9:
        return -1.0, None, 0.0, 0, 0.0
    H_cur /= float(H_cur[2, 2])

    mk_b = mask_u8 > 127
    tot_m = int(np.count_nonzero(mk_b))
    if tot_m < 40:
        return -1.0, None, 0.0, 0, 0.0

    is_color = (hd_img.ndim == 3 and ref_img.ndim == 3 and hd_img.shape[2] >= 3 and ref_img.shape[2] >= 3)
    C = 3 if is_color else 1
    hd_src = hd_img[:, :, :3] if is_color else (cv2.cvtColor(hd_img, cv2.COLOR_BGR2GRAY) if hd_img.ndim == 3 else hd_img)
    ref_src = ref_img[:, :, :3] if is_color else (cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if ref_img.ndim == 3 else ref_img)

    hd_f = hd_src.astype(np.float32)
    if blur_sigma > 0.05:
        hd_f = cv2.GaussianBlur(hd_f, (0, 0), blur_sigma)
    ref_f = ref_src.astype(np.float32, copy=False)
    gx_r = cv2.Sobel(ref_f, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy_r = cv2.Sobel(ref_f, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    ones_h = np.full((hh, hw), 255, dtype=np.uint8)
    ker3 = np.ones((3, 3), dtype=np.uint8)

    best_cc, best_H, best_vis, best_px, best_std = -1.0, None, 0.0, 0, 0.0
    for _ in range(max_iter):
        wh = cv2.warpPerspective(
            hd_f, H_cur, (rw, rh), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0) if is_color else 0,
        )
        wv = cv2.erode(
            cv2.warpPerspective(ones_h, H_cur, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
            ker3,
        )
        mb = mk_b & (wv > 127)
        nv = int(np.count_nonzero(mb))
        if nv < min_px:
            break
        ys, xs = np.where(mb)
        xs_f = xs.astype(np.float64)
        ys_f = ys.astype(np.float64)
        cx_v, cy_v = float(xs_f.mean()), float(ys_f.mean())
        use_s = bool(allow_scale and nv >= 500 and float(np.ptp(xs_f)) >= rw * 0.20)
        dof = 3 if use_s else 2
        JTJ = np.zeros((dof, dof), dtype=np.float64)
        JTr = np.zeros(dof, dtype=np.float64)
        ccs = []
        max_std_h = 0.0
        for ch_i in range(C):
            t = ref_f[mb, ch_i] if is_color else ref_f[mb]
            w = wh[mb, ch_i] if is_color else wh[mb]
            td = t - float(t.mean())
            wd = w - float(w.mean())
            std_t = float(np.sqrt(float(np.dot(td, td)) / nv))
            std_w = float(np.sqrt(float(np.dot(wd, wd)) / nv))
            max_std_h = max(max_std_h, std_w)
            if std_t < 3.5 or std_w < 3.5:
                continue
            ts = float(np.sqrt(float(np.dot(td, td)))) + 1e-6
            ws = float(np.sqrt(float(np.dot(wd, wd)))) + 1e-6
            ccs.append(float(np.dot(td, wd) / (ts * ws)))
            err = (wd * (ts / ws)) - td
            jx = (gx_r[mb, ch_i] if is_color else gx_r[mb]).astype(np.float64)
            jy = (gy_r[mb, ch_i] if is_color else gy_r[mb]).astype(np.float64)
            if use_s:
                J = np.column_stack([jx, jy, jx * (xs_f - cx_v) + jy * (ys_f - cy_v)])
            else:
                J = np.column_stack([jx, jy])
            JTJ += J.T @ J
            JTr += J.T @ err.astype(np.float64)
        if not ccs:
            break
        cc_m = float(np.mean(ccs))
        if cc_m > best_cc:
            best_cc = cc_m
            best_H = H_cur.copy()
            best_vis = float(nv) / float(tot_m)
            best_px = nv
            best_std = max_std_h
        try:
            dp = np.linalg.solve(JTJ + np.eye(dof, dtype=np.float64) * 1e-3, JTr)
        except np.linalg.LinAlgError:
            break
        dx = float(np.clip(dp[0], -8.0, 8.0))
        dy = float(np.clip(dp[1], -8.0, 8.0))
        ds = float(np.clip(dp[2], -0.05, 0.05)) if use_s else 0.0
        sf = 1.0 + ds
        M_upd = np.array([[sf, 0.0, dx - ds * cx_v], [0.0, sf, dy - ds * cy_v], [0.0, 0.0, 1.0]], dtype=np.float64)
        H_cur = M_upd @ H_cur
        if abs(H_cur[2, 2]) < 1e-9 or not np.all(np.isfinite(H_cur)):
            break
        H_cur /= float(H_cur[2, 2])
        if abs(dx) < 0.005 and abs(dy) < 0.005 and abs(ds) < 1e-4:
            break

    return float(best_cc), best_H, float(best_vis), int(best_px), float(best_std)


def _try_low_vis_hd(
    hd_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask_u8: np.ndarray,
    H_seed_hd: np.ndarray,
    Sr: np.ndarray,
    Sr_inv: np.ndarray,
    W: int,
    Hh: int,
    adj_raw_cc: float = 0.85,
    use_color: bool = True,
    blur_sigma: float = 0.9,
) -> Tuple[float, Optional[np.ndarray], float]:
    """
    Envuelve `gn_ic_align_low_vis` en espacio HD con validación estricta anti-alucinación.
    Devuelve `(eff_cc, H_hd, vis)` usando la convención `eff_cc = raw_cc * (vis / 0.55)` para
    que `smooth_homography_local` recupere el ZNCC visible exacto sin cambiar el esquema de datos.
    """
    H_r0 = Sr @ H_seed_hd
    if abs(H_r0[2, 2]) < 1e-9 or not np.all(np.isfinite(H_r0)):
        return -1.0, None, 0.0
    H_r0 /= float(H_r0[2, 2])

    hd_y = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2GRAY) if hd_bgr.ndim == 3 else hd_bgr
    ref_y = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY) if ref_bgr.ndim == 3 else ref_bgr
    min_px = max(30, int(round(32.0 * (ref_bgr.shape[1] / 640.0) ** 2)))

    # Probar luminancia Y (clave en thumbnails recolorizados / sin color grading como BoyWithLuv,
    # donde Y supera a RGB por +0.16) y también RGB si `use_color=True` (prefiriendo RGB en empate).
    cc_y, Hr_y, vv_y, npx_y, std_y = gn_ic_align_low_vis(
        hd_y, ref_y, mask_u8, H_r0, allow_scale=True, blur_sigma=blur_sigma, max_iter=24, min_px=min_px,
    )
    cc, Hr, vv, npx, std_h = cc_y, Hr_y, vv_y, npx_y, std_y
    if use_color and hd_bgr.ndim == 3 and ref_bgr.ndim == 3 and (Hr_y is None or cc_y < 0.92):
        cc_c, Hr_c, vv_c, npx_c, std_c = gn_ic_align_low_vis(
            hd_bgr, ref_bgr, mask_u8, H_r0, allow_scale=True, blur_sigma=blur_sigma, max_iter=24, min_px=min_px,
        )
        if Hr_c is not None and (Hr is None or cc_c >= cc_y - 0.02):
            cc, Hr, vv, npx, std_h = cc_c, Hr_c, vv_c, npx_c, std_c

    if Hr is None or npx < min_px or vv < 0.0025 or vv >= 0.55:
        # En la última franja mínima de entrada/salida (ej. BoyWithLuv f=55 donde solo asoman
        # 2-3 px de sombrero), `run_gn_homography` ya erosionó `mask_u8` en 1 px (`erode_px=1`).
        # Restaurar exactamente ese 1 px con umbrales estrictos (`cc >= 0.78`, `dev <= 7 px`)
        # aprovecha hasta el primer píxel sólido sin enganchar ruido ni halos vacíos.
        er_undo = cv2.dilate((mask_u8 > 127).astype(np.uint8) * 255, np.ones((3, 3), dtype=np.uint8), iterations=1)
        min_px_tip = max(18, min_px // 2)
        cc_ty, Hr_ty, vv_ty, npx_ty, std_ty = gn_ic_align_low_vis(
            hd_y, ref_y, er_undo, H_r0, allow_scale=False, blur_sigma=blur_sigma, max_iter=20, min_px=min_px_tip,
        )
        cc, Hr, vv, npx, std_h = cc_ty, Hr_ty, vv_ty, npx_ty, std_ty
        if use_color and hd_bgr.ndim == 3 and ref_bgr.ndim == 3 and (Hr_ty is None or cc_ty < 0.92):
            cc_tc, Hr_tc, vv_tc, npx_tc, std_tc = gn_ic_align_low_vis(
                hd_bgr, ref_bgr, er_undo, H_r0, allow_scale=False, blur_sigma=blur_sigma, max_iter=20, min_px=min_px_tip,
            )
            if Hr_tc is not None and (Hr is None or cc_tc >= cc_ty - 0.02):
                cc, Hr, vv, npx, std_h = cc_tc, Hr_tc, vv_tc, npx_tc, std_tc
        if Hr is None or npx < min_px_tip or vv < 0.0010 or vv >= 0.05 or cc < 0.78 or std_h < 6.0:
            return -1.0, None, vv
        used_tip = True
    else:
        used_tip = False

    # Umbrales estrictos según el tamaño de la franja visible (evita enganchar halos o ruido de cielo)
    if used_tip:
        cc_min = 0.78
        max_dev = 7.0
        min_std = 6.0
    elif npx < 120 or vv < 0.01:
        cc_min = 0.65
        max_dev = 8.0
        min_std = 6.0
    elif vv < 0.06:
        cc_min = min(0.70, max(0.46, float(adj_raw_cc) - 0.26))
        max_dev = 10.0
        min_std = 4.5
    else:
        cc_min = min(0.76, max(0.48, float(adj_raw_cc) - 0.22))
        max_dev = 18.0
        min_std = 4.0

    if cc < cc_min or std_h < min_std:
        return -1.0, None, vv

    H_hd = Sr_inv @ Hr
    if abs(H_hd[2, 2]) < 1e-9 or not np.all(np.isfinite(H_hd)):
        return -1.0, None, vv
    H_hd /= float(H_hd[2, 2])
    if not is_valid_homography(H_hd, W, Hh):
        return -1.0, None, vv

    sc_seed = float(np.sqrt(max(abs(float(np.linalg.det(H_seed_hd[:2, :2]))), 1e-8)))
    sc_cur = float(np.sqrt(max(abs(float(np.linalg.det(H_hd[:2, :2]))), 1e-8)))
    if abs(np.log(max(sc_cur, 1e-6) / max(sc_seed, 1e-6))) > 0.04:
        return -1.0, None, vv

    c_seed = homography_to_corners(H_seed_hd, W, Hh)
    c_cur = homography_to_corners(H_hd, W, Hh)
    dev_hd = float(np.max(np.linalg.norm(c_cur - c_seed, axis=1)))
    if dev_hd > max_dev:
        return -1.0, None, vv

    eff_cc = float(cc * min(1.0, vv / 0.55))
    return eff_cc, H_hd, float(vv)


def _extrapolate_iso_step(
    H1: np.ndarray,
    H2: np.ndarray,
    W: int,
    Hh: int,
    max_s_ratio: float = 1.10,
) -> Optional[np.ndarray]:
    """
    Extrapola un paso isotrópico puro `(dx, dy, escala)` desde `H2 -> H1` sobre `H1`,
    preservando exactamente la perspectiva `g`, sesgo `u` y rotación `θ` de `H1`
    (evita amplificar 10x ruido 8-DOF en bordes parciales u oclusiones por telón).
    """
    try:
        s1 = float(np.sqrt(max(abs(float(np.linalg.det(H1[:2, :2]))), 1e-8)))
        s2 = float(np.sqrt(max(abs(float(np.linalg.det(H2[:2, :2]))), 1e-8)))
        sr_step = float(np.clip(s1 / max(s2, 1e-6), 1.0 / max_s_ratio, max_s_ratio))
        c_hd = np.array([W * 0.5, Hh * 0.5, 1.0], dtype=np.float64)
        q1 = H1 @ c_hd
        q2 = H2 @ c_hd
        if abs(q1[2]) < 1e-9 or abs(q2[2]) < 1e-9:
            return None
        p1_xy = q1[:2] / float(q1[2])
        p2_xy = q2[:2] / float(q2[2])
        p_tgt = p1_xy + (p1_xy - p2_xy)
        M_iso = np.array(
            [
                [sr_step, 0.0, float(p_tgt[0] - sr_step * p1_xy[0])],
                [0.0, sr_step, float(p_tgt[1] - sr_step * p1_xy[1])],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        Hp = M_iso @ H1
        if abs(Hp[2, 2]) < 1e-9 or not np.all(np.isfinite(Hp)):
            return None
        Hp /= float(Hp[2, 2])
        return Hp if is_valid_homography(Hp, W, Hh) else None
    except (np.linalg.LinAlgError, ValueError):
        return None


def _masked_local_zncc(
    t_f: np.ndarray,
    w_f: np.ndarray,
    mk_f: np.ndarray,
    ksize: int = 13,
    min_cov_frac: float = 0.35,
) -> np.ndarray:
    """ZNCC local enmascarado O(HW) vía `cv2.boxFilter` para detectar regiones no ocluidas."""
    ks = (int(ksize), int(ksize))
    cnt = cv2.boxFilter(mk_f, cv2.CV_32F, ks, normalize=False, borderType=cv2.BORDER_CONSTANT)
    valid = cnt >= max(16.0, float(ksize * ksize) * float(min_cov_frac))
    inv_c = np.where(valid, 1.0 / np.maximum(cnt, 1.0), 0.0).astype(np.float32)
    tm = t_f * mk_f
    wm = w_f * mk_f
    mt = cv2.boxFilter(tm, cv2.CV_32F, ks, normalize=False, borderType=cv2.BORDER_CONSTANT) * inv_c
    mw = cv2.boxFilter(wm, cv2.CV_32F, ks, normalize=False, borderType=cv2.BORDER_CONSTANT) * inv_c
    mt2 = cv2.boxFilter(tm * tm, cv2.CV_32F, ks, normalize=False, borderType=cv2.BORDER_CONSTANT) * inv_c
    mw2 = cv2.boxFilter(wm * wm, cv2.CV_32F, ks, normalize=False, borderType=cv2.BORDER_CONSTANT) * inv_c
    mtw = cv2.boxFilter(tm * wm, cv2.CV_32F, ks, normalize=False, borderType=cv2.BORDER_CONSTANT) * inv_c
    vt = np.maximum(mt2 - mt * mt, 0.0)
    vw = np.maximum(mw2 - mw * mw, 0.0)
    cov = mtw - mt * mw
    ok = valid & (vt >= 25.0) & (vw >= 9.0) & (mk_f > 0.5)
    return np.where(ok, cov / np.sqrt(np.maximum(vt * vw, 1e-6)), -1.0).astype(np.float32)


def gn_ic_align_partial_occ(
    hd_img: np.ndarray,
    ref_img: np.ndarray,
    mask_u8: np.ndarray,
    H_init: np.ndarray,
    ksize: int = 13,
    patch_thr: float = 0.58,
    blur_sigma: float = 1.0,
    max_iter: int = 12,
    min_px: int = 65,
    allow_scale: bool = True,
    roi_margin: int = 72,
) -> Tuple[float, Optional[np.ndarray], float, int, float, float, float]:
    """
    Alineador GN-IC anclado para oclusiones parciales opacas dentro del encuadre (v1.15):
    telones abriéndose/cerrándose (ej. AlwaysLookOn f=0..19 donde 5–60% del cuarteto es visible),
    puertas corredizas, pilares, barridos/wipes, iris o apariciones escalonadas de coaches.

    Funciona en 2 rondas externas con máscara `occ_m` fija (objetivo monótono):
      1. Descubre componentes espacialmente coherentes (`>= 35 px`) con ZNCC local por parche
         `>= patch_thr` (invariante al color/brillo del oclusor y a tintes de iluminación).
      2. Ajusta normalización afín ponderada por canal (`wcc_c^2`) + Tukey biweight IRLS
         con amortiguación Levenberg-Marquardt para recortar bordes del telón y accesorios emisivos.
      3. Refina `3-DOF (dx, dy, ds)` si la fracción no ocluida es `>= 16%` con palanca suficiente
         (`x_span >= 22%` o `y_span >= 48%`), o `2-DOF (dx, dy)` en rendijas estrechas (`< 16%`)
         conservando la perspectiva/rotación/sesgo y pendiente de zoom de `H_init`.

    Devuelve `(wcc, H_out, occ_frac, n_inl, med_lc, max_std_hd, screen_vis)` en `hd_img -> ref_img`.
    """
    rh, rw = ref_img.shape[:2]
    H_seed = np.asarray(H_init, dtype=np.float64).copy()
    if H_seed.shape != (3, 3) or not np.all(np.isfinite(H_seed)) or abs(H_seed[2, 2]) < 1e-9:
        return -1.0, None, 0.0, 0, 0.0, 0.0, 0.0
    H_seed /= float(H_seed[2, 2])

    mk_b = mask_u8 > 127
    ys_all, xs_all = np.where(mk_b)
    tot_m = int(ys_all.size)
    if tot_m < 80:
        return -1.0, None, 0.0, 0, 0.0, 0.0, 0.0

    is_color = (hd_img.ndim == 3 and ref_img.ndim == 3 and hd_img.shape[2] >= 3 and ref_img.shape[2] >= 3)
    C = 3 if is_color else 1
    hd_crop_u8, ox, oy = _blur_hd_roi(hd_img, H_seed, xs_all, ys_all, is_color=is_color, sigma=0.0, margin=roi_margin)
    if hd_crop_u8 is None:
        return -1.0, None, 0.0, 0, 0.0, 0.0, 0.0
    ch_h, ch_w = hd_crop_u8.shape[:2]
    hd_f = (hd_crop_u8[:, :, :3] if is_color else hd_crop_u8).astype(np.float32)
    if blur_sigma > 0.05:
        hd_f = cv2.GaussianBlur(hd_f, (0, 0), blur_sigma)
    ones_c = np.full((ch_h, ch_w), 255, dtype=np.uint8)
    ker3 = np.ones((3, 3), dtype=np.uint8)

    T_off = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_off_inv = np.array([[1.0, 0.0, -float(ox)], [0.0, 1.0, -float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_cur = H_seed @ T_off
    if abs(H_cur[2, 2]) < 1e-9 or not np.all(np.isfinite(H_cur)):
        return -1.0, None, 0.0, 0, 0.0, 0.0, 0.0
    H_cur /= float(H_cur[2, 2])

    ref_src = ref_img[:, :, :3] if is_color else (cv2.cvtColor(ref_img, cv2.COLOR_BGR2GRAY) if ref_img.ndim == 3 else ref_img)
    ref_f = ref_src.astype(np.float32, copy=False)
    ref_g = cv2.cvtColor(ref_src, cv2.COLOR_BGR2GRAY).astype(np.float32) if is_color else ref_f
    gx_r = cv2.Sobel(ref_f, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    gy_r = cv2.Sobel(ref_f, cv2.CV_32F, 0, 1, ksize=3) * 0.125

    ks_eff = max(9, int(round(ksize * rw / 640.0)) | 1)
    min_comp = max(30, int(round(35.0 * (rw / 640.0) ** 2)))
    bv = (0, 0, 0) if is_color else 0

    def _build_occ_mask(wh_c: np.ndarray, wv_c: np.ndarray):
        vm = mk_b & (wv_c > 127)
        n_scr = int(np.count_nonzero(vm))
        scr_vis = float(n_scr) / float(tot_m)
        if n_scr < min_px or scr_vis < 0.15:
            return None, 0.0, scr_vis
        vm_f = vm.astype(np.float32)
        if is_color:
            # Mediana (2.º mayor) entre B, G, R: tolera un canal atenuado por tinte (p. ej. R bajo en luz cian)
            # pero evita que un único canal coincida por azar con pliegues verticales de un telón cerrado.
            lcs = np.stack(
                [_masked_local_zncc(ref_f[:, :, ch], wh_c[:, :, ch], vm_f, ksize=ks_eff) for ch in range(3)],
                axis=0,
            )
            lc_b = np.sort(lcs, axis=0)[1]
        else:
            lc_b = _masked_local_zncc(ref_f, wh_c, vm_f, ksize=ks_eff)

        seed = (lc_b >= patch_thr) & vm
        nl, lab, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), connectivity=8)
        clean = np.zeros((rh, rw), dtype=np.uint8)
        for k in range(1, nl):
            if stats[k, cv2.CC_STAT_AREA] >= min_comp:
                clean[lab == k] = 255
        if int(cv2.countNonZero(clean)) < min_px:
            return None, 0.0, scr_vis
        # Mantener un anillo estricto de 1-2 px solo donde el parche siga correlacionado (>=0.38)
        ring = (cv2.dilate(clean, np.ones((5, 5), dtype=np.uint8)) > 0) & vm & (lc_b >= 0.38)
        occ = (clean > 0) | ring
        med_lc = float(np.median(lc_b[clean > 0]))
        return occ, med_lc, scr_vis

    def _eval_state(H_mat: np.ndarray, occ_m: np.ndarray):
        wh = cv2.warpPerspective(hd_f, H_mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
        wv = cv2.erode(
            cv2.warpPerspective(ones_c, H_mat, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
            ker3,
        )
        mb = occ_m & (wv > 127)
        nv = int(np.count_nonzero(mb))
        if nv < min_px:
            return None
        ch_cc = np.zeros(C, dtype=np.float64)
        errs = np.zeros((nv, C), dtype=np.float32)
        max_sd = 0.0
        for c in range(C):
            t = ref_f[mb, c] if is_color else ref_f[mb]
            w = wh[mb, c] if is_color else wh[mb]
            mt, mw = float(t.mean()), float(w.mean())
            td, wd = t - mt, w - mw
            vt = float(np.dot(td, td)) / nv
            vw = float(np.dot(wd, wd)) / nv
            max_sd = max(max_sd, float(np.sqrt(vw)))
            cov = float(np.dot(td, wd)) / nv
            if vt < 9.0 or vw < 4.0 or cov <= 0.0:
                continue
            ac = float(np.sqrt(vt / vw))
            if ac > 35.0:
                continue
            ch_cc[c] = max(0.0, cov / float(np.sqrt(vt * vw)))
            errs[:, c] = (ac * w + (mt - ac * mw)) - t
        cw = ch_cc * ch_cc
        if float(cw.sum()) < 1e-4:
            return None
        cw_n = cw / float(cw.sum())
        rmag = np.sqrt(np.sum((errs * errs) * cw_n[None, :].astype(np.float32), axis=1))
        med_r = float(np.median(rmag))
        mad = float(np.median(np.abs(rmag - med_r)))
        sig_r = max(5.0, 1.4826 * mad * 1.15, med_r * 0.90)
        u = rmag / (4.685 * sig_r)
        wt = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0).astype(np.float64)
        wsum = float(wt.sum())
        if wsum < min_px * 0.5:
            return None
        wn = wt / wsum
        ch_wcc = np.zeros(C, dtype=np.float64)
        for c in range(C):
            t6 = (ref_f[mb, c] if is_color else ref_f[mb]).astype(np.float64)
            w6 = (wh[mb, c] if is_color else wh[mb]).astype(np.float64)
            mt, mw = float(np.dot(wn, t6)), float(np.dot(wn, w6))
            td, wd = t6 - mt, w6 - mw
            vt = float(np.dot(wn, td * td))
            vw = float(np.dot(wn, wd * wd))
            cov = float(np.dot(wn, td * wd))
            if vt < 9.0 or vw < 4.0 or cov <= 0.0:
                continue
            ch_wcc[c] = max(0.0, cov / float(np.sqrt(vt * vw)))
        cww = ch_wcc * ch_wcc
        if float(cww.sum()) < 1e-4:
            return None
        cww_n = cww / float(cww.sum())
        wcc = float(np.sum(cww_n * ch_wcc))
        n_inl = int(np.count_nonzero(wt > 0.25))
        return wcc, mb, nv, n_inl, wt, wsum, cww_n, errs, max_sd

    best = (-1.0, None, 0.0, 0, 0.0, 0.0, 0.0)
    min_scale_px = max(900, int(round(900.0 * (rw / 640.0) ** 2)), int(0.16 * tot_m))

    for rnd in range(2):
        wh0 = cv2.warpPerspective(hd_f, H_cur, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bv)
        wv0 = cv2.erode(
            cv2.warpPerspective(ones_c, H_cur, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0),
            ker3,
        )
        occ_m, med_lc, scr_vis = _build_occ_mask(wh0, wv0)
        if occ_m is None:
            if rnd == 0:
                return -1.0, None, 0.0, 0, 0.0, 0.0, scr_vis
            break
        st = _eval_state(H_cur, occ_m)
        if st is None:
            break
        lam = 1e-2
        n_it = max(6, int(max_iter) - 2) if rnd == 0 else int(max_iter)
        for _ in range(n_it):
            wcc, mb, nv, n_inl, wt, wsum, cww_n, errs, max_sd = st
            ys, xs = np.where(mb)
            xs_f = xs.astype(np.float64)
            ys_f = ys.astype(np.float64)
            use_s = bool(
                allow_scale
                and n_inl >= min_scale_px
                and (float(np.ptp(xs_f)) >= rw * 0.22 or float(np.ptp(ys_f)) >= rh * 0.48)
            )
            dof = 3 if use_s else 2
            cx_v = float(np.dot(wt, xs_f) / wsum)
            cy_v = float(np.dot(wt, ys_f) / wsum)
            JTJ = np.zeros((dof, dof), dtype=np.float64)
            JTr = np.zeros(dof, dtype=np.float64)
            for c in range(C):
                cwc = float(cww_n[c])
                if cwc < 0.02:
                    continue
                jx = (gx_r[mb, c] if is_color else gx_r[mb]).astype(np.float64)
                jy = (gy_r[mb, c] if is_color else gy_r[mb]).astype(np.float64)
                sw = wt * cwc
                J = np.column_stack([jx, jy, jx * (xs_f - cx_v) + jy * (ys_f - cy_v)]) if use_s else np.column_stack([jx, jy])
                Jw = J * sw[:, None]
                JTJ += Jw.T @ J
                JTr += Jw.T @ errs[:, c].astype(np.float64)
            diag = np.maximum(np.diag(JTJ), 1e-3)
            try:
                dp = np.linalg.solve(JTJ + lam * np.diag(diag), JTr)
            except np.linalg.LinAlgError:
                break
            dx = float(np.clip(dp[0], -6.0, 6.0))
            dy = float(np.clip(dp[1], -6.0, 6.0))
            ds = float(np.clip(dp[2], -0.025, 0.025)) if use_s else 0.0
            sf = 1.0 + ds
            M_upd = np.array([[sf, 0.0, dx - ds * cx_v], [0.0, sf, dy - ds * cy_v], [0.0, 0.0, 1.0]], dtype=np.float64)
            H_try = M_upd @ H_cur
            if abs(H_try[2, 2]) < 1e-9 or not np.all(np.isfinite(H_try)):
                break
            H_try /= float(H_try[2, 2])
            st2 = _eval_state(H_try, occ_m)
            if st2 is not None and st2[0] >= wcc - 2e-5:
                H_cur, st = H_try, st2
                lam = max(1e-4, lam * 0.4)
                if abs(dx) < 0.004 and abs(dy) < 0.004 and abs(ds) < 1e-4:
                    break
            else:
                lam *= 5.0
                if lam > 1e3:
                    break
        wcc_f, _, _, n_inl_f, _, _, _, _, max_sd_f = st
        if n_inl_f >= min_px:
            best = (wcc_f, H_cur.copy(), float(n_inl_f) / float(tot_m), n_inl_f, med_lc, max_sd_f, scr_vis)

    if best[1] is None:
        return -1.0, None, 0.0, 0, 0.0, 0.0, best[6]
    H_out = best[1] @ T_off_inv
    if abs(H_out[2, 2]) < 1e-9 or not np.all(np.isfinite(H_out)):
        return -1.0, None, 0.0, 0, 0.0, 0.0, best[6]
    H_out /= float(H_out[2, 2])
    return float(best[0]), H_out, float(best[2]), int(best[3]), float(best[4]), float(best[5]), float(best[6])


def _eval_edge_zncc_w(
    hd_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mk_u8: np.ndarray,
    H_hd: Optional[np.ndarray],
    Sr: np.ndarray,
    cache: Optional[dict] = None,
) -> float:
    """Fast full-mask eroded Color-Gradient Edge-ZNCC (invariant to brightness/color shifts & shadows)."""
    if H_hd is None:
        return -1.0
    Hr = Sr @ H_hd
    if abs(float(Hr[2, 2])) < 1e-9 or not np.all(np.isfinite(Hr)):
        return -1.0
    Hr = Hr / float(Hr[2, 2])
    rh, rw = ref_bgr.shape[:2]
    if cache is not None and "re" in cache:
        re = cache["re"]
        ix = cache["ix"]
    else:
        me = cv2.erode(mk_u8, np.ones((3, 3), np.uint8), iterations=1)
        ix = me > 0
        if int(ix.sum()) < 60:
            ix = mk_u8 > 0
        re = color_grad_mag(ref_bgr)
        if cache is not None:
            cache["re"] = re
            cache["ix"] = ix
    if int(ix.sum()) < 40:
        return -1.0
    warped = cv2.warpPerspective(hd_bgr, Hr, (rw, rh), flags=cv2.INTER_LINEAR)
    return float(_zncc_1d(re[ix], color_grad_mag(warped)[ix]))


def _step_metrics_hd(H_a: np.ndarray, H_b: np.ndarray, piv_hd: Tuple[float, float]) -> Tuple[float, float, float]:
    """Returns (dp_px, dlog_s, dg_max) between two HD->Ref homographies around coach pivot."""
    try:
        Ha = H_a / float(H_a[2, 2])
        Hb = H_b / float(H_b[2, 2])
        dg = max(abs(float(Ha[2, 0] - Hb[2, 0])), abs(float(Ha[2, 1] - Hb[2, 1])))
        da = abs(float(np.linalg.det(Ha[:2, :2])))
        db = abs(float(np.linalg.det(Hb[:2, :2])))
        dls = 0.5 * abs(float(np.log(max(da, 1e-8) / max(db, 1e-8))))
        c_pt = np.array([float(piv_hd[0]), float(piv_hd[1]), 1.0], dtype=np.float64)
        qa = np.linalg.inv(Ha) @ c_pt
        qb = np.linalg.inv(Hb) @ c_pt
        if abs(qa[2]) < 1e-9 or abs(qb[2]) < 1e-9:
            return 999.0, 1.0, dg
        dp = float(np.hypot(qa[0] / qa[2] - qb[0] / qb[2], qa[1] / qa[2] - qb[1] / qb[2]))
        return dp, dls, dg
    except Exception:
        return 999.0, 1.0, 1.0


def _try_partial_occ_hd(
    hd_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask_u8: np.ndarray,
    H_seed_hd: np.ndarray,
    Sr: np.ndarray,
    Sr_inv: np.ndarray,
    W: int,
    Hh: int,
    adj_cc: float = 0.94,
    use_color: bool = True,
    blur_sigma: float = 1.0,
) -> Tuple[float, Optional[np.ndarray], float]:
    """
    Envuelve `gn_ic_align_partial_occ` en espacio HD con validación estricta anti-alucinación.
    Evalúa luminancia Y (clave bajo tintes teatrales/cian como AlwaysLookOn) y RGB si `use_color`.
    Exige `med_lc >= 0.72`, `std_hd >= 6.0`, `occ_frac >= 0.02`, `wcc >= thr` y paso suave vs `H_seed_hd`.
    """
    if float(adj_cc) < 0.78:
        return -1.0, None, 0.0
    H_r0 = Sr @ H_seed_hd
    if abs(H_r0[2, 2]) < 1e-9 or not np.all(np.isfinite(H_r0)):
        return -1.0, None, 0.0
    H_r0 /= float(H_r0[2, 2])

    rw = max(ref_bgr.shape[1], 1)
    tot_m = int(cv2.countNonZero((mask_u8 > 127).astype(np.uint8)))
    if tot_m < 80:
        return -1.0, None, 0.0
    min_px = max(65, int(round(65.0 * (rw / 640.0) ** 2)), int(0.018 * tot_m))

    hd_y = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2GRAY) if hd_bgr.ndim == 3 else hd_bgr
    ref_y = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY) if ref_bgr.ndim == 3 else ref_bgr
    wy, Hy, fy, ny, ly, sy, vy = gn_ic_align_partial_occ(
        hd_y, ref_y, mask_u8, H_r0, blur_sigma=blur_sigma, min_px=min_px,
    )
    w, Hr, ofr, npx, mlc, sdh, svis = wy, Hy, fy, ny, ly, sy, vy
    if use_color and hd_bgr.ndim == 3 and ref_bgr.ndim == 3 and (Hy is None or wy < 0.94):
        wc, Hc, fc, nc, lc, sc_s, vc = gn_ic_align_partial_occ(
            hd_bgr, ref_bgr, mask_u8, H_r0, blur_sigma=blur_sigma, min_px=min_px,
        )
        if Hc is not None and (Hr is None or wc >= wy + 0.015):
            w, Hr, ofr, npx, mlc, sdh, svis = wc, Hc, fc, nc, lc, sc_s, vc

    w_thr = float(max(0.78, min(0.86, float(adj_cc) - 0.10)))
    if Hr is None or npx < min_px or ofr < 0.02 or mlc < 0.69 or sdh < 6.0 or w < w_thr or svis < 0.55:
        return -1.0, None, svis

    H_hd = Sr_inv @ Hr
    if abs(H_hd[2, 2]) < 1e-9 or not np.all(np.isfinite(H_hd)):
        return -1.0, None, svis
    H_hd /= float(H_hd[2, 2])
    if not is_valid_homography(H_hd, W, Hh):
        return -1.0, None, svis

    sc_seed = float(np.sqrt(max(abs(float(np.linalg.det(H_seed_hd[:2, :2]))), 1e-8)))
    sc_cur = float(np.sqrt(max(abs(float(np.linalg.det(H_hd[:2, :2]))), 1e-8)))
    if abs(np.log(max(sc_cur, 1e-6) / max(sc_seed, 1e-6))) > 0.035:
        return -1.0, None, svis

    c_seed = homography_to_corners(H_seed_hd, W, Hh)
    c_cur = homography_to_corners(H_hd, W, Hh)
    dev_hd = float(np.max(np.linalg.norm(c_cur - c_seed, axis=1)))
    max_dev = 14.0 if ofr < 0.16 else 20.0
    if dev_hd > max_dev:
        return -1.0, None, svis

    return float(min(w, 0.96)), H_hd, float(svis)


def gn_ic_align_per_component(
    hd_img: np.ndarray,
    ref_img: np.ndarray,
    mask_u8: np.ndarray,
    H_init: np.ndarray,
    motion: str = "homography",
    max_iter: int = 20,
    eps: float = 0.004,
    blur_sigma: float = 1.0,
    roi_margin: int = 64,
    min_vis: float = 0.30,
    max_points: int = 12000,
) -> Tuple[float, Optional[np.ndarray], float]:
    """
    Variante multi-componente (por coach) de `gn_ic_align`: normaliza media y desviación
    estándar de forma independiente en cada componente conectado (bailarín) de `mask_u8`,
    ponderando cada coach por su contraste real en `hd_img`.
    Resuelve iluminación desigual / reflectores individuales (ej. 1 coach iluminado y 2 en
    sombra en dúos/tríos/cuartetos) manteniendo brazo de palanca en todo el encuadre.
    Solo aplica si hay >= 2 componentes válidos con diferencia clara de brillo (`>= 32`).
    """
    nl, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    comp_ids = [k for k in range(1, nl) if stats[k, cv2.CC_STAT_AREA] >= 250]
    if len(comp_ids) < 2:
        return -1.0, None, 0.0
    if len(comp_ids) > 6:
        comp_ids.sort(key=lambda k: stats[k, cv2.CC_STAT_AREA], reverse=True)
        comp_ids = comp_ids[:6]

    is_color = ref_img.ndim == 3 and ref_img.shape[2] > 1
    C = ref_img.shape[2] if is_color else 1
    ref_f = ref_img.astype(np.float32, copy=False)

    all_ys, all_xs = np.where(np.isin(labels, comp_ids))
    if len(all_xs) < 80:
        return -1.0, None, 0.0
    cx, cy = float(all_xs.mean()), float(all_xs.mean() * 0.0 + all_ys.mean())
    sc = float(max(np.std(all_xs), np.std(all_ys), 10.0))

    # Recolectar puntos por componente (con muestreo uniforme si el total supera max_points)
    stride = max(1, len(all_xs) // max(max_points, 1)) if max_points > 0 and len(all_xs) > max_points else 1
    xs_l, ys_l, cid_l = [], [], []
    for ci, k in enumerate(comp_ids):
        yk, xk = np.where(labels == k)
        if stride > 1 and len(xk) > 400:
            yk, xk = yk[::stride], xk[::stride]
        if len(xk) < 40:
            continue
        xs_l.append(xk)
        ys_l.append(yk)
        cid_l.append(np.full(len(xk), ci, dtype=np.int32))
    if len(xs_l) < 2:
        return -1.0, None, 0.0

    xs = np.concatenate(xs_l)
    ys = np.concatenate(ys_l)
    cids = np.concatenate(cid_l)
    uniq_c = sorted(set(int(v) for v in np.unique(cids)))
    comp_slices = [np.where(cids == ci)[0] for ci in uniq_c]

    hd_crop, ox, oy = _blur_hd_roi(hd_img, H_init, xs, ys, is_color=is_color, sigma=blur_sigma, margin=roi_margin)
    if hd_crop is None:
        return -1.0, None, 0.0
    ch_h, ch_w = hd_crop.shape[:2]

    def _remap(px: np.ndarray, py: np.ndarray, interp: int) -> np.ndarray:
        k = len(px)
        if k <= 32000:
            return cv2.remap(hd_crop, px.reshape(1, k), py.reshape(1, k), interpolation=interp, borderMode=cv2.BORDER_REPLICATE).reshape(k, C)
        cols = 1024
        rows = (k + cols - 1) // cols
        pad = rows * cols - k
        px_p = np.pad(px, (0, pad), mode="edge").reshape(rows, cols) if pad else px.reshape(rows, cols)
        py_p = np.pad(py, (0, pad), mode="edge").reshape(rows, cols) if pad else py.reshape(rows, cols)
        return cv2.remap(hd_crop, px_p, py_p, interpolation=interp, borderMode=cv2.BORDER_REPLICATE).reshape(rows * cols, C)[:k]

    u64 = ((xs - cx) / sc).astype(np.float64)
    v64 = ((ys - cy) / sc).astype(np.float64)
    N_inv = np.array([[sc, 0.0, cx], [0.0, sc, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    N_mat = np.array([[1.0 / sc, 0.0, -cx / sc], [0.0, 1.0 / sc, -cy / sc], [0.0, 0.0, 1.0]], dtype=np.float64)
    T_off = np.array([[1.0, 0.0, float(ox)], [0.0, 1.0, float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    try:
        H_crop_inv = np.linalg.inv(H_init.astype(np.float64) @ T_off)
    except np.linalg.LinAlgError:
        return -1.0, None, 0.0
    H_crop_inv /= float(H_crop_inv[2, 2])
    P = H_crop_inv @ N_inv

    # Comprobación temprana de iluminación desigual ANTES de calcular Sobel y Jacobianos
    dn0 = P[2, 0] * u64 + P[2, 1] * v64 + P[2, 2]
    if np.any(np.abs(dn0) < 1e-6):
        return -1.0, None, 0.0
    xh0 = ((P[0, 0] * u64 + P[0, 1] * v64 + P[0, 2]) / dn0).astype(np.float32)
    yh0 = ((P[1, 0] * u64 + P[1, 1] * v64 + P[1, 2]) / dn0).astype(np.float32)
    vis0 = float(((xh0 >= 1.0) & (xh0 < ch_w - 2.0) & (yh0 >= 1.0) & (yh0 < ch_h - 2.0)).mean())
    if vis0 < min_vis:
        return -1.0, None, vis0
    vals0 = _remap(xh0, yh0, cv2.INTER_LINEAR).astype(np.float32)
    m0_l = [float(vals0[sl_i].mean()) for sl_i in comp_slices]
    s0_l = [float(np.sqrt(np.mean((vals0[sl_i] - vals0[sl_i].mean(axis=0, keepdims=True)) ** 2, axis=0)).mean()) for sl_i in comp_slices]
    if (max(m0_l) - min(m0_l)) < 32.0 and (max(s0_l) / max(min(s0_l), 1.0)) < 1.8:
        return -1.0, None, vis0

    gx_all = cv2.Sobel(ref_f, cv2.CV_32F, 1, 0, ksize=3, scale=sc / 8.0)
    gy_all = cv2.Sobel(ref_f, cv2.CV_32F, 0, 1, ksize=3, scale=sc / 8.0)
    u = u64.astype(np.float32)
    v = v64.astype(np.float32)
    dof = _DOF_MAP.get(motion, 8)

    T_raw = ref_f[ys, xs] if is_color else ref_f[ys, xs][:, None]
    gx_raw = gx_all[ys, xs] if is_color else gx_all[ys, xs][:, None]
    gy_raw = gy_all[ys, xs] if is_color else gy_all[ys, xs][:, None]

    # Pre-normalizar plantilla y Jacobiano por componente
    comp_models = []
    for sl_idx in comp_slices:
        tr = T_raw[sl_idx]
        gxr = gx_raw[sl_idx]
        gyr = gy_raw[sl_idx]
        uu, vv = u[sl_idx], v[sl_idx]
        mk = len(sl_idx)
        Tm = tr - tr.mean(axis=0, keepdims=True)
        sd = np.sqrt(np.mean(Tm * Tm, axis=0, keepdims=True)) + np.float32(1e-6)
        cw = (sd.ravel() > 2.0).astype(np.float32)
        if cw.sum() == 0:
            continue
        cw /= cw.sum()
        sqcw = np.sqrt(cw)
        Tm = Tm / sd
        gxm = gxr / sd
        gym = gyr / sd
        J = np.empty((C, mk, dof), dtype=np.float32)
        for c in range(C):
            gxc, gyc = gxm[:, c], gym[:, c]
            Jc = J[c]
            if dof == 8:
                ug = uu * gxc + vv * gyc
                Jc[:, 0] = gxc * uu; Jc[:, 1] = gxc * vv; Jc[:, 2] = gxc
                Jc[:, 3] = gyc * uu; Jc[:, 4] = gyc * vv; Jc[:, 5] = gyc
                Jc[:, 6] = -uu * ug; Jc[:, 7] = -vv * ug
            elif dof == 6:
                Jc[:, 0] = gxc * uu; Jc[:, 1] = gxc * vv; Jc[:, 2] = gxc
                Jc[:, 3] = gyc * uu; Jc[:, 4] = gyc * vv; Jc[:, 5] = gyc
            elif dof == 4:
                Jc[:, 0] = gxc * uu + gyc * vv; Jc[:, 1] = -gxc * vv + gyc * uu
                Jc[:, 2] = gxc; Jc[:, 3] = gyc
            else:
                Jc[:, 0] = gxc * uu + gyc * vv; Jc[:, 1] = gxc; Jc[:, 2] = gyc
            Jc -= Jc.mean(axis=0, keepdims=True)
            Jc *= sqcw[c]
        Jf = J.reshape(C * mk, dof)
        Tw = (Tm * sqcw[None, :]).T.reshape(C * mk)
        JtJ_k = (Jf.T @ Jf).astype(np.float64) / float(max(mk, 1))
        comp_models.append((sl_idx, Tm, cw, sqcw, Jf, Tw, JtJ_k, float(mk)))

    if len(comp_models) < 2:
        return -1.0, None, 0.0

    def _sample(P_cur: np.ndarray, interp: int, check_spotlight: bool = False):
        dn = P_cur[2, 0] * u64 + P_cur[2, 1] * v64 + P_cur[2, 2]
        if np.any(np.abs(dn) < 1e-6):
            return None, -1.0, 0.0
        xh = ((P_cur[0, 0] * u64 + P_cur[0, 1] * v64 + P_cur[0, 2]) / dn).astype(np.float32)
        yh = ((P_cur[1, 0] * u64 + P_cur[1, 1] * v64 + P_cur[1, 2]) / dn).astype(np.float32)
        inb = (xh >= 1.0) & (xh < ch_w - 2.0) & (yh >= 1.0) & (yh < ch_h - 2.0)
        vis = float(inb.mean())
        if vis < min_vis:
            return None, -1.0, vis
        vals = _remap(xh, yh, interp).astype(np.float32)

        comp_means, comp_stds, comp_ccs, comp_ims = [], [], [], []
        for sl_idx, Tm, cw, _, _, _, _, _ in comp_models:
            vk = vals[sl_idx]
            mn = vk.mean(axis=0, keepdims=True)
            v0 = vk - mn
            sd = np.sqrt(np.mean(v0 * v0, axis=0, keepdims=True)) + np.float32(1e-6)
            im_k = v0 / sd
            cc_k = float(np.sum(np.mean(im_k * Tm, axis=0, dtype=np.float64) * cw))
            comp_means.append(float(mn.mean()))
            comp_stds.append(float(sd.mean()))
            comp_ccs.append(cc_k)
            comp_ims.append(im_k)

        if check_spotlight:
            # Solo continuar si realmente hay iluminación desigual (reflector / fade escalonado)
            mean_span = max(comp_means) - min(comp_means)
            std_ratio = max(comp_stds) / max(min(comp_stds), 1.0)
            if mean_span < 32.0 and std_ratio < 1.8:
                return None, -1.0, vis

        # Ponderar cada coach por su contraste real (mínimo 25% del máximo para preservar palanca 3D)
        max_sd = max(max(comp_stds), 1.0)
        ws = [max(0.25, sd_k / max_sd) for sd_k in comp_stds]
        # Para el puntaje ZNCC reportado, ponderar estrictamente por contraste observado `sd_k`
        sd_sum = sum(max(sd_k, 1e-3) for sd_k in comp_stds)
        cc_rep = float(sum(max(sd_k, 1e-3) * ck for sd_k, ck in zip(comp_stds, comp_ccs)) / sd_sum)
        return (comp_ims, ws, comp_ccs), cc_rep, vis

    is_cubic = False
    st, cc, vis = _sample(P, cv2.INTER_LINEAR, check_spotlight=True)
    if st is None:
        return -1.0, None, vis

    lam = 1e-3
    for it in range(max_iter):
        if (not is_cubic) and it == 3:
            st_c, cc_c, vis_c = _sample(P, cv2.INTER_CUBIC, check_spotlight=False)
            if st_c is not None:
                st, cc, vis = st_c, cc_c, vis_c
            is_cubic = True
        interp_use = cv2.INTER_CUBIC if is_cubic else cv2.INTER_LINEAR
        comp_ims, ws, _ = st
        JtJ = np.zeros((dof, dof), dtype=np.float64)
        rhs = np.zeros((dof,), dtype=np.float64)
        for (sl_idx, _, _, sqcw, Jf, Tw, JtJ_k, mk), im_k, wk in zip(comp_models, comp_ims, ws):
            Iw = (im_k * sqcw[None, :]).T.reshape(C * len(sl_idx))
            err = Iw - Tw
            JtJ += wk * JtJ_k
            rhs += (wk / max(mk, 1.0)) * (Jf.T @ err).astype(np.float64)
        db = np.maximum(np.diag(JtJ), 1e-4)
        try:
            dp = np.linalg.solve(JtJ + lam * np.diag(db), rhs)
        except np.linalg.LinAlgError:
            break

        step_px = float(np.max(np.abs(dp)) * sc)
        if dof == 8:
            dW = np.array([[1.0 + dp[0], dp[1], dp[2]], [dp[3], 1.0 + dp[4], dp[5]], [dp[6], dp[7], 1.0]], dtype=np.float64)
        elif dof == 6:
            dW = np.array([[1.0 + dp[0], dp[1], dp[2]], [dp[3], 1.0 + dp[4], dp[5]], [0.0, 0.0, 1.0]], dtype=np.float64)
        elif dof == 4:
            dW = np.array([[1.0 + dp[0], -dp[1], dp[2]], [dp[1], 1.0 + dp[0], dp[3]], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            dW = np.array([[1.0 + dp[0], 0.0, dp[1]], [0.0, 1.0 + dp[0], dp[2]], [0.0, 0.0, 1.0]], dtype=np.float64)
        try:
            P_new = P @ np.linalg.inv(dW)
        except np.linalg.LinAlgError:
            break
        P_new /= float(P_new[2, 2])
        st2, cc2, vis2 = _sample(P_new, interp_use, check_spotlight=False)
        if st2 is not None and cc2 >= cc - 1e-6:
            P, st, cc, vis = P_new, st2, cc2, vis2
            lam = max(1e-5, lam * 0.3)
            if is_cubic and step_px < eps:
                break
        else:
            if is_cubic and step_px < eps:
                break
            lam *= 10.0
            if lam > 1e4:
                break

    try:
        H_crop = np.linalg.inv(P @ N_mat)
    except np.linalg.LinAlgError:
        return -1.0, None, vis
    T_off_inv = np.array([[1.0, 0.0, -float(ox)], [0.0, 1.0, -float(oy)], [0.0, 0.0, 1.0]], dtype=np.float64)
    H_out = H_crop @ T_off_inv
    if abs(H_out[2, 2]) < 1e-9 or not np.all(np.isfinite(H_out)):
        return -1.0, None, vis
    H_out /= float(H_out[2, 2])
    return cc, H_out, vis


def _effective_blur_sigma(
    H_hd_to_ref: np.ndarray,
    piv_ref_w: Optional[Tuple[float, float]],
    fallback_sigma: float,
) -> float:
    """
    Calcula `sigma` Gaussiano anti-aliasing según cuántos píxeles HD reales cubren
    1 píxel de la referencia en el centroide del coach.
      - Escala 100% (1920->640): ratio=3.0 -> sigma=1.00 (igual que v1.4/v1.5).
      - Coach lejano (~42% en intro): ratio=1.26 -> sigma=0.13 (sin sobre-desenfocar).
      - Close-up (~150%): ratio=4.5 -> sigma=1.75 (mejor anti-aliasing).
    """
    try:
        Hn = H_hd_to_ref / float(H_hd_to_ref[2, 2])
        if piv_ref_w is not None:
            cx, cy = float(piv_ref_w[0]), float(piv_ref_w[1])
            q = np.linalg.inv(Hn) @ np.array([cx, cy, 1.0], dtype=np.float64)
            if abs(q[2]) < 1e-9:
                return fallback_sigma
            px, py = float(q[0] / q[2]), float(q[1] / q[2])
            dn = float(Hn[2, 0] * px + Hn[2, 1] * py + Hn[2, 2])
            if abs(dn) < 1e-6:
                return fallback_sigma
            # Jacobiano local de H_hd_to_ref en (px, py)
            j00 = (Hn[0, 0] - cx * Hn[2, 0]) / dn
            j01 = (Hn[0, 1] - cx * Hn[2, 1]) / dn
            j10 = (Hn[1, 0] - cy * Hn[2, 0]) / dn
            j11 = (Hn[1, 1] - cy * Hn[2, 1]) / dn
            det_j = abs(j00 * j11 - j01 * j10)
        else:
            det_j = abs(float(np.linalg.det(Hn[:2, :2])))
        if det_j < 1e-8 or not np.isfinite(det_j):
            return fallback_sigma
        px_ratio = 1.0 / float(np.sqrt(det_j))
        return float(np.clip(0.5 * (px_ratio - 1.0), 0.0, 2.5))
    except (np.linalg.LinAlgError, ValueError):
        return fallback_sigma


def _coarse_edge_init_hd(
    hd_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask_u8: np.ndarray,
) -> Optional[np.ndarray]:
    """
    Inicialización gruesa multi-escala por magnitud de gradiente (240px) cuando SIFT
    falla en el primer frame (ej. coaches muy pequeños/lejanos o recolorizados).
    Devuelve H en espacio completo `hd_bgr -> hd_bgr`.
    """
    hh, hw = hd_bgr.shape[:2]
    tw_s = 240
    th_s = max(68, int(round(tw_s * hh / max(hw, 1))))
    te = color_grad_mag(cv2.resize(hd_bgr, (tw_s, th_s), interpolation=cv2.INTER_AREA)).astype(np.float32)
    rs = cv2.resize(ref_bgr, (tw_s, th_s), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(mask_u8, (tw_s, th_s), interpolation=cv2.INTER_NEAREST)
    ms_d = cv2.dilate(ms, np.ones((5, 5), np.uint8))
    ys, xs = np.where(ms_d > 0)
    if len(xs) < 35:
        return None
    bx0, bx1 = max(0, int(xs.min()) - 1), min(tw_s, int(xs.max()) + 2)
    by0, by1 = max(0, int(ys.min()) - 1), min(th_s, int(ys.max()) + 2)
    tpl = (color_grad_mag(rs)[by0:by1, bx0:bx1] * (ms_d[by0:by1, bx0:bx1] > 0)).astype(np.float32)
    best = (-1.0, 1.0, (0, 0))
    for sv in np.arange(0.30, 1.26, 0.04):
        tw = max(8, int(round(tpl.shape[1] * sv)))
        th = max(8, int(round(tpl.shape[0] * sv)))
        if tw >= tw_s - 2 or th >= th_s - 2:
            continue
        res = cv2.matchTemplate(te, cv2.resize(tpl, (tw, th), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best[0]:
            best = (float(mv), float(sv), ml)
    mv, sv, (lx, ly) = best
    if mv < 0.16:
        return None
    inv_s = 1.0 / sv
    Hm = np.array([[inv_s, 0.0, bx0 - lx * inv_s], [0.0, inv_s, by0 - ly * inv_s], [0.0, 0.0, 1.0]], dtype=np.float64)
    Sn = scale_matrix_centered(hw, hh, tw_s, th_s)
    H_hd = np.linalg.inv(Sn) @ Hm @ Sn
    H_hd /= float(H_hd[2, 2])
    return H_hd if is_valid_homography(H_hd, hw, hh) else None


def estimate_sift_transform(
    sift,
    matcher,
    hd_bgr: np.ndarray,
    ref_bgr: np.ndarray,
    mask_u8: np.ndarray,
    motion: str = "homography",
    scale_w: int = 640,
    use_edges: bool = False,
) -> Optional[np.ndarray]:
    """
    Recuperación global SIFT + RANSAC devolviendo H en espacio completo de `hd_bgr`.
    Si `use_edges=True` opera sobre la magnitud de gradiente de color (`color_grad_mag_u8`)
    para tolerar thumbnails recolorizados, sin color grading o con inversión R↔B.
    """
    hh, hw = hd_bgr.shape[:2]
    scale_h = max(90, int(round(scale_w * hh / max(hw, 1))))

    hd_s = hd_bgr if (hw, hh) == (scale_w, scale_h) else cv2.resize(hd_bgr, (scale_w, scale_h), interpolation=cv2.INTER_AREA)
    interp_r = cv2.INTER_AREA if scale_w < ref_bgr.shape[1] else cv2.INTER_CUBIC
    ref_s = ref_bgr if (ref_bgr.shape[1], ref_bgr.shape[0]) == (scale_w, scale_h) else cv2.resize(ref_bgr, (scale_w, scale_h), interpolation=interp_r)
    ms = mask_u8 if (mask_u8.shape[1], mask_u8.shape[0]) == (scale_w, scale_h) else cv2.resize(mask_u8, (scale_w, scale_h), interpolation=cv2.INTER_NEAREST)

    if use_edges:
        fg = color_grad_mag_u8(hd_s)
        rg = color_grad_mag_u8(ref_s)
        k_d = max(5, int(round(5 * scale_w / 640.0)) | 1)
        ms = cv2.dilate(ms, np.ones((k_d, k_d), np.uint8))
        ratio_thr = 0.80
    else:
        fg = cv2.cvtColor(hd_s, cv2.COLOR_BGR2GRAY)
        rg = cv2.cvtColor(ref_s, cv2.COLOR_BGR2GRAY)
        ratio_thr = 0.78

    min_pts = 8 if motion == "homography" else (6 if motion == "affine" else 4)
    kp_r, des_r = sift.detectAndCompute(rg, ms)
    kp_f, des_f = sift.detectAndCompute(fg, None)
    if des_r is None or des_f is None or len(kp_r) < min_pts or len(kp_f) < min_pts:
        return None

    matches = matcher.knnMatch(des_r, des_f, k=2)
    good = [p[0] for p in matches if len(p) == 2 and p[0].distance < ratio_thr * p[1].distance]
    if len(good) < min_pts:
        return None

    pts_r = np.float32([kp_r[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_f = np.float32([kp_f[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    reproj = 4.0 * (scale_w / 640.0)

    if motion == "homography":
        Hm, inl = cv2.findHomography(pts_f, pts_r, cv2.RANSAC, reproj)
    elif motion == "affine":
        M, inl = cv2.estimateAffine2D(pts_f, pts_r, method=cv2.RANSAC, ransacReprojThreshold=reproj)
        Hm = np.vstack([M, [0.0, 0.0, 1.0]]) if M is not None else None
    elif motion == "similarity":
        M, inl = cv2.estimateAffinePartial2D(pts_f, pts_r, method=cv2.RANSAC, ransacReprojThreshold=reproj)
        Hm = np.vstack([M, [0.0, 0.0, 1.0]]) if M is not None else None
    else:  # pos_scale: estimar similitud y proyectar a rotación 0
        M, inl = cv2.estimateAffinePartial2D(pts_f, pts_r, method=cv2.RANSAC, ransacReprojThreshold=reproj)
        if M is not None and inl is not None and int(inl.sum()) >= min_pts:
            in_m = inl.ravel() > 0
            pf_i = pts_f.reshape(-1, 2)[in_m]
            pr_i = pts_r.reshape(-1, 2)[in_m]
            mf, mr = pf_i.mean(axis=0), pr_i.mean(axis=0)
            denom = float(np.sum((pf_i - mf) ** 2))
            s_est = float(np.sum((pf_i - mf) * (pr_i - mr)) / denom) if denom > 1e-6 else 1.0
            s_est = float(np.clip(s_est, 0.2, 5.0))
            t_est = mr - s_est * mf
            Hm = np.array([[s_est, 0.0, t_est[0]], [0.0, s_est, t_est[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            Hm = None

    if Hm is None or inl is None or int(inl.sum()) < min_pts:
        return None

    Sn = scale_matrix_centered(hw, hh, scale_w, scale_h)
    H_hd = np.linalg.inv(Sn) @ (Hm.astype(np.float64) / float(Hm[2, 2])) @ Sn
    H_hd /= float(H_hd[2, 2])
    return H_hd if is_valid_homography(H_hd, hw, hh) else None


def _homographies_to_transform_2d(Hs_list, width: int, height: int) -> np.ndarray:
    """Convierte homografías puramente 2D (HD->Ref) a arreglo (N, 3) [pos_x, pos_y, scale_pct]."""
    cx, cy = width / 2.0, height / 2.0
    src_ctr = np.float32([[cx, cy]]).reshape(-1, 1, 2)
    out = np.zeros((len(Hs_list), 3), dtype=np.float64)
    for i, H in enumerate(Hs_list):
        Hn = H / float(H[2, 2])
        px, py = cv2.perspectiveTransform(src_ctr, Hn).reshape(2)
        det = float(np.linalg.det(Hn[:2, :2]))
        sc = float(np.sqrt(max(abs(det), 1e-8))) * 100.0
        out[i] = (float(px), float(py), sc)
    return out


def refine_borderline_with_motion(
    result: TrackResult,
    motion: str,
    low_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]],
    use_color: bool = False,
    min_conf: float = 0.72,
    max_conf: float = 0.97,
    rob_cache: Optional[Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]]] = None,
) -> int:
    """
    Tras simplificar `stabilize_auto` de 8-DOF a un modelo más compacto (`pos_scale`,
    `similarity` o `affine`), re-refina en ese DOF exacto (con pulido robusto Tukey IRLS)
    los pocos frames dudosos (`low_cache`) o rescatados por IRLS (`rob_cache`, p. ej. intros/
    outros con iris o fade como Georgia f=4846..4867) (<0.5s, sin re-leer video).
    """
    if (not low_cache and not rob_cache) or motion == "homography" or result.num_frames == 0:
        return 0
    W, Hh = result.width, result.height
    cx_w, cy_w = W / 2.0, Hh / 2.0
    combined: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if low_cache:
        combined.update(low_cache)
    rob_keys = set(rob_cache.keys()) if rob_cache else set()
    if rob_cache:
        for k, v in rob_cache.items():
            combined.setdefault(k, v)

    # Ordenar cada tramo contiguo partiendo desde su borde limpio (hacia atrás en intros,
    # hacia adelante en outros) para propagar semillas limpias sin arrastrar deriva 8-DOF.
    all_keys = sorted(k for k in combined.keys() if 0 <= k < result.num_frames)
    ordered: list[int] = []
    pos = 0
    while pos < len(all_keys):
        end = pos
        while end + 1 < len(all_keys) and all_keys[end + 1] == all_keys[end] + 1:
            end += 1
        span = all_keys[pos : end + 1]
        a, b = span[0], span[-1]
        left_ok = a > 0 and (a - 1) not in combined and float(result.confidences[a - 1]) >= 0.85
        right_ok = b + 1 < result.num_frames and (b + 1) not in combined and float(result.confidences[b + 1]) >= 0.85
        if left_ok and not right_ok:
            ordered.extend(span)
        elif right_ok and not left_ok:
            ordered.extend(reversed(span))
        elif left_ok and right_ok:
            if float(result.confidences[a - 1]) >= float(result.confidences[b + 1]):
                ordered.extend(span)
            else:
                ordered.extend(reversed(span))
        else:
            ordered.extend(reversed(span))
        pos = end + 1

    updated = 0
    done_set: set[int] = set()
    for idx in ordered:
        is_rob = idx in rob_keys
        cur_c = float(result.confidences[idx])
        if not is_rob and (cur_c < min_conf or cur_c >= max_conf):
            continue
        if is_rob and cur_c < min_conf:
            continue
        buf, ref_w, mk_w = combined[idx]
        hd_bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if hd_bgr is None:
            continue
        rw, rh = ref_w.shape[1], ref_w.shape[0]
        Sr = scale_matrix_centered(W, Hh, rw, rh)
        Sr_inv = np.linalg.inv(Sr)
        blur_sigma = max(0.0, 0.5 * (W / float(max(rw, 1)) - 1.0))

        # Semilla: preferir vecino limpio ya resuelto en `motion` (evita heredar deriva 8-DOF)
        seed_i = idx
        left_clean = idx - 1 >= 0 and ((idx - 1) not in combined or (idx - 1) in done_set)
        right_clean = idx + 1 < result.num_frames and ((idx + 1) not in combined or (idx + 1) in done_set)
        if left_clean and float(result.confidences[idx - 1]) >= (0.80 if is_rob else cur_c + 0.03):
            seed_i = idx - 1
        elif right_clean and float(result.confidences[idx + 1]) >= (0.80 if is_rob else cur_c + 0.03):
            seed_i = idx + 1
        elif idx + 1 < result.num_frames and result.confidences[idx + 1] > cur_c + 0.03:
            seed_i = idx + 1
        elif idx - 1 >= 0 and result.confidences[idx - 1] > cur_c + 0.03:
            seed_i = idx - 1

        if result.kind == "transform_2d":
            px, py, sc_pct = result.raw_data[seed_i]
            s = max(0.05, float(sc_pct) / 100.0)
            H0 = np.array([[s, 0.0, px - s * cx_w], [0.0, s, py - s * cy_w], [0.0, 0.0, 1.0]], dtype=np.float64)
        else:
            piv = tuple(result.pivots[seed_i]) if result.pivots is not None else (cx_w, cy_w)
            H0 = project_homography_local(corners_to_homography(result.raw_data[seed_i], W, Hh), piv, motion)
            # En salidas/entradas rápidas (ej. ChasmonauteKids f=3063), extrapolar velocidad desde `seed_i ± 1`
            step_dir = idx - seed_i
            prev_i = seed_i - step_dir
            if abs(step_dir) == 1 and 0 <= prev_i < result.num_frames and float(result.confidences[prev_i]) >= 0.85:
                try:
                    H_s1 = corners_to_homography(result.raw_data[prev_i], W, Hh)
                    H_ex = (H0 @ np.linalg.inv(H_s1)) @ H0
                    H_ex /= float(H_ex[2, 2])
                    if is_valid_homography(H_ex, W, Hh):
                        H0 = project_homography_local(H_ex, piv, motion)
                except np.linalg.LinAlgError:
                    pass

        ref_in = ref_w if use_color else cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
        hd_in = hd_bgr if use_color else cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2GRAY)
        H_r0 = Sr @ H0
        H_r0 /= float(H_r0[2, 2])

        cw_c, ch_c = max(160, rw // 2), max(90, rh // 2)
        Sc = scale_matrix_centered(rw, rh, cw_c, ch_c)
        rc = cv2.resize(ref_in, (cw_c, ch_c), interpolation=cv2.INTER_AREA)
        mc = cv2.resize(mk_w, (cw_c, ch_c), interpolation=cv2.INTER_NEAREST)
        _, Hc, _ = gn_ic_align(
            hd_in, rc, mc, Sc @ H_r0, motion=motion,
            max_iter=12, eps=0.04, blur_sigma=max(0.6, blur_sigma * 1.5),
            roi_margin=96, max_points=6000, start_cubic=False,
        )
        H_st = (np.linalg.inv(Sc) @ Hc) if Hc is not None else H_r0
        cc, Hf, vis = gn_ic_align(
            hd_in, ref_in, mk_w, H_st, motion=motion,
            max_iter=24, eps=0.002, blur_sigma=blur_sigma,
            roi_margin=64, start_cubic=False,
        )
        if Hf is not None and 0.38 <= cc < 0.985:
            wcc, H_rob, vis_rob, inl = gn_ic_align_robust(
                hd_in, ref_in, mk_w, Hf, motion=motion,
                max_iter=14, eps=0.002, blur_sigma=blur_sigma,
                roi_margin=64, H_alt=H_r0,
            )
            min_wcc_b = 0.925 if cc < 0.70 else 0.88
            if H_rob is not None and wcc >= max(cc + 0.008, min_wcc_b):
                H_chk = Sr_inv @ H_rob
                H_chk /= float(H_chk[2, 2])
                if is_valid_homography(H_chk, W, Hh):
                    inl_conf = wcc * min(1.0, 0.30 + 0.85 * inl)
                    cc, Hf, vis = max(cc, inl_conf), H_rob, vis_rob
        if (Hf is None or cc < 0.72) and motion in ("pos_scale", "similarity"):
            piv_b = tuple(result.pivots[idx]) if result.pivots is not None else (cx_w, cy_w)
            dh_cc, dh_H, dh_vis = _try_dark_halo_hd(
                hd_bgr, ref_w, mk_w, H0, H0, Sr, Sr_inv, W, Hh,
                piv_hd=piv_b, motion=motion, heavy_smoke=True, blur_sigma=blur_sigma,
            )
            if dh_H is not None and dh_cc > (cc if Hf is not None else -1.0) + 0.02:
                cc, Hf, vis = dh_cc, Sr @ dh_H, dh_vis
                Hf /= float(Hf[2, 2])
        if Hf is None:
            continue
        H_hd = Sr_inv @ Hf
        H_hd /= float(H_hd[2, 2])
        if not is_valid_homography(H_hd, W, Hh):
            continue
        eff_cc = cc * min(1.0, vis / 0.55) if vis < 0.55 else cc
        if is_rob or eff_cc >= cur_c - 0.003:
            if eff_cc >= 0.40 or not is_rob:
                if result.kind == "transform_2d":
                    row = _homographies_to_transform_2d([H_hd], W, Hh)[0]
                    result.raw_data[idx] = row
                    result.data[idx] = row
                else:
                    c_pts = homography_to_corners(H_hd, W, Hh)
                    result.raw_data[idx] = c_pts
                    result.data[idx] = c_pts
            result.confidences[idx] = float(eff_cc if is_rob else max(cur_c, eff_cc))
            if result.visibilities is not None:
                result.visibilities[idx] = float(vis)
            if eff_cc >= 0.80:
                done_set.add(idx)
            updated += 1
    return updated


def refine_sequence_with_motion(
    cfg,
    result: TrackResult,
    motion: str,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> int:
    """
    Re-refina en una sola pasada secuencial rápida (hilo lector paralelo + inicio en caliente)
    todos los fotogramas activos en el modelo compacto detectado (`pos_scale`, `similarity` o
    `affine`) usando GN-IC + pulido robusto Tukey IRLS.
    Elimina la fuga de escala/posición y el serrucho heredados al proyectar algebraicamente
    homografías 8-DOF deformadas por capas lisas, sombras o halos de borde (ej. NaughtyGirl).
    """
    n = result.num_frames
    if n == 0 or motion == "homography":
        return 0

    meta_fin = probe_video(cfg.video_target)
    meta_ref = probe_video(cfg.video_ref)
    W, Hh = result.width, result.height
    fps_fin, fps_ref = meta_fin.fps, meta_ref.fps
    base_fin = int(round(cfg.start_target_sec * fps_fin)) + max(0, cfg.frame_start)
    base_ref = int(round((cfg.start_ref_sec + max(0, cfg.frame_start) / fps_fin) * fps_ref))

    ref_raw_w = meta_ref.width
    max_ref_w = max(480, int(round(W * float(np.clip(cfg.fine_res, 0.30, 1.0)))))
    work_rw = min(ref_raw_w, max_ref_w)
    work_rh = max(120, int(round(work_rw * Hh / max(W, 1))))
    erode_px = max(1, int(round(work_rw / 640.0)))
    blur_sigma = max(0.0, 0.5 * (W / float(max(work_rw, 1)) - 1.0))
    allow_color = bool(getattr(cfg, "color_zncc", True))
    inverted_mode = bool(getattr(cfg, "inverted_mask_track", False))

    def _valid_H(H_mat: Optional[np.ndarray], max_area_ratio: float = 20.0, min_area_ratio: float = 0.05) -> bool:
        return is_valid_homography(
            H_mat, W, Hh,
            max_area_ratio=max_area_ratio,
            min_area_ratio=min_area_ratio,
            check_inv=inverted_mode,
        )

    Sr = scale_matrix_centered(W, Hh, work_rw, work_rh)
    Sr_inv = np.linalg.inv(Sr)
    cw_c, ch_c = max(160, work_rw // 2), max(90, work_rh // 2)
    Sc = scale_matrix_centered(work_rw, work_rh, cw_c, ch_c)
    Sc_inv = np.linalg.inv(Sc)
    cx_w, cy_w = W / 2.0, Hh / 2.0

    confs_old = (
        np.asarray(result.confidences, dtype=np.float64)
        if result.confidences is not None
        else np.ones(n, dtype=np.float64)
    )
    vis_old = (
        np.asarray(result.visibilities, dtype=np.float64)
        if result.visibilities is not None
        else np.ones(n, dtype=np.float64)
    )
    auto_thr = compute_auto_conf_threshold(confs_old, vis_old, default=0.45)

    # Semillas limpias: mediana de 5F (interpolando huecos bajos) para no arrastrar picos 8-DOF
    from scipy.ndimage import median_filter

    seed_Hs = []
    if result.kind == "transform_2d":
        arr_s = np.asarray(result.raw_data, dtype=np.float64).copy()
        ok_m = confs_old >= max(0.45, auto_thr - 0.15)
        if int(ok_m.sum()) >= 3:
            xs_all = np.arange(n, dtype=np.float64)
            ok_i = np.where(ok_m)[0]
            for k in range(3):
                arr_s[:, k] = median_filter(np.interp(xs_all, ok_i, arr_s[ok_i, k]), size=5)
        for i in range(n):
            px, py, sp = float(arr_s[i, 0]), float(arr_s[i, 1]), max(5.0, float(arr_s[i, 2]))
            s = sp / 100.0
            seed_Hs.append(np.array([[s, 0.0, px - s * cx_w], [0.0, s, py - s * cy_w], [0.0, 0.0, 1.0]], dtype=np.float64))
    else:
        arr_c = np.asarray(result.raw_data, dtype=np.float64).copy()
        ok_m = confs_old >= max(0.45, auto_thr - 0.15)
        if int(ok_m.sum()) >= 3:
            xs_all = np.arange(n, dtype=np.float64)
            ok_i = np.where(ok_m)[0]
            for ci in range(4):
                for xy in range(2):
                    arr_c[:, ci, xy] = median_filter(np.interp(xs_all, ok_i, arr_c[ok_i, ci, xy]), size=5)
        for i in range(n):
            piv = tuple(result.pivots[i]) if result.pivots is not None else (cx_w, cy_w)
            seed_Hs.append(project_homography_local(corners_to_homography(arr_c[i], W, Hh), piv, motion))

    frame_q: "queue.Queue" = queue.Queue(maxsize=12)
    reader_stop = threading.Event()
    reader_err = []

    def _reader():
        cap_f = cv2.VideoCapture(cfg.video_target)
        cap_r = cv2.VideoCapture(cfg.video_ref)
        cap_m = cv2.VideoCapture(cfg.video_ext_mask) if (cfg.mask_mode == "external_alpha" and cfg.video_ext_mask) else None
        alpha_rd = None
        try:
            if cfg.mask_mode == "mov_alpha":
                try:
                    alpha_rd = FFmpegAlphaReader(
                        cfg.video_ref, meta_ref.width, meta_ref.height,
                        start_sec=base_ref / fps_ref, out_size=(work_rw, work_rh), threads=4,
                    )
                except Exception:
                    alpha_rd = None
            exact_seek_capture(cap_f, base_fin)
            if alpha_rd is None:
                exact_seek_capture(cap_r, base_ref)
            if cap_m is not None:
                exact_seek_capture(cap_m, base_ref)
            ref_rel = -1
            fr_r = al_r = mk_e = None
            for i in range(n):
                if reader_stop.is_set():
                    break
                ok_f, fr_f = cap_f.read()
                if not ok_f:
                    break
                tgt_r = int(round((i / fps_fin) * fps_ref))
                ok_r = True
                while ref_rel < tgt_r:
                    if alpha_rd is not None:
                        ok_r, fr_r, al_r = alpha_rd.read()
                    else:
                        ok_r, fr_r = cap_r.read()
                    if not ok_r:
                        break
                    if cap_m is not None:
                        _, mk_e = cap_m.read()
                    ref_rel += 1
                if not ok_r or fr_r is None:
                    break
                while not reader_stop.is_set():
                    try:
                        frame_q.put((i, fr_f, fr_r, al_r, mk_e), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            reader_err.append(e)
        finally:
            cap_f.release()
            cap_r.release()
            if cap_m is not None:
                cap_m.release()
            if alpha_rd is not None:
                alpha_rd.release()
            frame_q.put(None)

    def _fit_one(hd_bgr, ref_in, mk_u8, H_r0, H_alt_r):
        eff_sig = blur_sigma
        cc, Hf, vis = gn_ic_align(
            hd_bgr, ref_in, mk_u8, H_r0, motion=motion,
            max_iter=14, eps=0.003, blur_sigma=eff_sig,
            roi_margin=48, start_cubic=True,
        )
        if Hf is None or cc < 0.82:
            rc = cv2.resize(ref_in, (cw_c, ch_c), interpolation=cv2.INTER_AREA)
            mc = cv2.resize(mk_u8, (cw_c, ch_c), interpolation=cv2.INTER_NEAREST)
            _, Hc, _ = gn_ic_align(
                hd_bgr, rc, mc, Sc @ H_r0, motion=motion,
                max_iter=10, eps=0.04, blur_sigma=max(0.5, eff_sig * 1.5),
                roi_margin=80, max_points=6000, start_cubic=False,
            )
            H_st = (Sc_inv @ Hc) if Hc is not None else H_r0
            cc2, Hf2, vis2 = gn_ic_align(
                hd_bgr, ref_in, mk_u8, H_st, motion=motion,
                max_iter=16, eps=0.003, blur_sigma=eff_sig,
                roi_margin=64, start_cubic=False,
            )
            if Hf2 is not None and (Hf is None or cc2 > cc):
                cc, Hf, vis = cc2, Hf2, vis2
        if Hf is not None and 0.38 <= cc < 0.985:
            wcc, H_rob, vis_rob, inl = gn_ic_align_robust(
                hd_bgr, ref_in, mk_u8, Hf, motion=motion,
                max_iter=12, eps=0.003, blur_sigma=eff_sig,
                roi_margin=56, H_alt=H_alt_r,
            )
            min_wcc_r = 0.925 if cc < 0.70 else 0.88
            if H_rob is not None and wcc >= max(cc + 0.008, min_wcc_r):
                H_chk = Sr_inv @ H_rob
                H_chk /= float(H_chk[2, 2])
                if is_valid_homography(H_chk, W, Hh):
                    inl_conf = wcc * min(1.0, 0.30 + 0.85 * inl)
                    cc, Hf, vis = max(cc, inl_conf), H_rob, vis_rob
        return cc, Hf, vis

    hv_ref_s = confs_old[(confs_old >= 0.45) & (vis_old >= 0.65)]
    med_ref_s = float(np.median(hv_ref_s)) if len(hv_ref_s) >= 8 else 0.94
    dh_cap_s = (float(np.percentile(hv_ref_s, 75)) - 0.12) if len(hv_ref_s) >= 8 else float(auto_thr) + 0.01
    if med_ref_s >= 0.78:
        dh_trig_s = min(0.86, max(0.78, float(auto_thr) + 0.01, dh_cap_s))
    else:
        dh_trig_s = min(float(auto_thr) + 0.01, max(0.35, med_ref_s - 0.10))

    updated = 0
    rob_y_streak = 0
    rgb_streak = 0
    H_prev_r: Optional[np.ndarray] = None
    H_prev2_r: Optional[np.ndarray] = None
    t0 = time.perf_counter()
    th = threading.Thread(target=_reader, daemon=True)
    th.start()
    try:
        while True:
            if stop_check and stop_check():
                reader_stop.set()
                break
            item = frame_q.get()
            if item is None:
                break
            i, fr_fin, fr_ref, alpha_cur, mk_ext = item
            # Conservar sin degradar frames ultra-baja visibilidad (`vis < 0.30`) ya bloqueados
            if vis_old[i] < 0.30 and confs_old[i] > 0.0:
                H_prev_r = None
                H_prev2_r = None
                continue
            allow_tail_dark = (H_prev_r is not None and i > 0 and float(result.confidences[i - 1]) >= 0.70 and vis_old[i - 1] >= 0.70)
            if confs_old[i] < 0.40 and not allow_tail_dark:
                H_prev_r = None
                H_prev2_r = None
                continue
            hd_proc = apply_clahe_bgr(fr_fin) if cfg.use_clahe else fr_fin
            ref_w, mk_w = extract_rgb_and_mask(
                fr_ref,
                mask_mode=cfg.mask_mode,
                target_size=(work_rw, work_rh),
                external_mask_frame=mk_ext,
                alpha_channel=alpha_cur,
                black_threshold=cfg.black_threshold,
                alpha_threshold=220,
                erode_px=erode_px,
                flip_h=cfg.flip_ref_h,
                flip_v=cfg.flip_ref_v,
            )
            if cfg.use_clahe:
                ref_w = apply_clahe_bgr(ref_w)
            n_px = int(np.count_nonzero(mk_w))
            if n_px < 40 or (cfg.mask_mode in ("packed_2_3", "mov_alpha", "external_alpha") and n_px > int(0.85 * mk_w.size)):
                H_prev_r = None
                H_prev2_r = None
                continue

            if confs_old[i] < 0.40 and H_prev_r is not None:
                H_r0 = H_prev_r.copy()
                if H_prev2_r is not None:
                    try:
                        H_ex = (H_prev_r @ np.linalg.inv(H_prev2_r)) @ H_prev_r
                        H_ex /= float(H_ex[2, 2])
                        if is_valid_homography(Sr_inv @ H_ex, W, Hh):
                            H_r0 = H_ex
                    except np.linalg.LinAlgError:
                        pass
            else:
                H_r0 = Sr @ seed_Hs[i]
                H_r0 /= float(H_r0[2, 2])
            is_probe = (i % 60 == 0)

            if (not allow_color) or (rob_y_streak >= 5 and not is_probe and rgb_streak == 0):
                ref_y = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
                cc, Hf, vis = _fit_one(hd_proc, ref_y, mk_w, H_r0, H_prev_r)
                if allow_color and (Hf is None or cc < 0.90):
                    cc_c, Hf_c, vis_c = _fit_one(hd_proc, ref_w, mk_w, H_r0, H_prev_r)
                    if Hf_c is not None and (Hf is None or cc_c > cc + 0.02):
                        cc, Hf, vis = cc_c, Hf_c, vis_c
                        rgb_streak += 1
                        rob_y_streak = 0
            elif rgb_streak >= 5 and not is_probe:
                cc, Hf, vis = _fit_one(hd_proc, ref_w, mk_w, H_r0, H_prev_r)
                if Hf is None or cc < 0.85:
                    ref_y = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
                    cc_y, Hf_y, vis_y = _fit_one(hd_proc, ref_y, mk_w, H_r0, H_prev_r)
                    if Hf_y is not None and (Hf is None or cc_y >= cc + 0.025):
                        cc, Hf, vis = cc_y, Hf_y, vis_y
                        rob_y_streak += 1
                        rgb_streak = 0
            else:
                ref_y = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
                cc, Hf, vis = _fit_one(hd_proc, ref_y, mk_w, H_r0, H_prev_r)
                if Hf is not None and cc >= 0.975 and vis >= 0.85:
                    rob_y_streak += 1
                    rgb_streak = 0
                else:
                    cc_c, Hf_c, vis_c = _fit_one(hd_proc, ref_w, mk_w, H_r0, H_prev_r)
                    if Hf_c is not None and (Hf is None or cc_c > cc - 0.005):
                        cc, Hf, vis = cc_c, Hf_c, vis_c
                        rgb_streak += 1
                        rob_y_streak = 0
                    else:
                        rob_y_streak += 1
                        rgb_streak = 0

            used_dh = False
            if allow_color and (Hf is None or cc < dh_trig_s) and motion in ("pos_scale", "similarity"):
                H_sd_hd = Sr_inv @ H_r0
                H_sd_hd /= float(H_sd_hd[2, 2])
                H_rf_hd = (Sr_inv @ H_prev_r) if H_prev_r is not None else H_sd_hd
                H_rf_hd /= float(H_rf_hd[2, 2])
                piv_i = tuple(result.pivots[i]) if result.pivots is not None else (cx_w, cy_w)
                dh_cc, dh_H, dh_vis = _try_dark_halo_hd(
                    hd_proc, ref_w, mk_w, H_sd_hd, H_rf_hd, Sr, Sr_inv, W, Hh,
                    piv_hd=piv_i, motion=motion,
                    heavy_smoke=(confs_old[i] >= 0.68 or allow_tail_dark),
                    blur_sigma=blur_sigma,
                )
                req_gain = 0.04 if (Hf is not None and cc >= 0.76) else 0.02
                if dh_H is not None and dh_cc >= 0.70 and dh_cc > (cc if Hf is not None else -1.0) + req_gain:
                    cc, vis = dh_cc, dh_vis
                    Hf = Sr @ dh_H
                    Hf /= float(Hf[2, 2])
                    used_dh = True

            if (not used_dh) and med_ref_s >= 0.78 and (Hf is None or cc < dh_trig_s) and motion in ("pos_scale", "similarity", "affine"):
                H_sd_o = Sr_inv @ H_r0
                H_sd_o /= float(H_sd_o[2, 2])
                occ_cc, occ_H, occ_vis = _try_partial_occ_hd(
                    hd_proc, ref_w, mk_w, H_sd_o, Sr, Sr_inv, W, Hh,
                    adj_cc=med_ref_s,
                    use_color=allow_color, blur_sigma=blur_sigma,
                )
                req_go = 0.04 if (Hf is not None and cc >= 0.80) else 0.02
                if occ_H is not None and occ_cc > (cc if Hf is not None else -1.0) + req_go:
                    cc, vis = occ_cc, occ_vis
                    Hf = Sr @ occ_H
                    Hf /= float(Hf[2, 2])
                    used_dh = True

            kept = False
            if Hf is not None:
                H_hd = Sr_inv @ Hf
                H_hd /= float(H_hd[2, 2])
                if is_valid_homography(H_hd, W, Hh):
                    eff_cc = cc * min(1.0, vis / 0.55) if vis < 0.55 else cc
                    # No sobrescribir un frame oscuro limpio con un L2 degradado por halo
                    min_keep = (confs_old[i] - 0.04) if (confs_old[i] >= 0.70 and not used_dh) else (confs_old[i] - 0.12)
                    if used_dh and confs_old[i] < 0.40:
                        min_keep = 0.70
                    if eff_cc >= max(0.42, min_keep):
                        if result.kind == "transform_2d":
                            row = _homographies_to_transform_2d([H_hd], W, Hh)[0]
                            result.raw_data[i] = row
                            result.data[i] = row
                        else:
                            cp = homography_to_corners(H_hd, W, Hh)
                            result.raw_data[i] = cp
                            result.data[i] = cp
                        result.confidences[i] = float(eff_cc)
                        if result.visibilities is not None:
                            result.visibilities[i] = float(vis)
                        updated += 1
                        if eff_cc >= 0.70:
                            H_prev2_r = H_prev_r
                            H_prev_r = Hf
                        else:
                            H_prev2_r = None
                            H_prev_r = None
                        kept = True
            if not kept:
                if confs_old[i] >= 0.70:
                    # Conservar el bloqueo oscuro previo y propagar su semilla
                    H_keep = Sr @ seed_Hs[i]
                    H_keep /= float(H_keep[2, 2])
                    H_prev2_r = H_prev_r
                    H_prev_r = H_keep
                else:
                    H_prev2_r = None
                    H_prev_r = None

            if progress_cb and ((i + 1) % 300 == 0 or i == n - 1):
                dt = max(time.perf_counter() - t0, 1e-6)
                progress_cb(i + 1, n, f"Refining {motion} [{i + 1}/{n}] {(i + 1) / dt:.1f} fps...")
    finally:
        reader_stop.set()
        while not frame_q.empty():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=3.0)

    if reader_err:
        raise reader_err[0]
    if log_cb and updated > 0:
        dt_r = max(time.perf_counter() - t0, 1e-6)
        log_cb(f"Native re-refinement ({motion}): {updated}/{n} frames adjusted in {dt_r:.1f}s ({n / dt_r:.1f} fps).")
    return updated


def _try_silhouette_intro_hd(
    hd_bgr: np.ndarray,
    alp_w: np.ndarray,
    H_seed_hd: np.ndarray,
    H_ref_hd: np.ndarray,
    Sr: np.ndarray,
    Sr_inv: np.ndarray,
    W: int,
    Hh: int,
) -> Tuple[float, Optional[np.ndarray], float]:
    """
    Silhouette-based fallback for heavily defocused or flat-tinted intros/outros
    (e.g. StrongerBS f=0..419 where the coach is a blurry dark-purple silhouette entering
    from the top-left corner while the reference is a sharp cutout on black background).
    Aligns blurred foreground mask of `hd_bgr` directly to `alp_w` using `pos_scale`
    (or 2-DOF `translation` when border-clipped so scale cannot drift on partial limbs).
    """
    if alp_w is None or int(np.count_nonzero(alp_w > 64)) < 40:
        return -1.0, None, 0.0
    # Verify `hd_bgr` actually has a predominantly dark background (cutout / dark stage)
    small_hd = cv2.resize(hd_bgr, (160, 90), interpolation=cv2.INTER_AREA)
    mx_s = np.max(small_hd, axis=2) if small_hd.ndim == 3 else small_hd
    if float(np.percentile(mx_s, 35)) > 24.0:
        return -1.0, None, 0.0

    mx_hd = np.max(hd_bgr, axis=2) if hd_bgr.ndim == 3 else hd_bgr
    hd_sil = (mx_hd > 18).astype(np.uint8) * 255
    # Suppress burned-in top SMPTE/timecode strip if sparse (< 18% of top 8% rows)
    top_cut = max(4, int(round(hd_sil.shape[0] * 0.08)))
    if float(np.mean(hd_sil[:top_cut, :] > 0)) < 0.18:
        hd_sil[:top_cut, :] = 0

    rh, rw = alp_w.shape[:2]
    sw_c, sh_c = max(160, rw // 2), max(90, rh // 2)
    Sc = scale_matrix_centered(rw, rh, sw_c, sh_c)
    Sc_inv = np.linalg.inv(Sc)
    alp_c = cv2.resize(alp_w, (sw_c, sh_c), interpolation=cv2.INTER_AREA)
    ker_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    mk_c = cv2.dilate((alp_c > 20).astype(np.uint8) * 255, ker_dil)

    # Detect clipped outer borders of the silhouette so cut edges don't bias alignment
    clip_t = bool(np.any(alp_c[:3, :] > 30))
    clip_b = bool(np.any(alp_c[-3:, :] > 30))
    clip_l = bool(np.any(alp_c[:, :3] > 30))
    clip_r = bool(np.any(alp_c[:, -3:] > 30))
    if clip_t:
        mk_c[:6, :] = 0
    if clip_b:
        mk_c[-6:, :] = 0
    if clip_l:
        mk_c[:, :6] = 0
    if clip_r:
        mk_c[:, -6:] = 0
    if int(np.count_nonzero(mk_c)) < 60:
        return -1.0, None, 0.0

    # When silhouette is clipped by any border (e.g. legs peeking from corner), lock scale (2-DOF translation)
    mot_use = "translation" if (clip_t or clip_b or clip_l or clip_r) else "pos_scale"
    H_c0 = Sc @ (Sr @ H_seed_hd)
    if abs(H_c0[2, 2]) < 1e-9 or not np.all(np.isfinite(H_c0)):
        return -1.0, None, 0.0
    H_c0 /= float(H_c0[2, 2])

    sc_ref = float(np.sqrt(max(abs(float(np.linalg.det(H_ref_hd[:2, :2]))), 1e-8)))
    best_cc, best_H, best_vis = -1.0, None, 0.0
    for sig in (12.0, 5.0):
        cc_t, Ht, vt = gn_ic_align(
            hd_sil, alp_c, mk_c, H_c0,
            motion=mot_use, max_iter=24, eps=0.01, blur_sigma=sig,
            roi_margin=160, min_vis=0.20,
        )
        if Ht is None or cc_t <= best_cc:
            continue
        H_hd = Sr_inv @ (Sc_inv @ Ht)
        if abs(H_hd[2, 2]) < 1e-9 or not np.all(np.isfinite(H_hd)):
            continue
        H_hd /= float(H_hd[2, 2])
        if not is_valid_homography(H_hd, W, Hh, max_area_ratio=40.0, min_area_ratio=0.02):
            continue
        sc_cur = float(np.sqrt(max(abs(float(np.linalg.det(H_hd[:2, :2]))), 1e-8)))
        if abs(np.log(max(sc_cur, 1e-6) / max(sc_ref, 1e-6))) > 0.05:
            continue
        best_cc, best_H, best_vis = float(cc_t), H_hd, float(vt)
        if best_cc >= 0.93:
            break

    if best_H is None or best_cc < 0.72:
        return -1.0, None, best_vis
    return best_cc, best_H, best_vis


def run_gn_homography(
    cfg,
    motion: str = "homography",
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    preview_cb: Optional[Callable[[np.ndarray, int, float], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
    collect_probes: bool = False,
) -> TrackResult:
    """
    Rastreo y estabilización de alta precisión (`homography`, `affine`, `similarity`, `pos_scale`)
    con thumbnail o video de referencia.
    """
    def log(msg: str):
        if log_cb:
            log_cb(msg)

    meta_fin = probe_video(cfg.video_target)
    meta_ref = probe_video(cfg.video_ref)
    W, Hh = meta_fin.width, meta_fin.height
    fps_fin, fps_ref = meta_fin.fps, meta_ref.fps

    base_fin = int(round(cfg.start_target_sec * fps_fin)) + max(0, cfg.frame_start)
    base_ref = int(round((cfg.start_ref_sec + max(0, cfg.frame_start) / fps_fin) * fps_ref))

    rem_fin = max(0, meta_fin.frame_count - base_fin)
    rem_ref = int(round(max(0, meta_ref.frame_count - base_ref) * (fps_fin / max(fps_ref, 1e-6))))
    total = min(rem_fin, rem_ref) if rem_ref > 0 else rem_fin
    if cfg.frame_end >= 0:
        total = min(total, max(1, cfg.frame_end - max(0, cfg.frame_start) + 1))

    # Resolución nativa de la referencia (thumbnails 640x360 se evalúan sin reescalar hacia arriba)
    ref_raw_w = meta_ref.width
    max_ref_w = max(480, int(round(W * float(np.clip(cfg.fine_res, 0.30, 1.0)))))
    work_rw = min(ref_raw_w, max_ref_w)
    work_rh = max(120, int(round(work_rw * Hh / max(W, 1))))
    erode_px = max(1, int(round(work_rw / 640.0)))
    blur_sigma = max(0.0, 0.5 * (W / float(max(work_rw, 1)) - 1.0))
    allow_color = bool(getattr(cfg, "color_zncc", True))
    inverted_mode = bool(getattr(cfg, "inverted_mask_track", False))

    def _valid_H(H_mat: Optional[np.ndarray], max_area_ratio: float = 20.0, min_area_ratio: float = 0.05) -> bool:
        return is_valid_homography(
            H_mat, W, Hh,
            max_area_ratio=max_area_ratio,
            min_area_ratio=min_area_ratio,
            check_inv=inverted_mode,
        )

    Sr = scale_matrix_centered(W, Hh, work_rw, work_rh)
    Sr_inv = np.linalg.inv(Sr)
    cw_c, ch_c = max(160, work_rw // 2), max(90, work_rh // 2)
    Sc = scale_matrix_centered(work_rw, work_rh, cw_c, ch_c)
    Sc_inv = np.linalg.inv(Sc)

    sift = cv2.SIFT_create(nfeatures=1500)
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    lbl_map = {
        "homography": "Stabilize 3D (GN-IC)",
        "affine": "Stabilize Affine (GN-IC)",
        "similarity": "Stabilize Similarity (GN-IC)",
        "pos_scale": "Stabilize 2D (GN-IC Pos+Scale)",
    }
    mode_lbl = lbl_map.get(motion, "Stabilize 3D")
    ch_lbl = "Auto Y/RGB (4:2:0)" if allow_color else "Luminance Y"
    log(
        f"Mode {mode_lbl} | {total} frames ({W}x{Hh} @ {fps_fin:.2f} fps) | "
        f"Native ref {work_rw}x{work_rh} -> HD {W}x{Hh} | {ch_lbl} | σ={blur_sigma:.2f}"
    )

    # Hilo lector en paralelo para solapar decodificación VP8/H.264 con cálculo GN-IC
    frame_q: "queue.Queue" = queue.Queue(maxsize=12)
    reader_stop = threading.Event()
    reader_err = []

    def _reader():
        cap_f = cv2.VideoCapture(cfg.video_target)
        cap_r = cv2.VideoCapture(cfg.video_ref)
        cap_m = cv2.VideoCapture(cfg.video_ext_mask) if (cfg.mask_mode == "external_alpha" and cfg.video_ext_mask) else None
        alpha_rd = None
        try:
            if cfg.mask_mode == "mov_alpha":
                try:
                    alpha_rd = FFmpegAlphaReader(
                        cfg.video_ref, meta_ref.width, meta_ref.height,
                        start_sec=base_ref / fps_ref, out_size=(work_rw, work_rh), threads=4,
                    )
                except Exception as e:
                    log(f"FFmpeg alpha warning: {e}.")

            exact_seek_capture(cap_f, base_fin)
            if alpha_rd is None:
                exact_seek_capture(cap_r, base_ref)
            if cap_m is not None:
                exact_seek_capture(cap_m, base_ref)

            ref_rel = -1
            fr_r = None
            al_r = None
            mk_e = None
            for i in range(total):
                if reader_stop.is_set():
                    break
                ok_f, fr_f = cap_f.read()
                if not ok_f:
                    break
                tgt_r = int(round((i / fps_fin) * fps_ref))
                ok_r = True
                while ref_rel < tgt_r:
                    if alpha_rd is not None:
                        ok_r, fr_r, al_r = alpha_rd.read()
                    else:
                        ok_r, fr_r = cap_r.read()
                    if not ok_r:
                        break
                    if cap_m is not None:
                        _, mk_e = cap_m.read()
                    ref_rel += 1
                if not ok_r or fr_r is None:
                    break
                while not reader_stop.is_set():
                    try:
                        frame_q.put((i, fr_f, fr_r, al_r, mk_e), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            reader_err.append(e)
        finally:
            cap_f.release()
            cap_r.release()
            if cap_m is not None:
                cap_m.release()
            if alpha_rd is not None:
                alpha_rd.release()
            frame_q.put(None)

    # Histéresis bidireccional Y vs RGB:
    # - Mapas limpios (cc_Y >= 0.990): bloquea en Y (3x más rápido, sin sesgo 4:2:0).
    # - Mapas con tintes de luz (cc_RGB >= cc_Y - 0.025): bloquea en RGB (ej. DontStart).
    # - Mapas recolorizados / R↔B invertido (cc_Y >= cc_RGB + 0.025): bloquea en Y (ej. Malibu).
    y_win_streak = 0
    rgb_win_streak = 0
    last_y_margin = 0.0
    y_rgb_margins: list[float] = []
    y_frames = 0
    rgb_frames = 0
    spotlight_frames = 0
    robust_frames = 0
    precision_frames = 0
    dark_halo_frames = 0
    low_vis_frames = 0
    partial_occ_frames = 0
    silhouette_frames = 0
    sync_slips = 0
    alpha_glitches = 0
    run_med_cc = 0.95
    good_ccs = []

    def _refine_single_space(
        hd_bgr: np.ndarray,
        ref_in: np.ndarray,
        mk_u8: np.ndarray,
        H_hd0: np.ndarray,
        wide_margin: int,
        skip_coarse: bool,
        piv_ref_w: Optional[Tuple[float, float]] = None,
        allow_ps_restart: bool = True,
        prev_cc: float = 0.0,
        mot_override: Optional[str] = None,
        ref_bgr_edge: Optional[np.ndarray] = None,
    ):
        nonlocal spotlight_frames, robust_frames
        mot = mot_override or motion
        H_r0 = Sr @ H_hd0
        H_r0 /= float(H_r0[2, 2])
        eff_sigma = _effective_blur_sigma(H_r0, piv_ref_w, blur_sigma)
        coarse_sigma = max(0.45, eff_sigma * 1.5) if eff_sigma > 0.15 else 0.5
        edge_ref_use = ref_bgr_edge if ref_bgr_edge is not None else ref_in
        is_recol_map = (allow_color and y_win_streak >= 5 and last_y_margin >= 0.10)

        def _try_robust(cc_cur: float, Hf_cur: Optional[np.ndarray], vis_cur: float, sig_cur: float, margin_cur: int):
            nonlocal robust_frames
            if Hf_cur is None or not (0.38 <= cc_cur < 0.985):
                return cc_cur, Hf_cur, vis_cur
            wcc, H_rob, vis_rob, inl = gn_ic_align_robust(
                hd_bgr, ref_in, mk_u8, Hf_cur, motion=mot,
                max_iter=14, eps=0.004, blur_sigma=sig_cur,
                roi_margin=margin_cur, H_alt=H_r0,
            )
            min_wcc = 0.925 if cc_cur < 0.70 else 0.88
            if H_rob is not None and wcc >= max(cc_cur + 0.008, min_wcc):
                H_chk = Sr_inv @ H_rob
                H_chk /= float(H_chk[2, 2])
                dg_seed = (
                    max(abs(float(H_chk[2, 0] - H_hd0[2, 0])), abs(float(H_chk[2, 1] - H_hd0[2, 1])))
                    if mot == "homography"
                    else 0.0
                )
                if dg_seed <= 1.8e-4 and _valid_H(H_chk):
                    # Anti-drift check on BOTH Y and RGB: verify full-mask Edge-ZNCC whenever IRLS shifts
                    # corners > 6px on a decent lock, OR whenever on a recolored map with already-good lock
                    # (prevents IRLS from discarding recolored clothing patches and causing ±20px g ping-pong).
                    if cc_cur >= 0.65:
                        H_cur_hd = Sr_inv @ Hf_cur
                        H_cur_hd /= float(H_cur_hd[2, 2])
                        c_a = homography_to_corners(H_cur_hd, W, Hh)
                        c_b = homography_to_corners(H_chk, W, Hh)
                        moved_px = float(np.max(np.linalg.norm(c_a - c_b, axis=1)))
                        if moved_px > 6.0 or (is_recol_map and cc_cur >= 0.78):
                            ec_tmp: dict = {}
                            ez_old = _eval_edge_zncc_w(hd_bgr, edge_ref_use, mk_u8, H_cur_hd, Sr, ec_tmp)
                            ez_new = _eval_edge_zncc_w(hd_bgr, edge_ref_use, mk_u8, H_chk, Sr, ec_tmp)
                            if is_recol_map and cc_cur >= 0.78:
                                if ez_new < ez_old + 0.005:
                                    return cc_cur, Hf_cur, vis_cur
                            elif ez_old >= 0.40 and ez_new < ez_old - 0.020:
                                return cc_cur, Hf_cur, vis_cur
                    inl_conf = wcc * min(1.0, 0.30 + 0.85 * inl)
                    robust_frames += 1
                    return max(cc_cur, inl_conf), H_rob, vis_rob
            return cc_cur, Hf_cur, vis_cur

        if skip_coarse:
            cc, Hf, vis = gn_ic_align(
                hd_bgr, ref_in, mk_u8, H_r0, motion=mot,
                max_iter=16, eps=0.004, blur_sigma=eff_sigma,
                roi_margin=max(48, wide_margin // 2), start_cubic=True,
            )
            skip_floor = max(0.90, prev_cc - 0.015) if prev_cc >= 0.90 else 0.90
            if Hf is not None and cc >= skip_floor:
                cc, Hf, vis = _try_robust(cc, Hf, vis, eff_sigma, max(56, wide_margin // 2))
                H_hd = Sr_inv @ Hf
                H_hd /= float(H_hd[2, 2])
                if _valid_H(H_hd):
                    eff = cc * min(1.0, vis / 0.55) if vis < 0.55 else cc
                    return eff, H_hd, vis

        rc = cv2.resize(ref_in, (cw_c, ch_c), interpolation=cv2.INTER_AREA)
        mc = cv2.resize(mk_u8, (cw_c, ch_c), interpolation=cv2.INTER_NEAREST)
        _, Hc, _ = gn_ic_align(
            hd_bgr, rc, mc, Sc @ H_r0, motion=mot,
            max_iter=12, eps=0.05, blur_sigma=coarse_sigma,
            roi_margin=wide_margin, max_points=6000, start_cubic=False,
        )
        H_st = (Sc_inv @ Hc) if Hc is not None else H_r0
        eff_sigma_f = _effective_blur_sigma(H_st, piv_ref_w, eff_sigma)
        cc, Hf, vis = gn_ic_align(
            hd_bgr, ref_in, mk_u8, H_st, motion=mot,
            max_iter=20, eps=0.004, blur_sigma=eff_sigma_f,
            roi_margin=max(48, wide_margin // 2), start_cubic=False,
        )

        # Iluminación desigual / reflector individual (ej. 1 coach iluminado y 2 en sombra):
        # normaliza ZNCC por componente conectado (coste cero en frames normales >= 0.90).
        if (Hf is None or cc < 0.90):
            H_pc_seed = H_r0 if (Hf is None or cc < 0.55) else Hf
            cc_pc, Hf_pc, vis_pc = gn_ic_align_per_component(
                hd_bgr, ref_in, mk_u8, H_pc_seed, motion=mot,
                max_iter=20, eps=0.004, blur_sigma=eff_sigma_f,
                roi_margin=max(56, wide_margin),
            )
            if Hf_pc is not None and (Hf is None or cc_pc > cc + 0.06):
                cc, Hf, vis = cc_pc, Hf_pc, vis_pc
                spotlight_frames += 1

        # Pulido robusto IRLS (Tukey biweight) ante efectos en primer plano, sombras parciales
        # o halos de borde (coste cero en frames limpios >= 0.985 y totalmente ocluidos < 0.38).
        cc, Hf, vis = _try_robust(cc, Hf, vis, eff_sigma_f, max(64, wide_margin))

        # En saltos rápidos (ej. zoom brusco -15% en 1 frame con coach pequeño), 8-DOF/6-DOF
        # puede desviarse hacia perspectiva/sesgo en la pasada gruesa. Reiniciar desde `pos_scale`
        # proyectado evita mínimos locales; se omite si el tramo ya está bloqueado y estable
        # (`cc >= 0.92` sin caída brusca vs el frame previo, p. ej. versos en luz negra UV).
        ps_check_thr = min(0.975, max(0.76, run_med_cc - 0.02))
        steady_floor = min(0.92, max(0.75, run_med_cc - 0.03)) if len(good_ccs) >= 20 else 0.92
        proj_drift = False
        if Hf is not None and cc < run_med_cc - 0.02 and mot in ("homography", "affine"):
            try:
                H_chk = Sr_inv @ Hf
                H_chk /= float(H_chk[2, 2])
                g_mag = max(abs(float(H_chk[2, 0])), abs(float(H_chk[2, 1])))
                d_cur = abs(float(np.linalg.det(Hf[:2, :2])))
                d_ref = max(abs(float(np.linalg.det(H_r0[:2, :2]))), 1e-8)
                proj_drift = (g_mag > 2.0e-4) or (abs(d_cur / d_ref - 1.0) > 0.08)
            except Exception:
                proj_drift = False
        steady_high = (
            Hf is not None
            and (not proj_drift)
            and cc >= steady_floor
            and prev_cc >= steady_floor
            and (prev_cc - cc) < 0.025
        )
        if allow_ps_restart and (not steady_high) and mot in ("homography", "affine") and piv_ref_w is not None and (Hf is None or cc < ps_check_thr):
            H_ps0 = project_homography_local(H_r0, piv_ref_w, "pos_scale")
            _, Hc_ps, _ = gn_ic_align(
                hd_bgr, rc, mc, Sc @ H_ps0, motion="pos_scale",
                max_iter=12, eps=0.04, blur_sigma=coarse_sigma,
                roi_margin=wide_margin + 24, max_points=6000, start_cubic=False,
            )
            H_ps_st = (Sc_inv @ Hc_ps) if Hc_ps is not None else H_ps0
            sig_ps = _effective_blur_sigma(H_ps_st, piv_ref_w, eff_sigma)
            _, Hf_ps, _ = gn_ic_align(
                hd_bgr, ref_in, mk_u8, H_ps_st, motion="pos_scale",
                max_iter=10, eps=0.02, blur_sigma=sig_ps,
                roi_margin=max(48, wide_margin // 2), start_cubic=False,
            )
            if Hf_ps is not None:
                cc2, Hf2, vis2 = gn_ic_align(
                    hd_bgr, ref_in, mk_u8, Hf_ps, motion=mot,
                    max_iter=18, eps=0.004, blur_sigma=sig_ps,
                    roi_margin=max(48, wide_margin // 2), start_cubic=True,
                )
                if Hf2 is not None and (Hf is None or cc2 > cc + 0.001):
                    cc, Hf, vis = cc2, Hf2, vis2
                    cc, Hf, vis = _try_robust(cc, Hf, vis, sig_ps, max(64, wide_margin))

        # Anti-divergence guard for 8-DOF homography on narrow/tricky solo frames (e.g. StrongerBS f=4000,
        # NuevaYolALT f=3000): if 8-DOF went invalid or spiked |g| > 2.4e-4 with degraded ZNCC, test 4-DOF similarity.
        H_hd = None
        if Hf is not None:
            H_tmp = Sr_inv @ Hf
            if abs(float(H_tmp[2, 2])) > 1e-9 and np.all(np.isfinite(H_tmp)):
                H_tmp /= float(H_tmp[2, 2])
                if _valid_H(H_tmp):
                    H_hd = H_tmp
        if mot == "homography" and piv_ref_w is not None:
            bad_g = False
            if H_hd is None:
                bad_g = True
            else:
                g_m = float(np.hypot(H_hd[2, 0], H_hd[2, 1]))
                if g_m > 2.4e-4 and cc < max(0.92, run_med_cc - 0.02):
                    bad_g = True
            if bad_g:
                H_sim0 = project_homography_local(H_r0, piv_ref_w, "similarity")
                cc_s, Hf_s, vis_s = gn_ic_align(
                    hd_bgr, ref_in, mk_u8, H_sim0, motion="similarity",
                    max_iter=20, eps=0.004, blur_sigma=eff_sigma,
                    roi_margin=max(64, wide_margin), start_cubic=False,
                )
                if Hf_s is not None:
                    H_s_hd = Sr_inv @ Hf_s
                    if abs(float(H_s_hd[2, 2])) > 1e-9 and np.all(np.isfinite(H_s_hd)):
                        H_s_hd /= float(H_s_hd[2, 2])
                        if _valid_H(H_s_hd) and (H_hd is None or cc_s >= cc - 0.005):
                            cc, H_hd, vis = cc_s, H_s_hd, vis_s

        if H_hd is None:
            return -1.0, None, vis
        eff_cc = cc * min(1.0, vis / 0.55) if vis < 0.55 else cc
        return eff_cc, H_hd, vis

    def _refine_pair(
        hd_bgr: np.ndarray,
        ref_bgr: np.ndarray,
        mk_u8: np.ndarray,
        H_hd0: np.ndarray,
        wide_margin: int = 80,
        skip_coarse: bool = False,
        frame_idx: int = 0,
        piv_ref_w: Optional[Tuple[float, float]] = None,
        allow_ps_restart: bool = True,
        prev_cc: float = 0.0,
        force_both: bool = False,
        mot_override: Optional[str] = None,
    ):
        nonlocal y_win_streak, rgb_win_streak, last_y_margin, y_frames, rgb_frames
        if not allow_color:
            ref_y = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
            y_frames += 1
            return _refine_single_space(hd_bgr, ref_y, mk_u8, H_hd0, wide_margin, skip_coarse, piv_ref_w, allow_ps_restart, prev_cc, mot_override=mot_override, ref_bgr_edge=ref_bgr)

        is_probe = (frame_idx % 60 == 0) or force_both
        # Vía rápida RGB para mapas con tintes de color (ej. DontStart) y versos UV:
        # aprovecha `skip_coarse` cuando el rastreo es estable (>=0.945) con respaldo grueso si cae.
        if rgb_win_streak >= 5 and not is_probe:
            rgb_frames += 1
            cc_r, H_r, vis_r = _refine_single_space(hd_bgr, ref_bgr, mk_u8, H_hd0, wide_margin, skip_coarse, piv_ref_w, allow_ps_restart, prev_cc, mot_override=mot_override, ref_bgr_edge=ref_bgr)
            if skip_coarse and (H_r is None or cc_r < max(0.94, prev_cc - 0.015)):
                cc_r2, H_r2, vis_r2 = _refine_single_space(hd_bgr, ref_bgr, mk_u8, H_hd0, wide_margin + 20, False, piv_ref_w, allow_ps_restart, prev_cc, mot_override=mot_override, ref_bgr_edge=ref_bgr)
                if H_r2 is not None and cc_r2 > cc_r:
                    cc_r, H_r, vis_r = cc_r2, H_r2, vis_r2
            return cc_r, H_r, vis_r

        was_clean_y = (y_win_streak >= 5 and last_y_margin < 0.04)
        ref_y = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2GRAY)
        cc_y, H_y, vis_y = _refine_single_space(hd_bgr, ref_y, mk_u8, H_hd0, wide_margin, skip_coarse, piv_ref_w, allow_ps_restart, prev_cc, mot_override=mot_override, ref_bgr_edge=ref_bgr)

        # Si veníamos en racha limpia Y (>=0.985) y saltamos la pasada gruesa, reintentar Y con gruesa
        # antes de caer a RGB (preserva sacudidas rápidas 12.5 Hz como Joone).
        if skip_coarse and was_clean_y and (H_y is None or cc_y < 0.985):
            cc_y2, H_y2, vis_y2 = _refine_single_space(hd_bgr, ref_y, mk_u8, H_hd0, wide_margin + 20, False, piv_ref_w, allow_ps_restart, prev_cc, mot_override=mot_override, ref_bgr_edge=ref_bgr)
            if H_y2 is not None and cc_y2 > cc_y:
                cc_y, H_y, vis_y = cc_y2, H_y2, vis_y2

        # 1) Match casi perfecto en luminancia pura: sin sesgo 4:2:0 y 3x más rápido
        if (not force_both) and H_y is not None and cc_y >= 0.985 and vis_y >= 0.85:
            y_win_streak += 1
            rgb_win_streak = 0
            y_frames += 1
            return cc_y, H_y, vis_y

        # 2) Vía rápida Y para thumbnails recolorizados / R↔B invertido (donde Y aplasta a RGB)
        if y_win_streak >= 5 and last_y_margin >= 0.04 and not is_probe:
            y_floor = max(0.50, run_med_cc - 0.14)
            if H_y is not None and cc_y >= y_floor:
                y_win_streak += 1
                y_frames += 1
                return cc_y, H_y, vis_y

        # 3) Probar RGB y elegir el ganador real (RGB gana en empate técnico por tintes de luz)
        cc_rgb, H_rgb, vis_rgb = _refine_single_space(hd_bgr, ref_bgr, mk_u8, H_hd0, wide_margin, skip_coarse, piv_ref_w, allow_ps_restart, prev_cc, mot_override=mot_override, ref_bgr_edge=ref_bgr)
        if skip_coarse and (H_rgb is None or cc_rgb < max(0.94, prev_cc - 0.015)):
            cc_rgb2, H_rgb2, vis_rgb2 = _refine_single_space(hd_bgr, ref_bgr, mk_u8, H_hd0, wide_margin + 20, False, piv_ref_w, allow_ps_restart, prev_cc, mot_override=mot_override, ref_bgr_edge=ref_bgr)
            if H_rgb2 is not None and cc_rgb2 > cc_rgb:
                cc_rgb, H_rgb, vis_rgb = cc_rgb2, H_rgb2, vis_rgb2
        if H_y is not None and H_rgb is not None:
            last_y_margin = float(cc_y - cc_rgb)
            if max(cc_y, cc_rgb) >= 0.55:
                y_rgb_margins.append(last_y_margin)
            if force_both:
                # Arbitrate Y vs RGB via full-mask Edge-ZNCC in precision mode
                ec_p: dict = {}
                ez_y = _eval_edge_zncc_w(hd_bgr, ref_bgr, mk_u8, H_y, Sr, ec_p)
                ez_r = _eval_edge_zncc_w(hd_bgr, ref_bgr, mk_u8, H_rgb, Sr, ec_p)
                if ez_r > ez_y + 0.02:
                    rgb_win_streak += 1
                    y_win_streak = 0
                    rgb_frames += 1
                    return cc_rgb, H_rgb, vis_rgb
                if ez_y > ez_r + 0.02:
                    y_win_streak += 1
                    rgb_win_streak = 0
                    y_frames += 1
                    return cc_y, H_y, vis_y
        if H_y is not None and (H_rgb is None or cc_y >= cc_rgb + 0.025):
            y_win_streak += 1
            rgb_win_streak = 0
            y_frames += 1
            return cc_y, H_y, vis_y

        rgb_win_streak += 1
        y_win_streak = 0
        rgb_frames += 1
        return cc_rgb, H_rgb, vis_rgb

    Hs_list = []
    conf_list = []
    vis_list = []
    piv_list = []
    low_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    low_alpha_cache: Dict[int, np.ndarray] = {}
    rob_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    probe_collector = PeakProbeCollector(min_gap=12) if collect_probes else None

    H_prev: Optional[np.ndarray] = None
    H_prev2: Optional[np.ndarray] = None
    prev_lv_locked = False
    prev_occ_locked = False
    prev_dh_locked = False
    precision_cooldown = 0
    sift_calls = 0
    sift_edge_hits = 0
    sift_skipped = 0
    sift_fail_streak = 0
    last_sift_mean = -999.0
    last_sift_std = -999.0
    slip_df = 0
    slip_dip_streak = 0
    last_slip_check_i = -100
    t0 = time.perf_counter()

    th = threading.Thread(target=_reader, daemon=True)
    th.start()

    raw_ring: Dict[int, tuple] = {}
    proc_ring: Dict[int, tuple] = {}
    q_eof = False
    max_fetched = -1

    def _ensure_fetched(upto_idx: int):
        nonlocal q_eof, max_fetched
        while (not q_eof) and max_fetched < upto_idx:
            it = frame_q.get()
            if it is None:
                q_eof = True
                break
            idx_f, fr_f, fr_r, al_r, mk_e = it
            raw_ring[idx_f] = (fr_f, fr_r, al_r, mk_e)
            max_fetched = idx_f

    def _get_proc(idx_f: int):
        if idx_f in proc_ring:
            return proc_ring[idx_f]
        if idx_f not in raw_ring:
            return None
        fr_f, fr_r, al_r, mk_e = raw_ring[idx_f]
        hd_p = apply_clahe_bgr(fr_f) if cfg.use_clahe else fr_f
        rw_p, mk_p = extract_rgb_and_mask(
            fr_r,
            mask_mode=cfg.mask_mode,
            target_size=(work_rw, work_rh),
            external_mask_frame=mk_e,
            alpha_channel=al_r,
            black_threshold=cfg.black_threshold,
            alpha_threshold=220,
            erode_px=erode_px,
            flip_h=cfg.flip_ref_h,
            flip_v=cfg.flip_ref_v,
        )
        if cfg.use_clahe:
            rw_p = apply_clahe_bgr(rw_p)
        val = (hd_p, rw_p, mk_p, al_r, fr_f)
        proc_ring[idx_f] = val
        return val

    def _pair_for(idx_f: int, df: int):
        if inverted_mode:
            hi = max(0, min(max_fetched, idx_f + df))
            ri = idx_f
        else:
            hi = idx_f
            ri = max(0, min(max_fetched, idx_f + df))
        hp = _get_proc(hi)
        rp = _get_proc(ri)
        if hp is None or rp is None:
            return None
        return hp[0], rp[1], rp[2], rp[3], hp[4]

    try:
        i = 0
        while True:
            if stop_check and stop_check():
                reader_stop.set()
                log("Process stopped by user. Keeping computed frames.")
                break
            _ensure_fetched(i + 2)
            if i not in raw_ring:
                break
            pair = _pair_for(i, slip_df)
            if pair is None:
                break
            hd_proc, ref_w, mk_w, alpha_cur, fr_fin = pair

            ys, xs = np.where(mk_w > 0)
            is_alpha_whiteout = (
                cfg.mask_mode in ("packed_2_3", "mov_alpha", "external_alpha")
                and len(xs) > int(0.85 * mk_w.size)
            )
            if len(xs) < 40 or is_alpha_whiteout:
                if is_alpha_whiteout:
                    alpha_glitches += 1
                H_sel = H_prev.copy() if H_prev is not None else np.eye(3, dtype=np.float64)
                best_cc, best_vis = 0.0, 0.0
                piv = piv_list[-1] if piv_list else (W / 2.0, Hh / 2.0)
                H_prev2 = None
                prev_lv_locked = False
                prev_occ_locked = False
                prev_dh_locked = False
                precision_cooldown = 0
                slip_dip_streak = 0
                if (not is_alpha_whiteout) and alpha_cur is not None and int(np.count_nonzero(alpha_cur > 64)) >= 40:
                    if len(low_cache) >= 600 and H_prev is None:
                        oldest_k = next(iter(low_cache))
                        low_cache.pop(oldest_k, None)
                        low_alpha_cache.pop(oldest_k, None)
                    if len(low_cache) < 600:
                        ok_enc, buf = cv2.imencode(".jpg", hd_proc, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        if ok_enc:
                            low_cache[len(Hs_list)] = (buf, ref_w.copy(), mk_w.copy())
                            low_alpha_cache[len(Hs_list)] = alpha_cur.copy()
            else:
                piv_w = (float(xs.mean()), float(ys.mean()))
                p_ref = Sr_inv @ np.array([piv_w[0], piv_w[1], 1.0], dtype=np.float64)
                piv = (float(p_ref[0] / p_ref[2]), float(p_ref[1] / p_ref[2]))
                bh_ref = int(ys.max() - ys.min() + 1)

                # Tiny distant-coach projective protection (v1.22):
                # Uses standing HEIGHT (immune to solo coaches pulling arms in mid-song!) + scale
                # so distant outros (e.g. StrongerBS f=5517..5600, NuevaYolALT f=4980..5202) lock
                # cleanly to 4-DOF similarity (`g=0`) without snapping mid-song 3D frames.
                frame_motion = motion
                if motion == "homography":
                    sc_pr = float(np.sqrt(max(abs(float(np.linalg.det(H_prev[:2, :2]))), 1e-8))) if H_prev is not None else 1.0
                    s_inv_pr = 1.0 / max(sc_pr, 1e-4)
                    bh_tiny = bh_ref < max(86, int(0.24 * work_rh))
                    if inverted_mode:
                        scale_tiny = (s_inv_pr > 2.15) and (bh_ref < int(0.36 * work_rh))
                    else:
                        scale_tiny = (sc_pr > 2.15) and ((bh_ref / max(sc_pr, 1e-4)) < int(0.36 * work_rh))
                    if bh_tiny or scale_tiny:
                        frame_motion = "similarity"

                is_recol_now = (allow_color and y_win_streak >= 5 and last_y_margin >= 0.10)

                # Umbrales dinámicos según la mediana ZNCC real del mapa (evita SIFT masivo en mapas recolorizados)
                if len(good_ccs) >= 15:
                    sift_thr = float(np.clip(run_med_cc - 0.12, 0.50, 0.82))
                    retry_thr = float(np.clip(run_med_cc - 0.09, 0.54, 0.85))
                    vel_thr = float(np.clip(run_med_cc - 0.09, 0.54, 0.85))
                    cache_thr = float(np.clip(run_med_cc - 0.06, 0.62, 0.90))
                else:
                    sift_thr, retry_thr, vel_thr, cache_thr = 0.82, 0.85, 0.65, 0.90

                best_cc, H_sel, best_vis = -1.0, None, 0.0
                rob_before_i = robust_frames
                lv_locked = False
                dh_locked = False
                occ_locked = False
                ez_cache: dict = {}
                dp_cur, dls_cur, dg_cur = 0.0, 0.0, 0.0
                if H_prev is not None:
                    H_guess = project_homography_local(H_prev, piv, "similarity") if (frame_motion == "similarity" and motion == "homography") else H_prev
                    motion_stress = False
                    if H_prev2 is not None:
                        dp_pr, dls_pr, dg_pr = _step_metrics_hd(H_prev, H_prev2, piv)
                        motion_stress = (dp_pr > 14.0) or (dls_pr > 0.015) or (dg_pr > 0.6e-4)

                    if motion_stress or prev_dh_locked or prev_occ_locked or prev_lv_locked:
                        precision_cooldown = max(precision_cooldown, 2)
                    in_precision = precision_cooldown > 0

                    prev_ok_vel = (
                        prev_lv_locked
                        or prev_occ_locked
                        or (conf_list[-1] > vel_thr and (len(conf_list) >= 2 and conf_list[-2] > vel_thr))
                        or (conf_list[-1] >= 0.72 and len(conf_list) >= 2 and conf_list[-2] >= 0.72 and vis_list[-1] >= 0.70)
                    )
                    if H_prev2 is not None and prev_ok_vel:
                        # No extrapolar velocidad si la perspectiva `g` está creciendo rápido mientras ZNCC cae
                        dg_prev = max(
                            abs(float(H_prev[2, 0] - H_prev2[2, 0])),
                            abs(float(H_prev[2, 1] - H_prev2[2, 1])),
                        )
                        is_g_runaway = (not prev_lv_locked) and (not prev_occ_locked) and (conf_list[-1] < conf_list[-2] - 0.005) and (dg_prev > 0.8e-4)
                        if not is_g_runaway:
                            if (prev_lv_locked or prev_occ_locked or frame_motion == "similarity") and motion in ("homography", "affine"):
                                Hp_iso = _extrapolate_iso_step(H_guess, H_prev2, W, Hh)
                                if Hp_iso is not None and _valid_H(Hp_iso):
                                    H_guess = project_homography_local(Hp_iso, piv, frame_motion) if frame_motion == "similarity" else Hp_iso
                            else:
                                try:
                                    Hp = (H_prev @ np.linalg.inv(H_prev2)) @ H_prev
                                    Hp /= float(Hp[2, 2])
                                    if _valid_H(Hp):
                                        H_guess = Hp
                                except np.linalg.LinAlgError:
                                    pass
                    prev_cc_val = float(conf_list[-1]) if conf_list else 0.0
                    can_skip = (
                        (not in_precision)
                        and (frame_motion == motion)
                        and len(conf_list) >= 2
                        and conf_list[-1] >= 0.945
                        and conf_list[-2] >= 0.945
                        and abs(conf_list[-1] - conf_list[-2]) < 0.015
                    )
                    # Evita reiniciar pos_scale repetidamente durante tramos estables en sombra/oscuros
                    steady_dim = (sift_fail_streak >= 2 and len(conf_list) >= 2 and 0.58 <= conf_list[-1] < 0.82)
                    if not prev_lv_locked:
                        cc, Hn, vv = _refine_pair(
                            hd_proc, ref_w, mk_w, H_guess, wide_margin=(96 if in_precision else 80), skip_coarse=can_skip,
                            frame_idx=i, piv_ref_w=piv_w, allow_ps_restart=(not steady_dim) or in_precision,
                            prev_cc=prev_cc_val, force_both=False, mot_override=frame_motion,
                        )
                        if Hn is not None and cc > best_cc:
                            best_cc, H_sel, best_vis = cc, Hn, vv
                        dp_cur, dls_cur, dg_cur = _step_metrics_hd(H_sel, H_prev, piv) if H_sel is not None else (999.0, 1.0, 1.0)
                        g_jump_prev = (H_sel is not None and frame_motion == "homography" and dg_cur > 1.5e-4)
                        cc_dip_thr = min(0.88, max(0.55, run_med_cc - 0.045)) if len(good_ccs) >= 15 else 0.85
                        sudden_drop = (prev_cc_val - best_cc) > 0.025
                        cc_dip = (H_sel is None) or (best_cc < cc_dip_thr) or sudden_drop
                        geom_jump = (H_sel is not None) and (dp_cur > 22.0 or dls_cur > 0.022 or dg_cur > 1.2e-4)

                        # Automatic Precision Mode (v1.19): on fast zooms, jumps, color shifts, shadows, or dips,
                        # verify full-mask Edge-ZNCC and run multi-seed full-DOF search in BOTH Y & RGB when needed.
                        trigger_precision = (
                            (cc_dip or geom_jump or (in_precision and best_cc < min(0.94, run_med_cc - 0.02)))
                            and not (steady_dim and not geom_jump and abs(best_cc - prev_cc_val) < 0.03)
                        )
                        if trigger_precision:
                            best_ez = _eval_edge_zncc_w(hd_proc, ref_w, mk_w, H_sel, Sr, ez_cache) if H_sel is not None else -1.0
                            # Skip expensive multi-seed sweep on steady color-shifted plateaus already verified sharp by Edge-ZNCC
                            already_sharp = (
                                H_sel is not None
                                and (not geom_jump)
                                and (not motion_stress)
                                and (not sudden_drop)
                                and best_ez >= 0.65
                                and abs(best_cc - prev_cc_val) < 0.025
                            )
                            if not already_sharp:
                                precision_frames += 1
                                precision_cooldown = max(precision_cooldown, 3)

                                def _consider_prec(cc_c: float, H_c: Optional[np.ndarray], vis_c: float):
                                    nonlocal best_cc, H_sel, best_vis, best_ez
                                    if H_c is None or vis_c < 0.45:
                                        return
                                    ez_c = _eval_edge_zncc_w(hd_proc, ref_w, mk_w, H_c, Sr, ez_cache)
                                    if H_sel is None:
                                        best_cc, H_sel, best_vis, best_ez = cc_c, H_c, vis_c, ez_c
                                    elif ez_c >= best_ez + 0.015 or (ez_c >= best_ez - 0.008 and cc_c > best_cc + 0.02):
                                        best_cc, H_sel, best_vis, best_ez = cc_c, H_c, vis_c, ez_c

                                if H_guess is not H_prev or geom_jump:
                                    cc_p, H_p, vv_p = _refine_pair(
                                        hd_proc, ref_w, mk_w, H_prev, wide_margin=108, skip_coarse=False,
                                        frame_idx=i, piv_ref_w=piv_w, allow_ps_restart=True,
                                        prev_cc=0.0, force_both=(not is_recol_now), mot_override=frame_motion,
                                    )
                                    _consider_prec(cc_p, H_p, vv_p)

                                # Dedicated pos_scale -> full-DOF coarse-to-fine restart in Y (and RGB if not recolored)
                                if frame_motion in ("homography", "affine") and (best_ez < 0.78 or cc_dip or geom_jump):
                                    H_r_pr = Sr @ project_homography_local(H_prev, piv, "pos_scale")
                                    H_r_pr /= float(H_r_pr[2, 2])
                                    ref_y_p = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
                                    spaces_p = [ref_y_p] if (not allow_color or is_recol_now) else [ref_y_p, ref_w]
                                    for sp_ref in spaces_p:
                                        _, H_ps_c, _ = gn_ic_align(
                                            hd_proc, sp_ref, mk_w, H_r_pr, motion="pos_scale",
                                            max_iter=20, eps=0.01, blur_sigma=max(0.5, blur_sigma * 1.25),
                                            roi_margin=108, start_cubic=False,
                                        )
                                        if H_ps_c is not None:
                                            cc_m, H_m, vv_m = gn_ic_align(
                                                hd_proc, sp_ref, mk_w, H_ps_c, motion=frame_motion,
                                                max_iter=24, eps=0.002, blur_sigma=_effective_blur_sigma(H_ps_c, piv_w, blur_sigma),
                                                roi_margin=96, start_cubic=True,
                                            )
                                            if H_m is not None:
                                                H_m_hd = Sr_inv @ H_m
                                                H_m_hd /= float(H_m_hd[2, 2])
                                                if _valid_H(H_m_hd):
                                                    eff_m = cc_m * min(1.0, vv_m / 0.55) if vv_m < 0.55 else cc_m
                                                    _consider_prec(eff_m, H_m_hd, vv_m)
                        elif (best_cc < retry_thr or g_jump_prev) and H_guess is not H_prev and not (steady_dim and abs(best_cc - conf_list[-1]) < 0.05):
                            cc, Hn, vv = _refine_pair(
                                hd_proc, ref_w, mk_w, H_prev, wide_margin=100, skip_coarse=False,
                                frame_idx=i, piv_ref_w=piv_w, allow_ps_restart=not steady_dim, prev_cc=prev_cc_val,
                                mot_override=frame_motion,
                            )
                            if Hn is not None and (cc > best_cc or (g_jump_prev and cc >= best_cc - 0.03)):
                                best_cc, H_sel, best_vis = cc, Hn, vv

                # Global SIFT BEFORE partial_occ / dark_halo on sudden full-mask drops (not already chaining
                # occlusion/dark/low-vis): catches instant camera cuts (e.g. StrongerBS f=929 100px cut)
                # on the exact cut frame instead of letting partial_occ hijack an accidental 8% overlap.
                run_sift = False
                if (not prev_lv_locked) and (not prev_dh_locked) and (not prev_occ_locked) and (H_sel is None or best_cc < sift_thr):
                    roi_g = None
                    if H_prev is not None:
                        crop_r, _, _ = _blur_hd_roi(hd_proc, Sr @ H_prev, xs, ys, is_color=False, sigma=0.0, margin=12)
                        if crop_r is not None and crop_r.size >= 100:
                            roi_g = cv2.resize(crop_r, (96, 64), interpolation=cv2.INTER_AREA)
                    if roi_g is None:
                        roi_g = cv2.cvtColor(cv2.resize(hd_proc, (160, 90), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
                    l_mean, l_std = float(roi_g.mean()), float(roi_g.std())
                    bright_changed = (abs(l_mean - last_sift_mean) >= 8.0) or (abs(l_std - last_sift_std) >= 6.0)
                    is_stable_shadow = (H_prev is not None and best_cc >= 0.58 and len(conf_list) >= 1 and abs(best_cc - conf_list[-1]) < 0.06)
                    cadence = 24 if is_stable_shadow else 8
                    allow_bright_trig = bright_changed and (sift_fail_streak < 6)
                    run_sift = (l_std >= 3.0) and (
                        sift_fail_streak < 2 or (i % cadence == 0) or allow_bright_trig
                    )
                    if run_sift:
                        sift_calls += 1
                        good_enough = min(0.88, max(0.76, run_med_cc - 0.03))
                        deep_init = (H_prev is None and (sift_fail_streak == 0 or allow_bright_trig or i % 24 == 0))
                        if deep_init and W > 1280 and l_std >= 12.0:
                            scales_try = (640, 1280, W)
                        elif l_std >= 12.0 and not is_stable_shadow and (sift_fail_streak < 6 or i % 24 == 0):
                            scales_try = (640, 1280)
                        else:
                            scales_try = (640,)
                        for sw in scales_try:
                            Hs_i = estimate_sift_transform(sift, matcher, hd_proc, ref_w, mk_w, motion=frame_motion, scale_w=sw, use_edges=False)
                            if Hs_i is not None and _valid_H(Hs_i):
                                cc, Hn, vv = _refine_pair(hd_proc, ref_w, mk_w, Hs_i, wide_margin=96, skip_coarse=False, frame_idx=i, piv_ref_w=piv_w, mot_override=frame_motion)
                                if Hn is not None and cc > best_cc:
                                    best_cc, H_sel, best_vis = cc, Hn, vv
                                if best_cc >= good_enough:
                                    break
                        allow_edge = (not is_stable_shadow) or (i % 24 == 0)
                        if allow_edge and best_cc < min(0.80, sift_thr + 0.06) and l_std >= 8.0:
                            e_scales = (640, 1280) if (l_std >= 12.0 and (sift_fail_streak == 0 or deep_init)) else (640,)
                            for sw in e_scales:
                                Hs_e = estimate_sift_transform(sift, matcher, hd_proc, ref_w, mk_w, motion=frame_motion, scale_w=sw, use_edges=True)
                                if Hs_e is not None and _valid_H(Hs_e):
                                    cc, Hn, vv = _refine_pair(hd_proc, ref_w, mk_w, Hs_e, wide_margin=96, skip_coarse=False, frame_idx=i, piv_ref_w=piv_w, mot_override=frame_motion)
                                    if Hn is not None and cc > best_cc:
                                        best_cc, H_sel, best_vis = cc, Hn, vv
                                        sift_edge_hits += 1
                                    if best_cc >= good_enough:
                                        break
                        if deep_init and best_cc < 0.65 and l_std >= 10.0:
                            H_tpl = _coarse_edge_init_hd(hd_proc, ref_w, mk_w)
                            if H_tpl is not None and _valid_H(H_tpl):
                                cc, Hn, vv = _refine_pair(hd_proc, ref_w, mk_w, H_tpl, wide_margin=120, skip_coarse=False, frame_idx=i, piv_ref_w=piv_w, mot_override=frame_motion)
                                if Hn is not None and cc > best_cc:
                                    best_cc, H_sel, best_vis = cc, Hn, vv
                        last_sift_mean, last_sift_std = l_mean, l_std
                        sift_fail_streak = 0 if best_cc >= sift_thr else (sift_fail_streak + 1)
                    else:
                        sift_skipped += 1
                else:
                    sift_fail_streak = 0

                if H_prev is not None:
                    # Respaldo v1.14 A: coach oscurecido con halo aditivo saturado / humo (coste cero en frames limpios).
                    # Omitir en mapas recolorizados (Y>>RGB) y nunca degradar un lock 3D sólido (>=0.72) a 3-DOF.
                    if (
                        allow_color
                        and (not is_recol_now)
                        and len(good_ccs) >= 15
                        and run_med_cc >= 0.78
                        and (not prev_lv_locked)
                        and (H_sel is None or best_cc < min(0.72 if motion == "homography" else 0.76, sift_thr))
                        and sift_fail_streak < 4
                        and len(vis_list) >= 1
                        and vis_list[-1] >= 0.70
                        and conf_list[-1] >= 0.68
                    ):
                        dh_cc, dh_H, dh_vis = _try_dark_halo_hd(
                            hd_proc, ref_w, mk_w, H_guess, H_prev, Sr, Sr_inv, W, Hh,
                            piv_hd=piv, motion=("similarity" if motion == "similarity" else "pos_scale"),
                            heavy_smoke=False, blur_sigma=blur_sigma,
                        )
                        if dh_H is not None and dh_cc >= 0.72 and dh_cc > best_cc + 0.04:
                            allow_dh = True
                            if H_sel is not None and best_cc >= 0.45:
                                ez_sel = _eval_edge_zncc_w(hd_proc, ref_w, mk_w, H_sel, Sr, ez_cache)
                                ez_dh = _eval_edge_zncc_w(hd_proc, ref_w, mk_w, dh_H, Sr, ez_cache)
                                allow_dh = (ez_dh >= ez_sel + 0.015) or (ez_sel < 0.35 and ez_dh >= ez_sel - 0.02)
                            if allow_dh:
                                best_cc, H_sel, best_vis = dh_cc, dh_H, dh_vis
                                dark_halo_frames += 1
                                dh_locked = True
                                precision_cooldown = max(precision_cooldown, 3)

                    # Respaldo v1.15: oclusión parcial opaca dentro del cuadro (telón cerrándose, puerta, pilar, iris).
                    if (
                        (not dh_locked)
                        and (not prev_lv_locked)
                        and len(good_ccs) >= 15
                        and run_med_cc >= 0.78
                        and (H_sel is None or best_cc < min(0.84, sift_thr))
                        and sift_fail_streak < 4
                        and len(vis_list) >= 1
                        and vis_list[-1] >= 0.55
                        and (prev_occ_locked or conf_list[-1] >= 0.84)
                    ):
                        H_o_seed = _extrapolate_iso_step(H_prev, H_prev2, W, Hh) if H_prev2 is not None else None
                        if H_o_seed is None:
                            H_o_seed = H_prev
                        adj_cc_o = run_med_cc if len(good_ccs) >= 15 else 0.94
                        occ_cc, occ_H, occ_vis = _try_partial_occ_hd(
                            hd_proc, ref_w, mk_w, H_o_seed, Sr, Sr_inv, W, Hh,
                            adj_cc=adj_cc_o, use_color=allow_color, blur_sigma=blur_sigma,
                        )
                        if occ_H is not None and occ_cc > best_cc + 0.04:
                            allow_occ = True
                            if H_sel is not None and best_cc >= 0.45:
                                ez_sel = _eval_edge_zncc_w(hd_proc, ref_w, mk_w, H_sel, Sr, ez_cache)
                                ez_occ = _eval_edge_zncc_w(hd_proc, ref_w, mk_w, occ_H, Sr, ez_cache)
                                allow_occ = (ez_sel < 0.42) and (ez_occ >= ez_sel + 0.02)
                            if allow_occ:
                                best_cc, H_sel, best_vis = occ_cc, occ_H, occ_vis
                                partial_occ_frames += 1
                                occ_locked = True
                                precision_cooldown = max(precision_cooldown, 3)

                    # Respaldo v1.14 B: salida parcial por borde de cuadro con visibilidad ultra-baja (<0.42 -> 0.0010)
                    if (
                        (not dh_locked)
                        and (not occ_locked)
                        and len(vis_list) >= 1
                        and (prev_lv_locked or (0.0010 <= vis_list[-1] < 0.55 and conf_list[-1] > 0.0))
                        and (H_sel is None or best_vis < 0.34 or best_cc < 0.42)
                    ):
                        adj_cc_f = run_med_cc if len(good_ccs) >= 15 else 0.85
                        lv_cc, lv_H, lv_vis = _try_low_vis_hd(
                            hd_proc, ref_w, mk_w, H_guess, Sr, Sr_inv, W, Hh,
                            adj_raw_cc=adj_cc_f, use_color=allow_color, blur_sigma=min(1.0, max(0.5, blur_sigma)),
                        )
                        if lv_H is not None and (H_sel is None or lv_cc > best_cc + 0.005):
                            best_cc, H_sel, best_vis = lv_cc, lv_H, lv_vis
                            low_vis_frames += 1
                            lv_locked = True

                skip_id_empty = lv_locked or dh_locked or occ_locked or (
                    (not run_sift) and (
                        (H_prev is None and sift_fail_streak >= 2)
                        or (H_prev is not None and sift_fail_streak >= 6 and best_cc < 0.25)
                    )
                )
                if (not skip_id_empty) and (H_sel is None or best_cc < cfg.conf_threshold):
                    cc_id, H_id, vv_id = _refine_pair(hd_proc, ref_w, mk_w, np.eye(3, dtype=np.float64), wide_margin=120, skip_coarse=False, frame_idx=i, piv_ref_w=piv_w, mot_override=frame_motion)
                    if H_id is not None and cc_id > best_cc:
                        best_cc, H_sel, best_vis = cc_id, H_id, vv_id

                # Automatic mid-song sync-slip detector (v1.22, e.g. BornToBeALT 2:48 exact 1-frame slip):
                # Only triggers after >=2 consecutive frames with sustained ZNCC dip/distortion while
                # fully visible, and requires dual-frame confirmation (+0.07 pos_scale ZNCC gain on BOTH
                # frame i-1 and frame i with the exact same integer shift) -> zero false positives.
                if H_prev is not None and len(good_ccs) >= 30 and run_med_cc >= 0.88 and best_vis >= 0.75:
                    if H_sel is not None:
                        dp_cur, dls_cur, dg_cur = _step_metrics_hd(H_sel, H_prev, piv)
                    is_slip_dip = (
                        (best_cc < run_med_cc - 0.040)
                        or (best_cc < run_med_cc - 0.025 and (dp_cur > 16.0 or dg_cur > 0.6e-4))
                    )
                    if is_slip_dip:
                        slip_dip_streak += 1
                    else:
                        slip_dip_streak = 0
                    min_gap_slip = 1 if slip_dip_streak <= 4 else 8
                    if slip_dip_streak >= 2 and i >= 3 and (i - last_slip_check_i) >= min_gap_slip:
                        last_slip_check_i = i
                        cand_dfs = [slip_df + d for d in (-2, -1, 1, 2) if -3 <= slip_df + d <= 3]
                        H_anc = project_homography_local(Hs_list[i - 2], piv, "pos_scale")
                        H_anc_r = Sr @ H_anc
                        H_anc_r /= float(H_anc_r[2, 2])
                        ps_scores: Dict[int, Tuple[float, float]] = {}
                        for df_t in [slip_df] + cand_dfs:
                            p_m1 = _pair_for(i - 1, df_t)
                            p_0 = _pair_for(i, df_t)
                            if p_m1 is None or p_0 is None:
                                continue
                            ry1 = cv2.cvtColor(p_m1[1], cv2.COLOR_BGR2GRAY)
                            ry0 = cv2.cvtColor(p_0[1], cv2.COLOR_BGR2GRAY)
                            c1, _, v1 = gn_ic_align(p_m1[0], ry1, p_m1[2], H_anc_r, motion="pos_scale", max_iter=18, eps=0.01, blur_sigma=max(0.8, blur_sigma), roi_margin=108)
                            c0, _, v0 = gn_ic_align(p_0[0], ry0, p_0[2], H_anc_r, motion="pos_scale", max_iter=18, eps=0.01, blur_sigma=max(0.8, blur_sigma), roi_margin=108)
                            if v1 >= 0.70 and v0 >= 0.70:
                                ps_scores[df_t] = (float(c1), float(c0))
                        if slip_df in ps_scores:
                            cur_c1, cur_c0 = ps_scores[slip_df]
                            min_req = max(0.80, run_med_cc - 0.14)
                            best_cand = None
                            best_sum = -1.0
                            for df_t in cand_dfs:
                                if df_t not in ps_scores:
                                    continue
                                s1, s0 = ps_scores[df_t]
                                if (
                                    s1 >= max(cur_c1 + 0.07, min_req)
                                    and s0 >= max(cur_c0 + 0.07, min_req)
                                    and (s1 + s0) > best_sum
                                ):
                                    best_sum = s1 + s0
                                    best_cand = df_t
                            if best_cand is not None:
                                old_df = slip_df
                                slip_df = best_cand
                                sync_slips += 1
                                slip_dip_streak = 0
                                n1, n0 = ps_scores[best_cand]
                                log(
                                    f"Auto-sync slip detected at frame {i - 1} ({(i - 1) / max(fps_fin, 1e-6):.2f}s): "
                                    f"ref offset shifted {old_df:+d} -> {slip_df:+d} frame(s) "
                                    f"(pos_scale ZNCC {0.5 * (cur_c1 + cur_c0):.3f} -> {0.5 * (n1 + n0):.3f})."
                                )
                                # Re-track frame i-1 and frame i cleanly with the corrected offset,
                                # plus walk backward up to 12 cached frames to fix the exact slip boundary!
                                p_m1 = _pair_for(i - 1, slip_df)
                                if p_m1 is not None:
                                    ys1, xs1 = np.where(p_m1[2] > 0)
                                    piv1_w = (float(xs1.mean()), float(ys1.mean())) if len(xs1) else piv_w
                                    cc1_r, H1_r, vv1_r = _refine_pair(
                                        p_m1[0], p_m1[1], p_m1[2], Hs_list[i - 2], wide_margin=108,
                                        skip_coarse=False, frame_idx=i - 1, piv_ref_w=piv1_w, mot_override=frame_motion,
                                    )
                                    if H1_r is not None and cc1_r > conf_list[i - 1]:
                                        Hs_list[i - 1] = H1_r
                                        conf_list[i - 1] = float(cc1_r)
                                        vis_list[i - 1] = float(vv1_r)
                                        H_prev = H1_r.copy()
                                        H_prev2 = Hs_list[i - 2].copy()
                                # Walk backward from i-2 down to i-14 while new slip_df improves ZNCC cleanly
                                back_H = Hs_list[i - 1]
                                back_fixed = 0
                                for kb in range(i - 2, max(0, i - 15), -1):
                                    pb = _pair_for(kb, slip_df)
                                    if pb is None:
                                        break
                                    ysb, xsb = np.where(pb[2] > 0)
                                    if len(xsb) < 40:
                                        break
                                    pivb_w = (float(xsb.mean()), float(ysb.mean()))
                                    ccb, Hb, vvb = _refine_pair(
                                        pb[0], pb[1], pb[2], back_H, wide_margin=108,
                                        skip_coarse=False, frame_idx=kb, piv_ref_w=pivb_w, mot_override=frame_motion,
                                    )
                                    if Hb is not None and ccb >= conf_list[kb] + 0.012:
                                        Hs_list[kb] = Hb
                                        conf_list[kb] = float(ccb)
                                        vis_list[kb] = float(vvb)
                                        back_H = Hb
                                        back_fixed += 1
                                    else:
                                        break
                                if back_fixed > 0:
                                    H_prev2 = Hs_list[i - 2].copy()
                                    log(f"Auto-sync slip backfilled {back_fixed} preceding frame(s) back to frame {i - 1 - back_fixed}.")
                                p_0 = _pair_for(i, slip_df)
                                if p_0 is not None:
                                    hd_proc, ref_w, mk_w, alpha_cur, fr_fin = p_0
                                    cc0_r, H0_r, vv0_r = _refine_pair(
                                        hd_proc, ref_w, mk_w, H_prev, wide_margin=108,
                                        skip_coarse=False, frame_idx=i, piv_ref_w=piv_w, mot_override=frame_motion,
                                    )
                                    if H0_r is not None and cc0_r > best_cc:
                                        best_cc, H_sel, best_vis = cc0_r, H0_r, vv0_r
                                        dh_locked = occ_locked = lv_locked = False
                else:
                    slip_dip_streak = 0

                if H_sel is not None and (lv_locked or dh_locked or occ_locked or best_cc >= max(0.45, cfg.conf_threshold)):
                    H_prev2 = H_prev
                    H_prev = H_sel.copy()
                    prev_lv_locked = lv_locked
                    prev_occ_locked = occ_locked
                    prev_dh_locked = dh_locked
                    precision_cooldown = max(0, precision_cooldown - 1)
                    if (not lv_locked) and (not dh_locked) and (not occ_locked) and best_vis >= 0.70:
                        good_ccs.append(float(best_cc))
                        if len(good_ccs) > 240:
                            good_ccs.pop(0)
                        if len(good_ccs) == 15 or len(good_ccs) % 15 == 0:
                            run_med_cc = float(np.median(good_ccs))
                else:
                    H_sel = H_prev.copy() if H_prev is not None else np.eye(3, dtype=np.float64)
                    best_cc = max(0.0, best_cc)
                    H_prev2 = None
                    prev_lv_locked = False
                    prev_occ_locked = False
                    prev_dh_locked = False
                    precision_cooldown = max(precision_cooldown, 2)

                if best_cc < cache_thr:
                    # Antes del primer bloqueo, mantener ventana rodante de los últimos 600 F (24 s)
                    # para recuperar intros muy largas (ej. StrongerBS 420 F, NuevaYolALT 335 F).
                    if len(low_cache) >= 600 and H_prev is None:
                        oldest_k = next(iter(low_cache))
                        low_cache.pop(oldest_k, None)
                        low_alpha_cache.pop(oldest_k, None)
                    if len(low_cache) < 600:
                        ok_enc, buf = cv2.imencode(".jpg", hd_proc, [cv2.IMWRITE_JPEG_QUALITY, 95])
                        if ok_enc:
                            low_cache[len(Hs_list)] = (buf, ref_w.copy(), mk_w.copy())
                            if alpha_cur is not None:
                                low_alpha_cache[len(Hs_list)] = alpha_cur.copy()
                elif collect_probes and robust_frames > rob_before_i and len(rob_cache) < 180:
                    ok_enc, buf = cv2.imencode(".jpg", hd_proc, [cv2.IMWRITE_JPEG_QUALITY, 95])
                    if ok_enc:
                        rob_cache[len(Hs_list)] = (buf, ref_w.copy(), mk_w.copy())

                if probe_collector is not None and not (occ_locked or dh_locked or lv_locked):
                    p_min_c = min(0.90, max(0.62, run_med_cc - 0.08)) if len(good_ccs) >= 15 else 0.62
                    is_clean_p = True
                    if robust_frames > rob_before_i and len(good_ccs) >= 30:
                        g_arr = np.asarray(good_ccs, dtype=np.float64)
                        g_mad = float(np.median(np.abs(g_arr - run_med_cc)))
                        g_q25, g_q75 = np.percentile(g_arr, [25.0, 75.0])
                        g_sig = max(g_mad / 0.67448975, float(g_q75 - g_q25) * 0.7413)
                        is_clean_p = bool(best_cc >= (run_med_cc - max(0.015, 8.0 * g_sig)))
                    probe_collector.consider(
                        len(Hs_list), H_sel, piv, best_cc, best_vis, hd_proc, ref_w, mk_w,
                        min_conf=p_min_c, is_clean=is_clean_p,
                    )

            Hs_list.append(H_sel)
            conf_list.append(max(0.0, float(best_cc)))
            vis_list.append(max(0.0, min(1.0, float(best_vis))))
            piv_list.append(piv)

            # Prune old frames from rolling lookahead buffers (keep 16 frames for sync-slip backfill, ~95 MB)
            drop_i = i - 16
            if drop_i >= 0:
                raw_ring.pop(drop_i, None)
                proc_ring.pop(drop_i, None)
            i += 1

            done_i = len(Hs_list)
            if preview_cb and (done_i == 1 or done_i % 8 == 0):
                estab_w = cv2.warpPerspective(fr_fin, Sr @ H_sel, (work_rw, work_rh), flags=cv2.INTER_LINEAR)
                raw_t_w = cv2.resize(fr_fin, (work_rw, work_rh), interpolation=cv2.INTER_AREA)
                preview_cb(
                    {
                        "estab": estab_w,
                        "raw_t": raw_t_w,
                        "ref": ref_w.copy(),
                        "mask": mk_w.copy(),
                        "is_copy": False,
                    },
                    done_i - 1,
                    conf_list[-1],
                )

            if progress_cb and (done_i % 15 == 0 or done_i == total):
                dt = max(time.perf_counter() - t0, 1e-6)
                vel = done_i / dt
                eta = max(0.0, (total - done_i) / max(vel, 1e-6))
                progress_cb(
                    done_i,
                    total,
                    f"[{done_i}/{total}] {vel:.1f} fps | ETA {eta:.0f}s | ZNCC {conf_list[-1]:.3f}",
                )
    finally:
        reader_stop.set()
        while not frame_q.empty():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=3.0)

    if reader_err:
        raise reader_err[0]

    # Pasada hacia atrás encadenable para recuperar intros lejanas/oscuras y flashes
    fixed_back = 0
    n_done = len(Hs_list)
    if low_cache and n_done > 1 and not (stop_check and stop_check()):
        hv_back = [float(c_k) for c_k, v_k in zip(conf_list, vis_list) if c_k >= 0.45 and v_k >= 0.65]
        med_all = float(np.median(hv_back)) if len(hv_back) >= 8 else float(np.median(conf_list))
        back_seed_thr = float(np.clip(med_all - 0.10, 0.52, 0.84))
        chain_floor = max(0.45, back_seed_thr - 0.22)
        raw_seed_thr = 0.94 if med_all >= 0.94 else max(0.62, med_all - 0.15)
        def _raw_vis_cc(k_idx: int) -> float:
            ck = float(conf_list[k_idx])
            vk = float(vis_list[k_idx])
            return (ck / (vk / 0.55)) if (0.0010 <= vk < 0.55) else ck

        seeded_ok = {
            k for k in range(n_done)
            if conf_list[k] >= back_seed_thr or (vis_list[k] >= 0.22 and _raw_vis_cc(k) >= raw_seed_thr)
        }
        low_vis_ok: set[int] = set()
        occ_ok: set[int] = set()
        sil_ok: set[int] = set()
        for idx in sorted(low_cache.keys(), reverse=True):
            nxt = idx + 1
            if nxt < n_done and (
                conf_list[nxt] >= back_seed_thr
                or nxt in low_vis_ok
                or nxt in occ_ok
                or nxt in sil_ok
                or (nxt in seeded_ok and (conf_list[nxt] >= chain_floor or _raw_vis_cc(nxt) >= raw_seed_thr))
            ):
                buf, ref_w, mk_w = low_cache[idx]
                alp_b = low_alpha_cache.get(idx)
                hd_dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if hd_dec is None:
                    continue
                ys_b, xs_b = np.where(mk_w > 0)
                piv_bw = (float(xs_b.mean()), float(ys_b.mean())) if len(xs_b) else None
                H_nxt = Hs_list[nxt]
                det_nxt = float(np.linalg.det(H_nxt[:2, :2]))
                sc_nxt = float(np.sqrt(max(abs(det_nxt), 1e-8)))

                # Mirror tiny-coach inverted intro tier (v1.22, e.g. NuevaYolALT f=0..333 where
                # s_inv = 4.5..8.0x -> sc_nxt = 0.12..0.44 < min_area_ratio=0.05):
                # Tracks tiny cutout coach cleanly in pos_scale down to s_inv=14x (min_area_ratio=0.004).
                if inverted_mode and 0.06 <= sc_nxt <= 0.44:
                    mk_tiny = mk_w
                    if alp_b is not None and int(np.count_nonzero(mk_w)) < 400:
                        mk_tiny = ((alp_b > 180).astype(np.uint8)) * 255
                    if int(np.count_nonzero(mk_tiny)) >= 25:
                        H_t_sd = project_homography_local(H_nxt, piv_list[idx], "pos_scale")
                        if nxt + 1 < n_done and (nxt + 1) in seeded_ok:
                            try:
                                H_n2 = project_homography_local(Hs_list[nxt + 1], piv_list[idx], "pos_scale")
                                He_t = (H_t_sd @ np.linalg.inv(H_n2)) @ H_t_sd
                                He_t /= float(He_t[2, 2])
                                if is_valid_homography(He_t, W, Hh, max_area_ratio=40.0, min_area_ratio=0.004):
                                    H_t_sd = He_t
                            except np.linalg.LinAlgError:
                                pass
                        rg_t = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
                        cc_ti, Hf_ti, vv_ti = gn_ic_align(
                            hd_dec, rg_t, mk_tiny, Sr @ H_t_sd, motion="pos_scale",
                            max_iter=26, eps=0.004, blur_sigma=1.5, roi_margin=140, min_vis=0.30,
                        )
                        if Hf_ti is not None and cc_ti >= 0.65 and vv_ti >= 0.50:
                            Ht_hd = Sr_inv @ Hf_ti
                            Ht_hd /= float(Ht_hd[2, 2])
                            st_e = float(np.sqrt(max(abs(float(np.linalg.det(Ht_hd[:2, :2]))), 1e-8)))
                            if (
                                is_valid_homography(Ht_hd, W, Hh, max_area_ratio=40.0, min_area_ratio=0.004)
                                and 0.06 <= st_e <= 0.60
                                and abs(np.log(max(st_e, 1e-4) / max(sc_nxt, 1e-4))) <= 0.20
                                and cc_ti > conf_list[idx] + 0.01
                            ):
                                Hs_list[idx] = Ht_hd
                                conf_list[idx] = float(cc_ti)
                                vis_list[idx] = float(vv_ti)
                                fixed_back += 1
                                seeded_ok.add(idx)
                                continue

                # Vía dedicada para entradas lejanas extremas (`sc >= 2.4x`, p. ej. fly-in espacial de
                # ChasmonauteKids f=306..322 hasta ~16x / coach >=36 px): extrapola linealmente `1/s`
                # y centro HD en `pos_scale` evitando el tope estándar de área `20x` (4.47x) y sin deriva 3D.
                if sc_nxt >= 2.4 and sc_nxt < 16.0 and len(ys_b) >= 40:
                    coach_h_ref = float(ys_b.max() - ys_b.min() + 1) * (Hh / float(max(work_rh, 1)))
                    sp = sc_nxt
                    cx_f, cy_f = W * 0.5, Hh * 0.5
                    try:
                        p1 = np.linalg.inv(H_nxt) @ np.array([cx_f, cy_f, 1.0], dtype=np.float64)
                        p1 = p1[:2] / float(p1[2])
                    except np.linalg.LinAlgError:
                        p1 = np.array([cx_f, cy_f], dtype=np.float64)
                    px_hd, py_hd = float(p1[0]), float(p1[1])
                    if nxt + 1 < n_done and (nxt + 1) in seeded_ok:
                        H_n2 = Hs_list[nxt + 1]
                        sc_n2 = float(np.sqrt(max(abs(float(np.linalg.det(H_n2[:2, :2]))), 1e-8)))
                        if sc_nxt > sc_n2 * 1.02:
                            inv_sp = (1.0 / sc_nxt) + ((1.0 / sc_nxt) - (1.0 / sc_n2))
                            if inv_sp >= (1.0 / 16.5):
                                sp = 1.0 / inv_sp
                            try:
                                p2 = np.linalg.inv(H_n2) @ np.array([cx_f, cy_f, 1.0], dtype=np.float64)
                                p2 = p2[:2] / float(p2[2])
                                px_hd = float(p1[0] + (p1[0] - p2[0]))
                                py_hd = float(p1[1] + (p1[1] - p2[1]))
                            except np.linalg.LinAlgError:
                                pass
                    if sp > 4.2 and (coach_h_ref / sp) >= 34.0 and sp <= 16.0:
                        Hp_tiny = np.array(
                            [[sp, 0.0, cx_f - sp * px_hd], [0.0, sp, cy_f - sp * py_hd], [0.0, 0.0, 1.0]],
                            dtype=np.float64,
                        )
                        sig_t = float(np.clip(1.6 / max(sp, 1.0), 0.0, 0.8))
                        hg_d = cv2.cvtColor(hd_dec, cv2.COLOR_BGR2GRAY)
                        rg_d = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
                        cc_t, Hf_t, vv_t = gn_ic_align(
                            hg_d, rg_d, mk_w, Sr @ Hp_tiny, motion="pos_scale",
                            max_iter=28, eps=0.002, blur_sigma=sig_t, roi_margin=96,
                        )
                        if Hf_t is not None and cc_t >= 0.85 and vv_t >= 0.85:
                            Ht_hd = Sr_inv @ Hf_t
                            Ht_hd /= float(Ht_hd[2, 2])
                            st_est = float(np.sqrt(max(abs(float(np.linalg.det(Ht_hd[:2, :2]))), 1e-8)))
                            if (
                                is_valid_homography(Ht_hd, W, Hh, max_area_ratio=260.0)
                                and st_est <= 16.0
                                and (coach_h_ref / max(st_est, 1.0)) >= 34.0
                                and abs(np.log(st_est / max(sp, 1e-4))) <= 0.16
                                and cc_t > conf_list[idx] + 0.01
                            ):
                                Hs_list[idx] = Ht_hd
                                conf_list[idx] = float(cc_t)
                                vis_list[idx] = float(vv_t)
                                fixed_back += 1
                                seeded_ok.add(idx)
                                continue

                H_seed = H_nxt
                if nxt + 1 < n_done and ((nxt + 1) in seeded_ok or (nxt + 1) in low_vis_ok):
                    try:
                        H_n2 = Hs_list[nxt + 1]
                        if (nxt in low_vis_ok or vis_list[nxt] < 0.65) and motion in ("homography", "affine"):
                            # En entradas parciales por borde (`vis < 0.65`), extrapolar solo incremento
                            # isotrópico `(dx, dy, escala)` sobre `H_nxt`: evita acumular ruido 8-DOF de
                            # sesgo `Δu00/Δu01`, rotación `Δθ` y perspectiva `Δg` a lo largo de 10 frames.
                            s1 = float(np.sqrt(max(abs(float(np.linalg.det(H_nxt[:2, :2]))), 1e-8)))
                            s2 = float(np.sqrt(max(abs(float(np.linalg.det(H_n2[:2, :2]))), 1e-8)))
                            sr_step = float(np.clip(s1 / max(s2, 1e-6), 0.90, 1.12))
                            c_hd = np.array([W * 0.5, Hh * 0.5, 1.0], dtype=np.float64)
                            q1 = H_nxt @ c_hd
                            q2 = H_n2 @ c_hd
                            if abs(q1[2]) > 1e-9 and abs(q2[2]) > 1e-9:
                                p1_xy = q1[:2] / float(q1[2])
                                p2_xy = q2[:2] / float(q2[2])
                                p_tgt = p1_xy + (p1_xy - p2_xy)
                                M_iso = np.array(
                                    [
                                        [sr_step, 0.0, float(p_tgt[0] - sr_step * p1_xy[0])],
                                        [0.0, sr_step, float(p_tgt[1] - sr_step * p1_xy[1])],
                                        [0.0, 0.0, 1.0],
                                    ],
                                    dtype=np.float64,
                                )
                                Hp_b = M_iso @ H_nxt
                            else:
                                Hp_b = (H_nxt @ np.linalg.inv(H_n2)) @ H_nxt
                        else:
                            Hp_b = (H_nxt @ np.linalg.inv(H_n2)) @ H_nxt
                        Hp_b /= float(Hp_b[2, 2])
                        if is_valid_homography(Hp_b, W, Hh):
                            H_seed = Hp_b
                    except np.linalg.LinAlgError:
                        pass

                cc, Hn, vv = -1.0, None, 0.0
                used_lv_b = False
                used_dh_b = False
                used_occ_b = False
                used_sil_b = False
                if nxt not in low_vis_ok and nxt not in occ_ok and nxt not in sil_ok:
                    cc, Hn, vv = _refine_pair(hd_dec, ref_w, mk_w, H_seed, wide_margin=100, skip_coarse=False, frame_idx=idx, piv_ref_w=piv_bw)
                    if H_seed is not H_nxt and (Hn is None or cc < conf_list[idx] + 0.01):
                        cc2, Hn2, vv2 = _refine_pair(hd_dec, ref_w, mk_w, H_nxt, wide_margin=100, skip_coarse=False, frame_idx=idx, piv_ref_w=piv_bw)
                        if Hn2 is not None and cc2 > cc:
                            cc, Hn, vv = cc2, Hn2, vv2

                # Respaldo v1.22 (atrás): intro/outro en silueta oscura o bokeh intenso (ej. StrongerBS f=0..419)
                if alp_b is not None and (nxt not in low_vis_ok) and (nxt in sil_ok or Hn is None or cc < min(0.88, back_seed_thr + 0.06)):
                    ref_g_s = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
                    sil_mask_s = alp_b > 96
                    n_sil_px = int(np.count_nonzero(sil_mask_s))
                    int_std = float(ref_g_s[sil_mask_s].std()) if n_sil_px >= 40 else 0.0
                    lap_sd = float(cv2.Laplacian(ref_g_s, cv2.CV_32F)[sil_mask_s].std()) if n_sil_px >= 40 else 0.0
                    if nxt in sil_ok or int_std < 26.0 or lap_sd < 12.0:
                        H_sil_sd = project_homography_local(H_nxt, piv_list[idx], "pos_scale")
                        if nxt + 1 < n_done and ((nxt + 1) in seeded_ok or (nxt + 1) in sil_ok):
                            try:
                                H_sn2 = project_homography_local(Hs_list[nxt + 1], piv_list[idx], "pos_scale")
                                He_s = (H_sil_sd @ np.linalg.inv(H_sn2)) @ H_sil_sd
                                He_s /= float(He_s[2, 2])
                                if is_valid_homography(He_s, W, Hh, max_area_ratio=40.0, min_area_ratio=0.02):
                                    H_sil_sd = He_s
                            except np.linalg.LinAlgError:
                                pass
                        sil_cc, sil_H, sil_vis = _try_silhouette_intro_hd(
                            hd_dec, alp_b, H_sil_sd, H_nxt, Sr, Sr_inv, W, Hh,
                        )
                        if sil_H is not None and (nxt in sil_ok or sil_cc > max(cc if Hn is not None else -1.0, conf_list[idx]) + 0.02):
                            cc, Hn, vv = sil_cc, sil_H, sil_vis
                            silhouette_frames += 1
                            used_sil_b = True

                # Respaldo v1.15 (atrás): oclusión parcial opaca dentro del cuadro (telón abriéndose,
                # puerta, iris, wipe o aparición escalonada de coaches, ej. AlwaysLookOn f=0..19).
                occ_trig_b = max(0.76, min(0.90, back_seed_thr + 0.06))
                if (
                    (not used_sil_b)
                    and (nxt not in low_vis_ok)
                    and (nxt not in sil_ok)
                    and vis_list[nxt] >= 0.55
                    and (nxt in occ_ok or Hn is None or cc < occ_trig_b)
                    and (nxt in occ_ok or conf_list[nxt] >= back_seed_thr)
                ):
                    H_occ_seed = H_nxt
                    # Tendencia isotrópica en hasta 4F (evita que un paso ruidoso al caer `occ < 16%`
                    # se propague a la rendija final f=0..2)
                    k_hi_o = nxt
                    for kk_o in range(1, 5):
                        if nxt + kk_o < n_done and ((nxt + kk_o) in seeded_ok or (nxt + kk_o) in occ_ok):
                            k_hi_o = nxt + kk_o
                        else:
                            break
                    if k_hi_o > nxt:
                        k_sp_o = k_hi_o - nxt
                        if k_sp_o >= 2:
                            try:
                                Hk_o = Hs_list[k_hi_o]
                                s1_o = float(np.sqrt(max(abs(float(np.linalg.det(H_nxt[:2, :2]))), 1e-8)))
                                sk_o = float(np.sqrt(max(abs(float(np.linalg.det(Hk_o[:2, :2]))), 1e-8)))
                                sr_o = float(np.clip((s1_o / max(sk_o, 1e-6)) ** (1.0 / k_sp_o), 0.94, 1.06))
                                c_hd_o = np.array([W * 0.5, Hh * 0.5, 1.0], dtype=np.float64)
                                q1_o = H_nxt @ c_hd_o
                                qk_o = Hk_o @ c_hd_o
                                if abs(q1_o[2]) > 1e-9 and abs(qk_o[2]) > 1e-9:
                                    p1_o = q1_o[:2] / float(q1_o[2])
                                    pk_o = qk_o[:2] / float(qk_o[2])
                                    pt_o = p1_o + (p1_o - pk_o) / float(k_sp_o)
                                    Mo = np.array(
                                        [[sr_o, 0.0, float(pt_o[0] - sr_o * p1_o[0])], [0.0, sr_o, float(pt_o[1] - sr_o * p1_o[1])], [0.0, 0.0, 1.0]],
                                        dtype=np.float64,
                                    )
                                    Hp_iso = Mo @ H_nxt
                                    Hp_iso /= float(Hp_iso[2, 2])
                                    if is_valid_homography(Hp_iso, W, Hh):
                                        H_occ_seed = Hp_iso
                            except (np.linalg.LinAlgError, ValueError):
                                pass
                        else:
                            Hp_iso = _extrapolate_iso_step(H_nxt, Hs_list[nxt + 1], W, Hh, max_s_ratio=1.06)
                            if Hp_iso is not None:
                                H_occ_seed = Hp_iso
                    near_oc = [
                        float(conf_list[k]) for k in range(nxt, min(n_done, nxt + 25))
                        if vis_list[k] >= 0.65 and conf_list[k] >= 0.60 and k not in occ_ok
                    ]
                    adj_oc = float(np.median(near_oc[:8])) if near_oc else med_all
                    occ_cc, occ_H, occ_vis = _try_partial_occ_hd(
                        hd_dec, ref_w, mk_w, H_occ_seed, Sr, Sr_inv, W, Hh,
                        adj_cc=adj_oc, use_color=allow_color, blur_sigma=blur_sigma,
                    )
                    cur_best_o = max(cc if Hn is not None else -1.0, conf_list[idx])
                    req_gain_o = 0.04 if (nxt not in occ_ok and cur_best_o >= 0.84) else 0.01
                    if occ_H is not None and (nxt in occ_ok or occ_cc > cur_best_o + req_gain_o):
                        allow_occ_b = True
                        H_ref_b = Hn if (Hn is not None and cc >= conf_list[idx]) else (Hs_list[idx] if conf_list[idx] >= 0.45 else None)
                        if H_ref_b is not None and cur_best_o >= 0.45 and (nxt not in occ_ok):
                            ec_b: dict = {}
                            ez_cur_b = _eval_edge_zncc_w(hd_dec, ref_w, mk_w, H_ref_b, Sr, ec_b)
                            ez_occ_b = _eval_edge_zncc_w(hd_dec, ref_w, mk_w, occ_H, Sr, ec_b)
                            allow_occ_b = (ez_cur_b < 0.42) and (ez_occ_b >= ez_cur_b + 0.02)
                        if allow_occ_b:
                            cc, Hn, vv = occ_cc, occ_H, occ_vis
                            partial_occ_frames += 1
                            used_occ_b = True

                # Respaldo v1.14 A (atrás): intro oscurecido con halo aditivo o humo denso (ej. NaughtyGirl f=136..195)
                dh_trig_b = (
                    max(0.72, min(0.86, float(np.percentile(hv_back, 75)) - 0.12 if len(hv_back) >= 8 else back_seed_thr + 0.02))
                    if med_all >= 0.78 else min(back_seed_thr + 0.02, max(0.35, med_all - 0.10))
                )
                if allow_color and med_all >= 0.78 and (not used_occ_b) and (not used_sil_b) and (nxt not in low_vis_ok) and (nxt not in sil_ok) and vis_list[nxt] >= 0.70 and (Hn is None or cc < dh_trig_b):
                    # Semilla suavizada (tendencia mediana en hasta 5F): evita que un rebote de 1 frame
                    # por humo invierta la pendiente de escala al encadenar hacia atrás.
                    H_dh_seed = H_seed
                    if nxt + 3 < n_done and all((nxt + kk) in seeded_ok for kk in range(1, 5) if nxt + kk < n_done):
                        k_hi = min(n_done - 1, nxt + 5)
                        k_span = k_hi - nxt
                        if k_span >= 3:
                            Hp_n = project_homography_local(H_nxt, piv_list[idx], "pos_scale")
                            Hp_k = project_homography_local(Hs_list[k_hi], piv_list[idx], "pos_scale")
                            sn_v = float(np.sqrt(max(abs(float(np.linalg.det(Hp_n[:2, :2]))), 1e-8)))
                            sk_v = float(np.sqrt(max(abs(float(np.linalg.det(Hp_k[:2, :2]))), 1e-8)))
                            sr_m = float(np.clip((sn_v / max(sk_v, 1e-6)) ** (1.0 / k_span), 0.96, 1.04))
                            tx_m = (float(Hp_n[0, 2] + sn_v * W * 0.5) - float(Hp_k[0, 2] + sk_v * W * 0.5)) / k_span
                            ty_m = (float(Hp_n[1, 2] + sn_v * Hh * 0.5) - float(Hp_k[1, 2] + sk_v * Hh * 0.5)) / k_span
                            s_new = sn_v * sr_m
                            px_new = float(Hp_n[0, 2] + sn_v * W * 0.5) + tx_m
                            py_new = float(Hp_n[1, 2] + sn_v * Hh * 0.5) + ty_m
                            H_dh_seed = np.array(
                                [[s_new, 0.0, px_new - s_new * W * 0.5], [0.0, s_new, py_new - s_new * Hh * 0.5], [0.0, 0.0, 1.0]],
                                dtype=np.float64,
                            )
                    dh_cc, dh_H, dh_vis = _try_dark_halo_hd(
                        hd_dec, ref_w, mk_w, H_dh_seed, H_nxt, Sr, Sr_inv, W, Hh,
                        piv_hd=piv_list[idx], motion=("similarity" if motion == "similarity" else "pos_scale"),
                        heavy_smoke=True, blur_sigma=blur_sigma,
                    )
                    cur_best_b = max(cc if Hn is not None else -1.0, conf_list[idx])
                    req_gain_b = 0.04 if cur_best_b >= 0.74 else 0.01
                    if dh_H is not None and dh_cc >= 0.70 and dh_cc > cur_best_b + req_gain_b:
                        allow_dh_b = True
                        H_ref_db = Hn if (Hn is not None and cc >= conf_list[idx]) else (Hs_list[idx] if conf_list[idx] >= 0.45 else None)
                        if H_ref_db is not None and cur_best_b >= 0.45:
                            ec_db: dict = {}
                            ez_cur_db = _eval_edge_zncc_w(hd_dec, ref_w, mk_w, H_ref_db, Sr, ec_db)
                            ez_dh_db = _eval_edge_zncc_w(hd_dec, ref_w, mk_w, dh_H, Sr, ec_db)
                            allow_dh_b = (ez_dh_db >= ez_cur_db + 0.015) or (ez_cur_db < 0.35 and ez_dh_db >= ez_cur_db - 0.02)
                        if allow_dh_b:
                            cc, Hn, vv = dh_cc, dh_H, dh_vis
                            dark_halo_frames += 1
                            used_dh_b = True

                # Respaldo v1.14 B (atrás): entrada parcial por borde ultra-baja visibilidad (ej. BoyWithLuv f=55..66)
                raw_try = (cc / (vv / 0.55)) if (Hn is not None and 0.0010 <= vv < 0.55) else cc
                if (not used_dh_b) and (not used_occ_b) and (not used_sil_b) and (nxt in low_vis_ok or vis_list[nxt] < 0.55) and (Hn is None or vv < 0.34 or raw_try < raw_seed_thr):
                    # Referencia local de ZNCC en el plato cercano (sin asumir 0.98 en thumbnails sin color grading)
                    near_cs = [
                        float(conf_list[k]) for k in range(nxt, min(n_done, nxt + 25))
                        if vis_list[k] >= 0.65 and conf_list[k] >= 0.50
                    ]
                    adj_cc_b = float(np.median(near_cs[:8])) if near_cs else med_all
                    lv_cc, lv_H, lv_vis = _try_low_vis_hd(
                        hd_dec, ref_w, mk_w, H_seed, Sr, Sr_inv, W, Hh,
                        adj_raw_cc=adj_cc_b, use_color=allow_color, blur_sigma=min(1.0, max(0.5, blur_sigma)),
                    )
                    if lv_H is not None and (Hn is None or raw_try < raw_seed_thr or lv_cc > cc + 0.005):
                        cc, Hn, vv = lv_cc, lv_H, lv_vis
                        low_vis_frames += 1
                        used_lv_b = True

                raw_cur_idx = _raw_vis_cc(idx)
                if Hn is not None and (used_lv_b or used_occ_b or used_sil_b or cc > conf_list[idx] + 0.01):
                    # Para `used_lv_b`, evitar degradar un frame parcial ya bueno con `vis >= 0.35`
                    if (not used_lv_b) or vis_list[idx] >= 0.90 or vis_list[idx] < 0.35 or raw_cur_idx < raw_seed_thr or cc > conf_list[idx] + 0.005:
                        Hs_list[idx] = Hn
                        conf_list[idx] = float(cc)
                        vis_list[idx] = float(vv)
                        fixed_back += 1
                        raw_new = (cc / (vv / 0.55)) if (0.0010 <= vv < 0.55) else cc
                        if used_lv_b:
                            low_vis_ok.add(idx)
                            seeded_ok.add(idx)
                        elif used_occ_b:
                            occ_ok.add(idx)
                            seeded_ok.add(idx)
                        elif used_sil_b:
                            sil_ok.add(idx)
                            seeded_ok.add(idx)
                        elif cc >= chain_floor or raw_new >= raw_seed_thr:
                            seeded_ok.add(idx)
                elif conf_list[idx] >= chain_floor or (vis_list[idx] >= 0.22 and _raw_vis_cc(idx) >= raw_seed_thr):
                    seeded_ok.add(idx)

    dt_tot = max(time.perf_counter() - t0, 1e-6)
    tot_ch = max(1, y_frames + rgb_frames)
    y_ratio = float(y_frames / tot_ch)
    med_y_margin = float(np.median(y_rgb_margins)) if y_rgb_margins else float(last_y_margin)
    track_meta = {
        "y_frames": int(y_frames),
        "rgb_frames": int(rgb_frames),
        "y_ratio": round(y_ratio, 3),
        "y_rgb_margin": round(med_y_margin, 3),
        "spotlight_frames": int(spotlight_frames),
        "robust_frames": int(robust_frames),
        "precision_frames": int(precision_frames),
        "dark_halo_frames": int(dark_halo_frames),
        "low_vis_frames": int(low_vis_frames),
        "partial_occ_frames": int(partial_occ_frames),
        "silhouette_frames": int(silhouette_frames),
        "sync_slips": int(sync_slips),
        "alpha_glitches": int(alpha_glitches),
        "sift_calls": int(sift_calls),
        "sift_edge_hits": int(sift_edge_hits),
        "sift_skipped": int(sift_skipped),
        "fixed_back": int(fixed_back),
        "track_fps": round(n_done / dt_tot, 1) if n_done > 0 else 0.0,
    }
    if n_done > 0:
        med_c = float(np.median(conf_list))
        show_thr = (
            compute_auto_conf_threshold(np.asarray(conf_list), np.asarray(vis_list), default=cfg.conf_threshold)
            if getattr(cfg, "auto_conf", False)
            else cfg.conf_threshold
        )
        bad_c = int(np.sum(np.asarray(conf_list) < show_thr))
        ch_stat = f"Y:{y_frames} / RGB:{rgb_frames}" if allow_color else f"Y:{y_frames}"
        recol_tag = " [recolored ref→Y]" if (allow_color and med_c < 0.95 and med_y_margin >= 0.08 and y_ratio >= 0.7) else ""
        spot_tag = f" | Per-coach spotlight: {spotlight_frames}" if spotlight_frames > 0 else ""
        rob_tag = f" | Robust IRLS: {robust_frames}" if robust_frames > 0 else ""
        prec_tag = f" | Precision mode: {precision_frames}" if precision_frames > 0 else ""
        dh_tag = f" | Dark/halo: {dark_halo_frames}" if dark_halo_frames > 0 else ""
        lv_tag = f" | Ultra-low edge: {low_vis_frames}" if low_vis_frames > 0 else ""
        po_tag = f" | Partial occlusion: {partial_occ_frames}" if partial_occ_frames > 0 else ""
        sil_tag = f" | Silhouette intro: {silhouette_frames}" if silhouette_frames > 0 else ""
        slp_tag = f" | Sync slips fixed: {sync_slips}" if sync_slips > 0 else ""
        ag_tag = f" | Flash alpha skipped: {alpha_glitches}" if alpha_glitches > 0 else ""
        sift_extra = []
        if sift_edge_hits > 0:
            sift_extra.append(f"{sift_edge_hits} Edge")
        if sift_skipped > 0:
            sift_extra.append(f"{sift_skipped} skipped")
        skip_txt = f" ({', '.join(sift_extra)})" if sift_extra else ""
        log(
            f"Tracking completed in {dt_tot:.1f}s ({n_done / dt_tot:.1f} fps) | "
            f"Median ZNCC {med_c:.4f} | Channels {ch_stat}{recol_tag}{spot_tag}{rob_tag}{prec_tag}{dh_tag}{lv_tag}{po_tag}{sil_tag}{slp_tag}{ag_tag} | Global SIFT: {sift_calls}{skip_txt} | "
            f"Backward recovered: {fixed_back} | Low-conf (<{show_thr:.2f}): {bad_c}"
        )

    confs = np.array(conf_list, dtype=np.float64) if conf_list else np.zeros((0,), dtype=np.float64)
    vis_arr = np.array(vis_list, dtype=np.float64) if vis_list else np.zeros((0,), dtype=np.float64)
    piv_arr = np.array(piv_list, dtype=np.float64) if piv_list else np.zeros((0, 2), dtype=np.float64)

    if motion == "pos_scale":
        arr2d = _homographies_to_transform_2d(Hs_list, W, Hh) if Hs_list else np.zeros((0, 3), dtype=np.float64)
        res_out = TrackResult(
            kind="transform_2d",
            fps=fps_fin,
            width=W,
            height=Hh,
            start_frame_ae=base_fin,
            raw_data=arr2d.copy(),
            data=arr2d.copy(),
            confidences=confs,
            mode_name=mode_lbl,
            video_target_path=cfg.video_target,
            video_ref_path=cfg.video_ref,
            start_target_sec=base_fin / fps_fin,
            start_ref_sec=base_ref / fps_ref,
            flip_ref_h=cfg.flip_ref_h,
            flip_ref_v=cfg.flip_ref_v,
            pivots=piv_arr,
            visibilities=vis_arr,
            auto_info=track_meta,
        )
        return res_out

    corners = (
        np.array([homography_to_corners(H, W, Hh) for H in Hs_list], dtype=np.float64)
        if Hs_list
        else np.zeros((0, 4, 2), dtype=np.float64)
    )
    res_out = TrackResult(
        kind="corner_pin_3d",
        fps=fps_fin,
        width=W,
        height=Hh,
        start_frame_ae=base_fin,
        raw_data=corners.copy(),
        data=corners.copy(),
        confidences=confs,
        mode_name=mode_lbl,
        video_target_path=cfg.video_target,
        video_ref_path=cfg.video_ref,
        start_target_sec=base_fin / fps_fin,
        start_ref_sec=base_ref / fps_ref,
        flip_ref_h=cfg.flip_ref_h,
        flip_ref_v=cfg.flip_ref_v,
        pivots=piv_arr,
        visibilities=vis_arr,
        auto_info=track_meta,
    )
    if collect_probes:
        res_out._probe_frames = probe_collector.export() if probe_collector is not None else []
        res_out._low_cache = low_cache
        res_out._rob_cache = rob_cache
    return res_out
