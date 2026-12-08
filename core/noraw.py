"""
Utilidades v1.12 para estabilización 2D sin video RAW (`stabilize_2d_noraw`):
- Métricas exactas de canal alfa multi-coach (piso sólido por componente, área, recortes de borde).
- Recorte ajustado al alfa con premultiplicación limpia para mejorar detección IA Pose en planos muy lejanos.
- Calibración multi-hueso resistente a escorzo (cuantil superior ponderado entre todos los coaches visibles).
- Validación automática del grosor de glow frente a huesos (rechaza halos shader no proporcionales al zoom).
- Detección de cortes duros por salto de silueta/escala y registro 2D pos+escala entre frames contiguos del corte.
- Reconciliación global de saltos de corte (mínimos cuadrados) + cierre morfológico 1D para saltos simultáneos.
"""

from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .filters import _savgol_1d
from .video_io import composite_alpha_bgr


# 12 segmentos anatómicos rígidos derivados de COCO-17 keypoints:
#   0: torso (mid_sh <-> mid_hip)
#   1: muslo izq (11 <-> 13)      2: muslo der (12 <-> 14)
#   3: tibia izq (13 <-> 15)      4: tibia der (14 <-> 16)
#   5: hombros (5 <-> 6)          6: caderas (11 <-> 12)
#   7: brazo izq (5 <-> 7)        8: brazo der (6 <-> 8)
#   9: antebrazo izq (7 <-> 9)   10: antebrazo der (8 <-> 10)
#  11: cabeza-cuello (head_mid <-> mid_sh)
N_BONES = 12
BONE_WEIGHTS = np.array(
    [2.6, 2.0, 2.0, 2.0, 2.0, 0.9, 0.7, 0.65, 0.65, 0.55, 0.55, 0.9],
    dtype=np.float64,
)

# Máscaras de bits para recorte en bordes del cuadro
CROP_TOP = 1
CROP_BOT = 2
CROP_LEFT = 4
CROP_RIGHT = 8


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Cuantil ponderado robusto en [0, 1] sobre arreglos 1D no vacíos."""
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    v = values[order]
    w = np.maximum(weights[order], 1e-9)
    cdf = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(float(np.clip(q, 0.0, 1.0)), cdf, v))


def extract_alpha_metrics(
    alpha_u8: np.ndarray,
    full_w: int,
    full_h: int,
    thresh: int = 140,
) -> Dict[str, object]:
    """
    Extrae métricas subpíxel del canal alfa en coordenadas de resolución completa (full_w x full_h).
    Usa el percentil 99.5 de Y por componente conectado para fijar la suela plantada sin ruido de borde.
    """
    ah, aw = alpha_u8.shape[:2]
    sx = full_w / float(max(aw, 1))
    sy = full_h / float(max(ah, 1))
    mask = alpha_u8 > int(thresh)
    cnt = int(np.count_nonzero(mask))
    total_px = float(max(aw * ah, 1))
    min_px = max(12, int(round(0.00015 * total_px)))
    if cnt < min_px:
        return {
            "active": False,
            "area_frac": 0.0,
            "bbox": (0.0, 0.0, 0.0, 0.0),
            "y_top": np.nan,
            "y_bot": np.nan,
            "bh": 0.0,
            "cx_mass": np.nan,
            "cx_mid": np.nan,
            "crop_flags": 0,
            "n_cc": 0,
        }

    ys, xs = np.where(mask)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    area_frac = cnt / total_px
    cx_mass = (float(xs.mean()) + 0.5) * sx

    margin = max(2, int(round(min(aw, ah) * 0.004)))
    crop_flags = 0
    if y1 <= margin:
        crop_flags |= CROP_TOP
    if y2 >= ah - 1 - margin:
        crop_flags |= CROP_BOT
    if x1 <= margin:
        crop_flags |= CROP_LEFT
    if x2 >= aw - 1 - margin:
        crop_flags |= CROP_RIGHT

    # Componentes conectados principales (coaches separados)
    nc, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    min_cc = max(18, int(round(0.0012 * total_px)))
    big = [k for k in range(1, nc) if int(stats[k, cv2.CC_STAT_AREA]) >= min_cc]
    big.sort(key=lambda k: float(cents[k][0]))

    if big:
        bots = []
        cxs = []
        for k in big:
            ty = int(stats[k, cv2.CC_STAT_TOP])
            th_k = int(stats[k, cv2.CC_STAT_HEIGHT])
            lx = int(stats[k, cv2.CC_STAT_LEFT])
            tw_k = int(stats[k, cv2.CC_STAT_WIDTH])
            sub = labels[ty : ty + th_k, lx : lx + tw_k] == k
            sy_k = np.where(sub)[0]
            if len(sy_k) > 0:
                bots.append((ty + float(np.percentile(sy_k, 99.4)) + 0.5) * sy)
            cxs.append((float(cents[k][0]) + 0.5) * sx)
        # El pie más bajo (mayor Y) fija el piso incluso si otro coach salta o patea
        y_bot = float(max(bots)) if bots else (float(np.percentile(ys, 99.5)) + 0.5) * sy
        cx_mid = float(np.mean(cxs))
    else:
        y_bot = (float(np.percentile(ys, 99.5)) + 0.5) * sy
        cx_mid = cx_mass

    y_top = (float(np.percentile(ys, 0.4)) + 0.5) * sy
    bh = max(0.0, (y2 - y1 + 1) * sy)
    return {
        "active": True,
        "area_frac": float(area_frac),
        "bbox": (x1 * sx, y1 * sy, (x2 + 1) * sx, (y2 + 1) * sy),
        "y_top": float(y_top),
        "y_bot": float(y_bot),
        "bh": float(bh),
        "cx_mass": float(cx_mass),
        "cx_mid": float(cx_mid),
        "crop_flags": int(crop_flags),
        "n_cc": int(len(big)),
    }


def crop_for_pose(
    bgr: np.ndarray,
    alpha_u8: Optional[np.ndarray] = None,
    pad_frac: float = 0.24,
    min_side: int = 128,
    bg_gray: int = 44,
    thresh: int = 64,
) -> Tuple[np.ndarray, int, int]:
    """
    Prepara un recorte limpio para YOLOv8-Pose:
    - Si hay alfa, premultiplica sobre gris neutro oscuro (elimina RGB basura en alfa=0).
    - Recorta al bbox unión del alfa + margen para que coaches pequeños (ej. 240 px)
      llenen la entrada del detector con alta nitidez.
    Devuelve (crop_bgr, x0, y0) en píxeles de `bgr`.
    """
    h, w = bgr.shape[:2]
    if alpha_u8 is None:
        return bgr, 0, 0

    ys, xs = np.where(alpha_u8 > int(thresh))
    if len(xs) < 16:
        clean = composite_alpha_bgr(bgr, alpha_u8, bg_color=(bg_gray, bg_gray, bg_gray))
        return clean, 0, 0

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw = x2 - x1
    bh = y2 - y1
    pad_x = max(16, int(round(max(bw, bh) * pad_frac)))
    pad_y = max(16, int(round(max(bw, bh) * pad_frac)))

    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    nw = max(min_side, bw + 2 * pad_x)
    nh = max(min_side, bh + 2 * pad_y)
    # Si el recorte ya cubre casi todo el cuadro, evitar overhead de sub-copia desigual
    if nw >= int(w * 0.92) and nh >= int(h * 0.92):
        return composite_alpha_bgr(bgr, alpha_u8, bg_color=(bg_gray, bg_gray, bg_gray)), 0, 0

    rx1 = max(0, int(round(cx - 0.5 * nw)))
    ry1 = max(0, int(round(cy - 0.5 * nh)))
    rx2 = min(w, rx1 + int(round(nw)))
    ry2 = min(h, ry1 + int(round(nh)))
    rx1 = max(0, rx2 - int(round(nw)))
    ry1 = max(0, ry2 - int(round(nh)))

    sub_bgr = bgr[ry1:ry2, rx1:rx2]
    sub_a = alpha_u8[ry1:ry2, rx1:rx2]
    return composite_alpha_bgr(sub_bgr, sub_a, bg_color=(bg_gray, bg_gray, bg_gray)), rx1, ry1


def extract_multicoach_pose(
    kps_xy: Optional[np.ndarray],
    kps_conf: Optional[np.ndarray],
    x0: float = 0.0,
    y0: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    alpha_u8: Optional[np.ndarray] = None,
    max_coaches: int = 6,
    min_kp_conf: float = 0.35,
) -> Dict[str, np.ndarray]:
    """
    Extrae huesos rígidos y anclas de hasta `max_coaches` personas detectadas (COCO-17),
    mapeadas a resolución completa y filtradas opcionalmente por la máscara alfa.
    """
    bones = np.full((max_coaches, N_BONES), np.nan, dtype=np.float32)
    bconf = np.zeros((max_coaches, N_BONES), dtype=np.float32)
    hip_xy = np.full((max_coaches, 2), np.nan, dtype=np.float32)
    ank_y = np.full((max_coaches,), np.nan, dtype=np.float32)
    knee_y = np.full((max_coaches,), np.nan, dtype=np.float32)
    head_y = np.full((max_coaches,), np.nan, dtype=np.float32)
    pconf = np.zeros((max_coaches,), dtype=np.float32)

    if kps_xy is None or len(kps_xy) == 0:
        return {
            "bones": bones, "bconf": bconf, "hip_xy": hip_xy,
            "ank_y": ank_y, "knee_y": knee_y, "head_y": head_y,
            "pconf": pconf, "n_det": np.int32(0),
        }

    kps_arr = np.asarray(kps_xy, dtype=np.float64)
    if kps_conf is None:
        kcf_arr = np.ones(kps_arr.shape[:2], dtype=np.float64)
    else:
        kcf_arr = np.asarray(kps_conf, dtype=np.float64)

    ah, aw = alpha_u8.shape[:2] if alpha_u8 is not None else (0, 0)
    pad_a = max(3, int(round(min(aw, ah) * 0.01))) if alpha_u8 is not None else 0

    candidates = []
    for p_idx in range(len(kps_arr)):
        kp = kps_arr[p_idx]
        kc = kcf_arr[p_idx]
        vis = kc >= min_kp_conf
        n_vis = int(np.count_nonzero(vis))
        if n_vis < 4:
            continue

        # Coordenadas en espacio de trabajo (alpha_u8) y resolución completa
        wx = kp[:, 0] + x0
        wy = kp[:, 1] + y0
        if alpha_u8 is not None:
            inside = 0
            for j in np.where(vis)[0]:
                ix = int(round(wx[j]))
                iy = int(round(wy[j]))
                if 0 <= ix < aw and 0 <= iy < ah:
                    y1a, y2a = max(0, iy - pad_a), min(ah, iy + pad_a + 1)
                    x1a, x2a = max(0, ix - pad_a), min(aw, ix + pad_a + 1)
                    if int(alpha_u8[y1a:y2a, x1a:x2a].max()) > 40:
                        inside += 1
            if inside < max(3, int(np.ceil(0.45 * n_vis))):
                continue

        fx = wx * sx
        fy = wy * sy
        fpts = np.stack([fx, fy], axis=1)
        mean_c = float(np.mean(kc[vis]))
        cx_p = float(np.mean(fx[vis]))
        span_p = float(np.max(fy[vis]) - np.min(fy[vis]))
        candidates.append((mean_c * max(span_p, 1.0), cx_p, mean_c, fpts, kc))

    # Quedarse con los `max_coaches` más fuertes y ordenar de izquierda a derecha
    candidates.sort(key=lambda t: t[0], reverse=True)
    candidates = candidates[:max_coaches]
    candidates.sort(key=lambda t: t[1])

    def _pair_bone(fpts, kc, i1, i2):
        c1, c2 = float(kc[i1]), float(kc[i2])
        if c1 >= min_kp_conf and c2 >= min_kp_conf:
            d = float(np.linalg.norm(fpts[i1] - fpts[i2]))
            if d > 2.0:
                return d, min(c1, c2)
        return np.nan, 0.0

    for k, (_, _, mean_c, fpts, kc) in enumerate(candidates):
        pconf[k] = mean_c
        sh_ok = [i for i in (5, 6) if kc[i] >= min_kp_conf]
        hp_ok = [i for i in (11, 12) if kc[i] >= min_kp_conf]
        kn_ok = [i for i in (13, 14) if kc[i] >= min_kp_conf]
        an_ok = [i for i in (15, 16) if kc[i] >= min_kp_conf]
        hd_ok = [i for i in (0, 1, 2, 3, 4) if kc[i] >= min_kp_conf]

        if hp_ok:
            hpt = np.mean(fpts[hp_ok], axis=0)
            hip_xy[k] = hpt
        else:
            vis = kc >= min_kp_conf
            hip_xy[k] = np.mean(fpts[vis], axis=0)

        if an_ok:
            ank_y[k] = float(np.max(fpts[an_ok, 1]))
        if kn_ok:
            knee_y[k] = float(np.max(fpts[kn_ok, 1]))
        if hd_ok:
            head_y[k] = float(np.min(fpts[hd_ok, 1]))

        # 0: torso (requiere ambos lados para máxima precisión, o un lado si está de perfil)
        if sh_ok and hp_ok:
            if len(sh_ok) == 2 and len(hp_ok) == 2:
                sh_m = 0.5 * (fpts[5] + fpts[6])
                hp_m = 0.5 * (fpts[11] + fpts[12])
                d_t = float(np.linalg.norm(sh_m - hp_m))
                c_t = float(min(kc[5], kc[6], kc[11], kc[12]))
            else:
                # Emparejar mismo lado cuando falta uno
                if 5 in sh_ok and 11 in hp_ok:
                    d_t = float(np.linalg.norm(fpts[5] - fpts[11]))
                    c_t = float(min(kc[5], kc[11])) * 0.85
                elif 6 in sh_ok and 12 in hp_ok:
                    d_t = float(np.linalg.norm(fpts[6] - fpts[12]))
                    c_t = float(min(kc[6], kc[12])) * 0.85
                else:
                    sh_m = np.mean(fpts[sh_ok], axis=0)
                    hp_m = np.mean(fpts[hp_ok], axis=0)
                    d_t = float(np.linalg.norm(sh_m - hp_m))
                    c_t = float(min(np.min(kc[sh_ok]), np.min(kc[hp_ok]))) * 0.70
            if d_t > 3.0:
                bones[k, 0] = d_t
                bconf[k, 0] = c_t

        direct = [
            (1, 11, 13), (2, 12, 14),
            (3, 13, 15), (4, 14, 16),
            (5, 5, 6),   (6, 11, 12),
            (7, 5, 7),   (8, 6, 8),
            (9, 7, 9),   (10, 8, 10),
        ]
        for bi, i1, i2 in direct:
            d, c = _pair_bone(fpts, kc, i1, i2)
            bones[k, bi] = d
            bconf[k, bi] = c

        # 11: cabeza-cuello
        if hd_ok and len(sh_ok) == 2:
            hd_m = np.mean(fpts[hd_ok], axis=0)
            sh_m = 0.5 * (fpts[5] + fpts[6])
            d_h = float(np.linalg.norm(hd_m - sh_m))
            if d_h > 2.0:
                bones[k, 11] = d_h
                bconf[k, 11] = float(min(np.mean(kc[hd_ok]), kc[5], kc[6]))

    return {
        "bones": bones,
        "bconf": bconf,
        "hip_xy": hip_xy,
        "ank_y": ank_y,
        "knee_y": knee_y,
        "head_y": head_y,
        "pconf": pconf,
        "n_det": np.int32(len(candidates)),
    }


def align_cut_silhouette_2d(
    alpha_prev: np.ndarray,
    alpha_cur: np.ndarray,
    full_w: int,
    full_h: int,
    work_w: int = 320,
) -> Tuple[float, float, float, float]:
    """
    Alinea dos máscaras alfa contiguas separadas por un corte duro de cámara (~40 ms):
    encuentra (s_ratio, dx_full, dy_full, corr) tal que:
        x_cur ≈ cx_full + s_ratio * (x_prev - cx_full) + dx_full
        y_cur ≈ cy_full + s_ratio * (y_prev - cy_full) + dy_full
    Es decir, s_ratio = scale_cur / scale_prev (> 1 si la cámara se acercó en `cur`).
    """
    ah, aw = alpha_prev.shape[:2]
    tw = min(int(work_w), aw)
    th = max(16, int(round(tw * ah / float(max(aw, 1)))))
    a0 = cv2.resize(alpha_prev, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    a1 = cv2.resize(alpha_cur, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    m0 = a0 > 0.5
    m1 = a1 > 0.5
    cnt0, cnt1 = int(np.count_nonzero(m0)), int(np.count_nonzero(m1))
    if cnt0 < 20 or cnt1 < 20:
        return 1.0, 0.0, 0.0, 0.0

    ys0, xs0 = np.where(m0)
    ys1, xs1 = np.where(m1)
    s_init = float(np.clip(np.sqrt(cnt1 / float(cnt0)), 0.25, 4.0))
    cx0, cy0 = float(xs0.mean()), float(ys0.mean())
    cx1, cy1 = float(xs1.mean()), float(ys1.mean())

    # Suavizado ligero para que la correlación/ECC tenga cuenca amplia y suave
    b0 = cv2.GaussianBlur(a0, (5, 5), 1.2)
    b1 = cv2.GaussianBlur(a1, (5, 5), 1.2)
    norm1 = float(np.sqrt(np.sum(b1 * b1))) + 1e-6

    def _eval(s: float, tx: float, ty: float) -> float:
        M = np.array([[s, 0.0, tx], [0.0, s, ty]], dtype=np.float32)
        w0 = cv2.warpAffine(b0, M, (tw, th), flags=cv2.INTER_LINEAR, borderValue=0.0)
        n0 = float(np.sqrt(np.sum(w0 * w0))) + 1e-6
        return float(np.sum(w0 * b1)) / (n0 * norm1)

    best_s = s_init
    best_tx = cx1 - best_s * cx0
    best_ty = cy1 - best_s * cy0
    best_c = _eval(best_s, best_tx, best_ty)

    # Búsqueda gruesa -> fina en (log_s, dx_c, dy_c) en torno al centroide
    for step_s, step_p in ((0.06, 4.0), (0.02, 1.5), (0.006, 0.5)):
        improved = True
        iters = 0
        while improved and iters < 6:
            improved = False
            iters += 1
            cur_s, cur_tx, cur_ty = best_s, best_tx, best_ty
            cur_cx = cur_tx + cur_s * cx0
            cur_cy = cur_ty + cur_s * cy0
            for ds in (-step_s, 0.0, step_s):
                ns = float(np.clip(cur_s * np.exp(ds), 0.25, 4.0))
                for dx in (-step_p, 0.0, step_p):
                    for dy in (-step_p, 0.0, step_p):
                        if ds == 0.0 and dx == 0.0 and dy == 0.0:
                            continue
                        ntx = (cur_cx + dx) - ns * cx0
                        nty = (cur_cy + dy) - ns * cy0
                        sc = _eval(ns, ntx, nty)
                        if sc > best_c + 1e-5:
                            best_c = sc
                            best_s, best_tx, best_ty = ns, ntx, nty
                            improved = True

    sx = full_w / float(tw)
    sy = full_h / float(th)
    cx_f, cy_f = full_w * 0.5, full_h * 0.5
    # Convertir p_cur = best_s * p_prev + (best_tx, best_ty) al pivote (cx_f, cy_f)
    dx_full = (best_tx * sx) + (best_s - 1.0) * cx_f
    dy_full = (best_ty * sy) + (best_s - 1.0) * cy_f
    return float(best_s), float(dx_full), float(dy_full), float(best_c)


def calibrate_multibone_scale(
    bones: np.ndarray,
    bconf: np.ndarray,
    alpha_bh: Optional[np.ndarray] = None,
    alpha_valid: Optional[np.ndarray] = None,
    crop_mask: Optional[np.ndarray] = None,
    min_conf: float = 0.40,
    quantile: float = 0.72,
    n_iters: int = 3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Calibra proporciones canónicas `r_j` sin escorzo y estima la altura corporal `body_h(t)`
    a partir de múltiples coaches y 12 huesos rígidos por coach.

    Propiedad clave: un hueso rígido proyectado en 2D cumple l_{k,j}(t) <= s(t) * L_j;
    usar el cuantil superior ponderado (`q=0.72`) con rechazo de atípicos elimina tanto el
    escorzo (agachadas, patadas, giros) como errores puntuales de keypoint en YOLO.

    Devuelve (body_h[N], scale_conf[N], bone_ratios[12]).
    """
    n, mc, nb = bones.shape
    assert nb == N_BONES
    b = bones.astype(np.float64)
    c = bconf.astype(np.float64)
    valid_b = np.isfinite(b) & (b > 2.0) & (c >= min_conf)

    # Semilla inicial s0(t): torso medio > alpha_bh no recortado > longitud media de muslo/tibia
    s0 = np.full(n, np.nan, dtype=np.float64)
    has_alpha = alpha_bh is not None and alpha_valid is not None
    uncrop = np.ones(n, dtype=bool) if crop_mask is None else (~np.asarray(crop_mask, dtype=bool))

    for i in range(n):
        if has_alpha and alpha_valid[i] and uncrop[i] and alpha_bh[i] > 20.0:
            s0[i] = float(alpha_bh[i])
        else:
            tv = b[i, :, 0][valid_b[i, :, 0]]
            if len(tv) > 0:
                s0[i] = float(np.median(tv)) * 3.1

    # Si no hubo alfa ni torso en casi ningún frame, usar cualquier hueso válido
    if np.count_nonzero(np.isfinite(s0)) < max(3, int(0.05 * n)):
        for i in range(n):
            vv = b[i][valid_b[i]]
            if len(vv) > 0:
                s0[i] = float(np.percentile(vv, 75)) * 4.0

    # Proporciones anatómicas aproximadas de respaldo (como fracción de altura total)
    fallback_r = np.array(
        [0.31, 0.23, 0.23, 0.22, 0.22, 0.22, 0.14, 0.16, 0.16, 0.14, 0.14, 0.14],
        dtype=np.float64,
    )
    ratios = fallback_r.copy()
    s_cur = s0.copy()

    for it in range(max(1, int(n_iters))):
        # Paso A: calibrar razón canónica r_j = p80(l_{k,j} / s_cur) en frames válidos
        cal_ok = np.isfinite(s_cur) & (s_cur > 15.0)
        if np.count_nonzero(cal_ok & uncrop) >= max(10, int(0.10 * n)):
            cal_ok = cal_ok & uncrop

        for j in range(nb):
            vm = valid_b[cal_ok, :, j]
            if np.count_nonzero(vm) >= 8:
                vals = b[cal_ok, :, j][vm] / np.repeat(s_cur[cal_ok][:, None], mc, axis=1)[vm]
                # Filtrar atípicos extremos en iteraciones > 0
                if it > 0 and ratios[j] > 1e-4:
                    inlier = (vals >= 0.42 * ratios[j]) & (vals <= 1.50 * ratios[j])
                    if np.count_nonzero(inlier) >= 8:
                        vals = vals[inlier]
                # Percentil 80: captura la longitud frontal sin escorzo evitando picos de ruido
                ratios[j] = float(np.clip(np.percentile(vals, 80.0), 0.04, 0.80))

        # Paso B: estimar s_cur(t) por cuantil superior ponderado de l_{k,j}(t) / r_j
        s_next = np.full(n, np.nan, dtype=np.float64)
        conf_next = np.zeros(n, dtype=np.float64)
        w_base = np.broadcast_to(BONE_WEIGHTS[None, :], (mc, nb))

        for i in range(n):
            vm = valid_b[i]
            m_cnt = int(np.count_nonzero(vm))
            if m_cnt == 0:
                continue
            ests = b[i][vm] / ratios[np.where(vm)[1]]
            ws = w_base[vm] * c[i][vm]
            if m_cnt >= 4:
                med_e = float(np.median(ests))
                keep = (ests >= 0.42 * med_e) & (ests <= 1.48 * med_e)
                if np.count_nonzero(keep) >= 2:
                    ests = ests[keep]
                    ws = ws[keep]
            # Si hay muy pocos huesos (<3), usar mediana conservadora en vez de cuantil alto
            q_eff = quantile if len(ests) >= 4 else 0.55
            s_next[i] = _weighted_quantile(ests, ws, q_eff)
            mean_bc = float(np.mean(c[i][vm]))
            cov_fac = min(1.0, len(ests) / 6.0)
            conf_next[i] = float(np.clip(mean_bc * (0.45 + 0.55 * cov_fac), 0.0, 1.0))

        # Normalizar escala global a unidades de altura corporal real (px)
        ok_s = np.isfinite(s_next) & (s_next > 15.0)
        if np.any(ok_s):
            if has_alpha:
                ov = ok_s & alpha_valid & uncrop & (alpha_bh > 20.0)
                if np.count_nonzero(ov) >= 3:
                    fac = float(np.median(alpha_bh[ov] / s_next[ov]))
                else:
                    fac = float(ratios[0]) * 3.1
            else:
                fac = float(ratios[0]) * 3.1
            fac = float(np.clip(fac, 0.2, 5.0))
            s_next[ok_s] *= fac
            ratios /= max(fac, 1e-6)
        s_cur = s_next

    return s_cur, conf_next, ratios


def validate_glow_vs_bones(
    glow_w: np.ndarray,
    glow_conf: np.ndarray,
    bone_h: np.ndarray,
    pose_conf: np.ndarray,
    min_corr: float = 0.82,
    min_slope: float = 0.75,
) -> Tuple[bool, float, float, float]:
    """
    Verifica si el grosor del glow varía lineal y fielmente con el tamaño real del coach (huesos).
    En shaders con contorno fijo, inverso o ruidoso/sub-lineal (ej. corr=+0.67, slope=+0.65),
    devuelve False para evitar sesgo de escala y jitter en modo híbrido.
    Retorna (es_valido, corr_pearson, pendiente_log, rango_zoom_log).
    """
    g = np.asarray(glow_w, dtype=np.float64)
    gc = np.asarray(glow_conf, dtype=np.float64)
    h = np.asarray(bone_h, dtype=np.float64)
    pc = np.asarray(pose_conf, dtype=np.float64)

    vm = np.isfinite(g) & np.isfinite(h) & (g > 1.2) & (h > 20.0) & (gc >= 0.25) & (pc >= 0.40)
    if int(np.count_nonzero(vm)) < 12:
        return False, 0.0, 0.0, 0.0

    lg = np.log(g[vm])
    lh = np.log(h[vm])
    zoom_span = float(np.percentile(lh, 95) - np.percentile(lh, 5))
    sg = float(np.std(lg))
    sh = float(np.std(lh))

    if zoom_span < 0.14 or sh < 1e-4:
        # Plano casi estático: aceptar glow solo si no fluctúa salvajemente más que los huesos
        ok_flat = sg <= max(0.08, 1.8 * sh)
        return bool(ok_flat), 0.0, 0.0, zoom_span

    if sg < 1e-4:
        return False, 0.0, 0.0, zoom_span

    cov = float(np.mean((lg - lg.mean()) * (lh - lh.mean())))
    corr = cov / (sg * sh)
    slope = cov / (sh * sh)
    is_valid = (corr >= min_corr) and (min_slope <= slope <= 2.2)
    return bool(is_valid), float(corr), float(slope), float(zoom_span)


def detect_noraw_cuts(
    log_bone_h: np.ndarray,
    sqrt_area: Optional[np.ndarray] = None,
    y_bot: Optional[np.ndarray] = None,
    cx: Optional[np.ndarray] = None,
    height: int = 1080,
    width: int = 1920,
    min_gap: int = 3,
) -> List[int]:
    """
    Detecta cortes duros reales de cámara (índices `c` donde el salto ocurre entre c-1 y c).
    Cuando existe alfa limpio, `|Δ log(sqrt(area))| > 0.12` separa cortes reales de brazos alzados
    con más de 5× de margen.
    """
    n = len(log_bone_h)
    if n < 3:
        return []

    score = np.zeros(n - 1, dtype=np.float64)
    hit = np.zeros(n - 1, dtype=bool)

    if sqrt_area is not None:
        sa = np.asarray(sqrt_area, dtype=np.float64)
        ok = np.isfinite(sa[:-1]) & np.isfinite(sa[1:]) & (sa[:-1] > 1e-4) & (sa[1:] > 1e-4)
        dlsa = np.zeros(n - 1, dtype=np.float64)
        dlsa[ok] = np.abs(np.log(sa[1:][ok] / sa[:-1][ok]))
        hit |= ok & (dlsa > 0.12)
        score = np.maximum(score, dlsa / 0.12)
        if y_bot is not None:
            yb = np.asarray(y_bot, dtype=np.float64)
            oky = ok & np.isfinite(yb[:-1]) & np.isfinite(yb[1:])
            dyb = np.zeros(n - 1, dtype=np.float64)
            dyb[oky] = np.abs(yb[1:][oky] - yb[:-1][oky])
            # Salto brusco de piso acompañado de cambio de área (evita confundir entrada de un pie)
            hit |= oky & ((dyb > 0.045 * height) & (dlsa > 0.05) | (dyb > 0.085 * height))
            score = np.maximum(score, dyb / max(0.055 * height, 1.0))
        if cx is not None:
            cx_a = np.asarray(cx, dtype=np.float64)
            okx = ok & np.isfinite(cx_a[:-1]) & np.isfinite(cx_a[1:])
            dcx = np.zeros(n - 1, dtype=np.float64)
            dcx[okx] = np.abs(cx_a[1:][okx] - cx_a[:-1][okx])
            hit |= okx & (dcx > 0.060 * width)
            score = np.maximum(score, dcx / max(0.060 * width, 1.0))
    else:
        ok = np.isfinite(log_bone_h[:-1]) & np.isfinite(log_bone_h[1:])
        dlb = np.zeros(n - 1, dtype=np.float64)
        dlb[ok] = np.abs(log_bone_h[1:][ok] - log_bone_h[:-1][ok])
        hit |= ok & (dlb > 0.18)
        score = np.maximum(score, dlb / 0.18)
        if y_bot is not None:
            yb = np.asarray(y_bot, dtype=np.float64)
            oky = np.isfinite(yb[:-1]) & np.isfinite(yb[1:])
            dyb = np.zeros(n - 1, dtype=np.float64)
            dyb[oky] = np.abs(yb[1:][oky] - yb[:-1][oky])
            hit |= oky & (dyb > 0.075 * height)
            score = np.maximum(score, dyb / max(0.075 * height, 1.0))
        if cx is not None:
            cx_a = np.asarray(cx, dtype=np.float64)
            okx = np.isfinite(cx_a[:-1]) & np.isfinite(cx_a[1:])
            dcx = np.zeros(n - 1, dtype=np.float64)
            dcx[okx] = np.abs(cx_a[1:][okx] - cx_a[:-1][okx])
            hit |= okx & (dcx > 0.080 * width)
            score = np.maximum(score, dcx / max(0.080 * width, 1.0))

    raw = np.where(hit)[0] + 1
    if len(raw) == 0:
        return []

    # Agrupar índices contiguos dentro de `min_gap` conservando el de mayor salto
    grouped: List[int] = []
    best_c = int(raw[0])
    best_sc = float(score[best_c - 1])
    for r in raw[1:]:
        ri = int(r)
        sc = float(score[ri - 1])
        if ri - best_c <= min_gap:
            if sc > best_sc:
                best_c, best_sc = ri, sc
        else:
            grouped.append(best_c)
            best_c, best_sc = ri, sc
    grouped.append(best_c)
    return grouped


def _rolling_extrema_1d(arr: np.ndarray, radius: int, mode: str) -> np.ndarray:
    """Máximo o mínimo móvil 1D con padding por borde (O(N * (2r+1)), exacto para r pequeño)."""
    n = len(arr)
    if radius <= 0 or n <= 1:
        return arr.copy()
    r = min(int(radius), n - 1)
    pad = np.pad(arr, r, mode="edge")
    # Vista deslizante sin copias pesadas
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * r + 1)
    return np.max(win, axis=1) if mode == "max" else np.min(win, axis=1)


def bridge_simultaneous_jumps(
    y_bot: np.ndarray,
    body_h: np.ndarray,
    cuts: List[int],
    radius: int = 7,
    max_jump_frac: float = 0.22,
) -> np.ndarray:
    """
    Cierre morfológico 1D (max móvil -> min móvil) en coordenadas Y-abajo dentro de cada plano.
    - Exacto en rampas lineales (paneos/zooms suaves).
    - Puenta saltos simultáneos breves (<= ~0.55 s) donde `y_bot` sube momentáneamente.
    - Limita la corrección máxima a `max_jump_frac * body_h` para no aplanar booms reales extremos.
    """
    out = np.asarray(y_bot, dtype=np.float64).copy()
    bh = np.asarray(body_h, dtype=np.float64)
    n = len(out)
    if n < 5 or radius <= 0:
        return out

    bounds = [0] + [c for c in cuts if 0 < c < n] + [n]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        seg = out[b0:b1]
        if len(seg) < 5:
            continue
        dil = _rolling_extrema_1d(seg, radius, "max")
        closed = _rolling_extrema_1d(dil, radius, "min")
        delta = np.maximum(0.0, closed - seg)
        cap = np.maximum(20.0, float(max_jump_frac) * np.maximum(bh[b0:b1], 80.0))
        out[b0:b1] = seg + np.minimum(delta, cap)
    return out


def _interp_segment_1d(vals: np.ndarray, valid: np.ndarray, cuts: List[int]) -> np.ndarray:
    """Interpola linealmente valores inválidos dentro de cada plano sin cruzar cortes duros."""
    out = np.asarray(vals, dtype=np.float64).copy()
    vm = np.asarray(valid, dtype=bool) & np.isfinite(out)
    n = len(out)
    if n == 0:
        return out
    if not np.any(vm):
        return np.zeros(n, dtype=np.float64)

    bounds = [0] + [c for c in cuts if 0 < c < n] + [n]
    g_med = float(np.median(out[vm]))
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        sm = vm[b0:b1]
        if np.all(sm):
            continue
        if not np.any(sm):
            # Si todo un micro-plano carece de mediciones, usar borde global más cercano
            out[b0:b1] = g_med
            continue
        xs = np.arange(b1 - b0, dtype=np.float64)
        idx = np.where(sm)[0]
        out[b0:b1] = np.interp(xs, idx.astype(np.float64), out[b0:b1][idx])
    return out


def _smooth_segments_1d(arr: np.ndarray, win: int, cuts: List[int], polyorder: int = 2) -> np.ndarray:
    """Aplica Savitzky-Golay 1D de forma independiente dentro de cada plano."""
    out = np.asarray(arr, dtype=np.float64).copy()
    n = len(out)
    if win < 5 or n < 5:
        return out
    bounds = [0] + [c for c in cuts if 0 < c < n] + [n]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        m = b1 - b0
        if m >= 5:
            wm = min(int(win), m if (m % 2 == 1) else (m - 1))
            if wm >= 5:
                out[b0:b1] = _savgol_1d(out[b0:b1], wm, min(polyorder, wm - 2))
    return out


def _reconcile_cut_offsets(
    log_s: np.ndarray,
    seg_conf: np.ndarray,
    cuts: List[int],
    cut_log_ratios: Dict[int, Tuple[float, float]],
    taper_frames: int = 64,
) -> np.ndarray:
    """
    Reconcilia exactamente la continuidad de escala en cada corte duro `c` usando una rampa
    coseno C1 local (disjunta entre cortes vecinos, <= mitad de cada plano).
    Ventaja frente a un desplazamiento constante por plano: logra ~0% de salto en cada corte
    SIN propagar errores locales de borde al resto del plano ni introducir deriva global.
    """
    n = len(log_s)
    valid_cuts = [int(c) for c in cuts if 0 < int(c) < n]
    if not valid_cuts or not cut_log_ratios:
        return log_s.copy()

    bounds = [0] + valid_cuts + [n]
    out = log_s.copy()
    w_max = max(4, int(taper_frames))

    for k, c in enumerate(valid_cuts):
        info = cut_log_ratios.get(c)
        if info is None:
            continue
        r_obs, w_cut = info
        if not np.isfinite(r_obs) or w_cut <= 0.0:
            continue
        err = float(r_obs) - float(out[c] - out[c - 1])
        # Limitar discrepancias extremas (> +-28%) por si cambia el número de personas o el plano
        err = float(np.clip(err, -0.28, 0.28))
        # Peso relativo según longitud/confianza de ambos lados (reparto 50/50 equilibrado por defecto)
        len_l = c - bounds[k]
        len_r = bounds[k + 2] - c
        wl = min(w_max, len_l if k == 0 else max(1, len_l // 2))
        wr = min(w_max, len_r if (k == len(valid_cuts) - 1) else max(1, len_r // 2))
        # Ponderar la corrección en función de la confianza del registro del corte
        blend = float(np.clip(w_cut / 1.5, 0.0, 1.0))
        eff_err = err * blend
        c_l = float(np.clip(np.mean(seg_conf[max(0, c - 8) : c]), 0.15, 1.0))
        c_r = float(np.clip(np.mean(seg_conf[c : min(n, c + 8)]), 0.15, 1.0))
        frac_r = float(np.clip(c_l / (c_l + c_r), 0.30, 0.70))
        frac_l = 1.0 - frac_r

        if wl >= 2:
            u = np.arange(wl, dtype=np.float64) / float(wl)
            tap = 0.5 * (1.0 + np.cos(np.pi * u))
            out[c - 1 - np.arange(wl)] -= frac_l * eff_err * tap
        elif wl == 1:
            out[c - 1] -= frac_l * eff_err
        if wr >= 2:
            u = np.arange(wr, dtype=np.float64) / float(wr)
            tap = 0.5 * (1.0 + np.cos(np.pi * u))
            out[c + np.arange(wr)] += frac_r * eff_err * tap
        elif wr == 1:
            out[c] += frac_r * eff_err

    return out


def _reconcile_cut_positions(
    out_data: np.ndarray,
    cuts: List[int],
    cut_align: Dict[int, Tuple[float, float, float, float]],
    taper_x: int = 36,
    taper_y: int = 12,
    max_shift_px: float = 95.0,
) -> np.ndarray:
    """
    Aplica la misma rampa coseno C1 local a `px, py` en cada corte duro usando `(s_r, dx, dy)`
    del registro entre siluetas contiguas (~40 ms), eliminando el pequeño salto lateral/vertical
    inducido por suavizar cada plano por separado sin desplazar el resto del plano.
    """
    n = len(out_data)
    valid_cuts = [int(c) for c in cuts if 0 < int(c) < n]
    if not valid_cuts or not cut_align:
        return out_data

    bounds = [0] + valid_cuts + [n]
    res = out_data.copy()
    for k, c in enumerate(valid_cuts):
        info = cut_align.get(c)
        if info is None:
            continue
        sr, dxf, dyf, corr_c = info
        if not (np.isfinite(sr) and np.isfinite(dxf) and np.isfinite(dyf)) or corr_c < 0.72:
            continue
        sc_c = float(res[c, 2]) / 100.0
        # p_out(c) - p_out(c-1) = (P_c + sc_c * d_f) - P_{c-1} (cuando sc_c * sr ≈ sc_{c-1})
        ex = float(res[c - 1, 0] - (res[c, 0] + sc_c * dxf))
        ey = float(res[c - 1, 1] - (res[c, 1] + sc_c * dyf))
        if abs(ex) > max_shift_px or abs(ey) > max_shift_px:
            continue
        blend = float(np.clip((corr_c - 0.70) / 0.20, 0.0, 1.0))
        len_l = c - bounds[k]
        len_r = bounds[k + 2] - c
        for col, err, tmax in ((0, ex * blend, taper_x), (1, ey * blend, taper_y)):
            if abs(err) < 0.25 or tmax < 2:
                continue
            wl = min(int(tmax), len_l if k == 0 else max(1, len_l // 2))
            wr = min(int(tmax), len_r if (k == len(valid_cuts) - 1) else max(1, len_r // 2))
            if wl >= 2:
                u = np.arange(wl, dtype=np.float64) / float(wl)
                res[c - 1 - np.arange(wl), col] -= 0.5 * err * 0.5 * (1.0 + np.cos(np.pi * u))
            elif wl == 1:
                res[c - 1, col] -= 0.5 * err
            if wr >= 2:
                u = np.arange(wr, dtype=np.float64) / float(wr)
                res[c + np.arange(wr), col] += 0.5 * err * 0.5 * (1.0 + np.cos(np.pi * u))
            elif wr == 1:
                res[c, col] += 0.5 * err
    return res


def _fuse_bone_and_area_log_scale(
    log_bone_sm: np.ndarray,
    bone_conf: np.ndarray,
    sqrt_area: np.ndarray,
    n_cc: np.ndarray,
    crop_mask: np.ndarray,
    cuts: List[int],
    fps: float,
) -> np.ndarray:
    """
    Filtro complementario en espacio log:
    - Baja frecuencia (`win ~ 2.4 s`): `log_bone_sm` (inmune a cruces/solapes `n_cc==1`, agachadas y giros).
    - Alta/media frecuencia (`win ~ 0.45 s`): `log(sqrt_area)` (ruido ~0.5% en alfa limpio no recortado),
      solo cuando `n_cc` es constante y el frame no está recortado.
    Esto captura zooms rápidos suaves (ej. post-corte `f=2333..2365`) sin jitter de YOLO ni falsos zooms por solape.
    """
    n = len(log_bone_sm)
    out = log_bone_sm.copy()
    sa = np.asarray(sqrt_area, dtype=np.float64)
    ncc = np.asarray(n_cc, dtype=np.int32)
    uncrop = ~np.asarray(crop_mask, dtype=bool)
    win_fast = max(5, int(round(fps * 0.44)) | 1)
    win_slow = max(15, int(round(fps * 2.40)) | 1)

    bounds = [0] + [c for c in cuts if 0 < c < n] + [n]
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        m = b1 - b0
        if m < 7:
            continue
        seg_sa = sa[b0:b1]
        seg_lb = log_bone_sm[b0:b1]
        seg_uc = uncrop[b0:b1] & np.isfinite(seg_sa) & (seg_sa > 1e-4)
        if int(np.count_nonzero(seg_uc)) < max(6, int(0.4 * m)):
            continue

        # Detectar `n_cc` dominante del plano (ej. 2 en dúo); el solape temporal (1) reduce el área
        dom_cc = int(np.median(ncc[b0:b1][seg_uc]))
        clean_a = seg_uc & ((ncc[b0:b1] == dom_cc) if dom_cc >= 1 else True)
        if int(np.count_nonzero(clean_a)) < max(6, int(0.35 * m)):
            continue

        log_a = np.log(np.maximum(seg_sa, 1e-6))
        # Interpolar `log_a` sobre frames brevemente solapados/recortados antes de filtrar
        xs = np.arange(m, dtype=np.float64)
        idx = np.where(clean_a)[0]
        log_a_i = np.interp(xs, idx.astype(np.float64), log_a[idx])

        wf = min(win_fast, m if (m % 2 == 1) else (m - 1))
        la_fast = _savgol_1d(log_a_i, wf, 2) if wf >= 5 else log_a_i

        # Razón lenta `log_bone - log_area` (absorbe giros de cuerpo / poses anchas)
        diff = seg_lb - la_fast
        ws = min(win_slow, m if (m % 2 == 1) else (m - 1))
        diff_slow = _savgol_1d(diff, ws, 1 if ws < 15 else 2) if ws >= 5 else np.full(m, np.median(diff))
        fused = la_fast + diff_slow

        # Mezclar suavemente hacia `seg_lb` en tramos donde `clean_a` es False (solape largo o recorte)
        w_a = clean_a.astype(np.float64)
        if not np.all(clean_a):
            k_w = max(5, int(round(fps * 0.40)) | 1)
            k_w = min(k_w, m if (m % 2 == 1) else (m - 1))
            pad_w = np.pad(w_a, k_w // 2, mode="edge")
            w_a = np.convolve(pad_w, np.ones(k_w) / float(k_w), mode="valid")
        # Mezcla equilibrada: 65% alfa complementario + 35% hueso suavizado en frames limpios
        alpha_blend = 0.65 * w_a
        out[b0:b1] = alpha_blend * fused + (1.0 - alpha_blend) * seg_lb
    return out


def solve_noraw_trajectory(
    width: int,
    height: int,
    fps: float,
    bones: np.ndarray,
    bconf: np.ndarray,
    hip_xy: np.ndarray,
    ank_y: np.ndarray,
    knee_y: np.ndarray,
    pconf: np.ndarray,
    anchor_mode: str = "floor",
    scale_mode: str = "hybrid",
    respect_cuts: bool = True,
    conf_threshold: float = 0.40,
    glow_w: Optional[np.ndarray] = None,
    glow_conf: Optional[np.ndarray] = None,
    alpha_active: Optional[np.ndarray] = None,
    alpha_area: Optional[np.ndarray] = None,
    alpha_bh: Optional[np.ndarray] = None,
    alpha_y_top: Optional[np.ndarray] = None,
    alpha_y_bot: Optional[np.ndarray] = None,
    alpha_cx_mass: Optional[np.ndarray] = None,
    alpha_cx_mid: Optional[np.ndarray] = None,
    alpha_crop: Optional[np.ndarray] = None,
    alpha_n_cc: Optional[np.ndarray] = None,
    cut_align: Optional[Dict[int, Tuple[float, float, float, float]]] = None,
    scale_bounds: Tuple[float, float] = (0.30, 4.20),
    bone_win_sec: float = 1.24,
    pos_x_win_sec: float = 1.60,
    pos_y_win_sec: float = 0.40,
    jump_bridge_sec: float = 0.28,
    use_area_fusion: bool = True,
    reconcile_cuts: bool = True,
    target_height_px: float = 0.0,
    target_floor_y: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, List[int], Dict[str, object]]:
    """
    Resuelve la trayectoria 2D estabilizada `(px, py, scale_pct)` sin video RAW a partir de
    las mediciones crudas por frame (permite re-calibración/ajuste en <0.1 s desde caché `.npz`).
    """
    n = int(bones.shape[0])
    cx_f, cy_f = width * 0.5, height * 0.5
    if n == 0:
        return np.zeros((0, 3), np.float64), np.zeros((0,), np.float64), [], {}

    has_alpha = (
        alpha_active is not None
        and alpha_area is not None
        and int(np.count_nonzero(alpha_active)) >= max(3, int(0.10 * n))
    )
    a_act = np.asarray(alpha_active, dtype=bool) if has_alpha else np.zeros(n, dtype=bool)
    a_crop = np.asarray(alpha_crop, dtype=np.int32) if (has_alpha and alpha_crop is not None) else np.zeros(n, dtype=np.int32)
    crop_any = (a_crop != 0)
    crop_bot = (a_crop & CROP_BOT) != 0
    sqrt_area = np.sqrt(np.maximum(np.asarray(alpha_area, dtype=np.float64), 0.0)) if has_alpha else None

    # 1. Calibración multi-hueso resistente a escorzo
    bone_h_raw, bone_conf, bone_ratios = calibrate_multibone_scale(
        bones, bconf,
        alpha_bh=(np.asarray(alpha_bh, dtype=np.float64) if (has_alpha and alpha_bh is not None) else None),
        alpha_valid=(a_act if has_alpha else None),
        crop_mask=(crop_any if has_alpha else None),
        min_conf=min(0.40, max(0.25, float(conf_threshold))),
    )

    # Si hubo frames sin pose pero con alfa limpio, marcar confianza mínima desde alfa
    pose_ok = np.isfinite(bone_h_raw) & (bone_h_raw > 15.0) & (bone_conf >= 0.25)

    # Respaldo extremo si YOLO no detectó casi nada
    if int(np.count_nonzero(pose_ok)) < max(3, int(0.03 * n)):
        if has_alpha and alpha_bh is not None:
            bone_h_raw = np.where(a_act & (alpha_bh > 20.0), alpha_bh.astype(np.float64), np.nan)
            bone_conf = np.where(np.isfinite(bone_h_raw), 0.50, 0.0)
            pose_ok = np.isfinite(bone_h_raw)
        else:
            bone_h_raw = np.full(n, height * 0.55, dtype=np.float64)
            bone_conf = np.full(n, 0.20, dtype=np.float64)
            pose_ok = np.ones(n, dtype=bool)

    # 2. Detección de cortes duros
    log_bone_raw = np.where(pose_ok, np.log(np.maximum(bone_h_raw, 10.0)), np.nan)
    raw_yb_det = np.asarray(alpha_y_bot, dtype=np.float64) if (has_alpha and alpha_y_bot is not None) else None
    raw_cx_det = np.asarray(alpha_cx_mass, dtype=np.float64) if (has_alpha and alpha_cx_mass is not None) else None
    cuts = (
        detect_noraw_cuts(log_bone_raw, sqrt_area=sqrt_area, y_bot=raw_yb_det, cx=raw_cx_det, height=height, width=width)
        if respect_cuts
        else []
    )

    # 3. Interpolar + suavizar escala multi-hueso en espacio log (sin cruzar cortes)
    win_b = max(5, int(round(fps * bone_win_sec)) | 1)
    log_bone_i = _interp_segment_1d(log_bone_raw, pose_ok, cuts)
    log_bone_sm = _smooth_segments_1d(log_bone_i, win_b, cuts, polyorder=2)

    # 3b. Fusión complementaria con `sqrt(alpha_area)` (bajo ruido en zooms rápidos)
    if has_alpha and use_area_fusion and alpha_n_cc is not None and sqrt_area is not None:
        log_h_fused = _fuse_bone_and_area_log_scale(
            log_bone_sm, bone_conf, sqrt_area, alpha_n_cc, crop_any, cuts, fps
        )
    else:
        log_h_fused = log_bone_sm.copy()

    # 3c. Reconciliación global de saltos de escala en cortes duros (40 ms entre siluetas)
    cut_log_ratios: Dict[int, Tuple[float, float]] = {}
    if cuts and reconcile_cuts and has_alpha and sqrt_area is not None:
        for c in cuts:
            if c <= 0 or c >= n:
                continue
            used_align = False
            if cut_align and c in cut_align:
                sr, _, _, corr_c = cut_align[c]
                if np.isfinite(sr) and 0.25 <= sr <= 4.0 and corr_c >= 0.65:
                    cut_log_ratios[c] = (float(np.log(sr)), 3.0 * float(corr_c))
                    used_align = True
            if (not used_align) and a_act[c - 1] and a_act[c] and (not crop_any[c - 1]) and (not crop_any[c]):
                if sqrt_area[c - 1] > 1e-4 and sqrt_area[c] > 1e-4:
                    same_cc = True if alpha_n_cc is None else (int(alpha_n_cc[c - 1]) == int(alpha_n_cc[c]))
                    w_c = 2.0 if same_cc else 0.8
                    cut_log_ratios[c] = (float(np.log(sqrt_area[c] / sqrt_area[c - 1])), w_c)
        if cut_log_ratios:
            taper_f = max(12, int(round(fps * 2.4)))
            log_h_fused = _reconcile_cut_offsets(log_h_fused, bone_conf, cuts, cut_log_ratios, taper_frames=taper_f)

    body_h_smooth = np.exp(log_h_fused)

    # 4. Altura de referencia segura (evita recortar cabezas/sombreros altos o manos)
    valid_ref = (a_act & (~crop_any)) if has_alpha else pose_ok
    if int(np.count_nonzero(valid_ref)) < max(5, int(0.05 * n)):
        valid_ref = pose_ok
    if target_height_px > 40.0:
        ref_h = float(target_height_px)
    else:
        # p65 de altura natural, limitada a <= 62% del alto si es alfa cuerpo completo
        ref_h = float(np.percentile(body_h_smooth[valid_ref], 65.0))
        if has_alpha:
            ref_h = float(np.clip(ref_h, height * 0.42, height * 0.62))

    s_min, s_max = float(scale_bounds[0]), float(scale_bounds[1])
    scale_bones = np.clip(ref_h / np.maximum(body_h_smooth, 20.0), s_min, s_max)

    # 5. Validación automática de glow (modo glow / hybrid)
    eff_scale_mode = scale_mode if scale_mode in ("bones", "glow", "hybrid") else "hybrid"
    glow_info = {"used": False, "corr": 0.0, "slope": 0.0, "zoom_span": 0.0, "reason": ""}
    scale_glow = np.ones(n, dtype=np.float64)
    has_glow_data = False

    if eff_scale_mode in ("glow", "hybrid") and glow_w is not None and glow_conf is not None:
        gw = np.asarray(glow_w, dtype=np.float64)
        gc = np.asarray(glow_conf, dtype=np.float64)
        valid_g = np.isfinite(gw) & (gw > 1.2) & (gc >= max(0.20, conf_threshold * 0.65))
        if int(np.count_nonzero(valid_g)) >= max(8, int(0.05 * n)):
            g_ok, g_corr, g_slope, g_span = validate_glow_vs_bones(gw, gc, body_h_smooth, bone_conf)
            glow_info.update({"corr": round(g_corr, 3), "slope": round(g_slope, 3), "zoom_span": round(g_span, 3)})
            if eff_scale_mode == "glow" or g_ok:
                has_glow_data = True
                glow_info["used"] = True
                ref_g = float(np.median(gw[valid_g]))
                lg_i = _interp_segment_1d(np.where(valid_g, np.log(np.maximum(gw, 0.5)), np.nan), valid_g, cuts)
                lg_sm = _smooth_segments_1d(lg_i, win_b, cuts, polyorder=2)
                scale_glow = np.clip(ref_g / np.maximum(np.exp(lg_sm), 0.5), s_min, s_max)
            else:
                glow_info["reason"] = f"glow not proportional to zoom (corr={g_corr:+.2f}, slope={g_slope:+.2f})"
                eff_scale_mode = "bones"
        else:
            glow_info["reason"] = "too few frames with valid glow"
            if eff_scale_mode == "hybrid":
                eff_scale_mode = "bones"

    if eff_scale_mode == "glow" and has_glow_data:
        final_scales = scale_glow
        confs = np.asarray(glow_conf, dtype=np.float64).copy()
    elif eff_scale_mode == "hybrid" and has_glow_data:
        gc = np.asarray(glow_conf, dtype=np.float64)
        w_g = np.clip(gc, 0.05, 1.0) * 0.50
        w_b = np.clip(bone_conf, 0.05, 1.0) * 0.50
        final_scales = (scale_glow * w_g + scale_bones * w_b) / (w_g + w_b)
        confs = np.clip(0.50 * gc + 0.50 * bone_conf, 0.0, 1.0)
    else:
        final_scales = scale_bones
        confs = np.where(a_act, np.maximum(bone_conf, 0.55), bone_conf) if has_alpha else bone_conf.copy()

    # 6. Posición vertical Y (piso exacto por alfa + predicción en borde recortado + cierre de saltos)
    hxy = np.asarray(hip_xy, dtype=np.float64)
    aky = np.asarray(ank_y, dtype=np.float64)
    kny = np.asarray(knee_y, dtype=np.float64)
    pc = np.asarray(pconf, dtype=np.float64)

    # Resúmenes de pose multi-coach por frame
    pose_hip_x = np.full(n, np.nan, dtype=np.float64)
    pose_hip_y = np.full(n, np.nan, dtype=np.float64)
    pose_ank_y = np.full(n, np.nan, dtype=np.float64)
    pose_knee_y = np.full(n, np.nan, dtype=np.float64)
    for i in range(n):
        ok_p = pc[i] >= 0.30
        hx = hxy[i, :, 0][ok_p & np.isfinite(hxy[i, :, 0])]
        hy = hxy[i, :, 1][ok_p & np.isfinite(hxy[i, :, 1])]
        ay_v = aky[i][ok_p & np.isfinite(aky[i])]
        ky_v = kny[i][ok_p & np.isfinite(kny[i])]
        if len(hx) > 0:
            pose_hip_x[i] = float(np.mean(hx))
        if len(hy) > 0:
            pose_hip_y[i] = float(np.median(hy))
        if len(ay_v) > 0:
            pose_ank_y[i] = float(np.max(ay_v))
        if len(ky_v) > 0:
            pose_knee_y[i] = float(np.max(ky_v))

    if anchor_mode == "floor":
        if has_alpha and alpha_y_bot is not None:
            yb_raw = np.asarray(alpha_y_bot, dtype=np.float64).copy()
            # Calibrar offset cadera/rodilla -> suela en frames sin recorte inferior
            clean_f = a_act & (~crop_bot) & np.isfinite(yb_raw) & (body_h_smooth > 20.0)
            ok_kn = clean_f & np.isfinite(pose_knee_y)
            ok_hp = clean_f & np.isfinite(pose_hip_y)
            off_kn = float(np.median((yb_raw[ok_kn] - pose_knee_y[ok_kn]) / body_h_smooth[ok_kn])) if np.count_nonzero(ok_kn) >= 10 else 0.24
            off_hp = float(np.median((yb_raw[ok_hp] - pose_hip_y[ok_hp]) / body_h_smooth[ok_hp])) if np.count_nonzero(ok_hp) >= 10 else 0.48

            yb_est = yb_raw.copy()
            yb_ok = a_act & (~crop_bot) & np.isfinite(yb_raw)
            # En frames con pie recortado por abajo (`crop_bot`), predecir piso real fuera de pantalla
            for i in np.where(a_act & crop_bot)[0]:
                if np.isfinite(pose_knee_y[i]):
                    pred = pose_knee_y[i] + off_kn * body_h_smooth[i]
                    yb_est[i] = max(yb_raw[i], pred)
                    yb_ok[i] = True
                elif np.isfinite(pose_hip_y[i]):
                    pred = pose_hip_y[i] + off_hp * body_h_smooth[i]
                    yb_est[i] = max(yb_raw[i], pred)
                    yb_ok[i] = True
            ay_i = _interp_segment_1d(yb_est, yb_ok, cuts)
        else:
            ay_ok = np.isfinite(pose_ank_y)
            if int(np.count_nonzero(ay_ok)) < max(3, int(0.1 * n)):
                ay_ok = np.isfinite(pose_hip_y)
                ay_i = _interp_segment_1d(pose_hip_y + 0.45 * body_h_smooth, ay_ok, cuts)
            else:
                ay_i = _interp_segment_1d(pose_ank_y, ay_ok, cuts)

        r_jump = max(0, int(round(fps * jump_bridge_sec)))
        if r_jump > 0:
            ay_i = bridge_simultaneous_jumps(ay_i, body_h_smooth, cuts, radius=r_jump, max_jump_frac=0.22)
        win_y = max(5, int(round(fps * pos_y_win_sec)) | 1)
        ay_sm = _smooth_segments_1d(ay_i, win_y, cuts, polyorder=2)
    else:
        if np.count_nonzero(np.isfinite(pose_hip_y)) >= max(3, int(0.1 * n)):
            ay_i = _interp_segment_1d(pose_hip_y, np.isfinite(pose_hip_y), cuts)
        elif has_alpha and alpha_y_top is not None and alpha_y_bot is not None:
            mid_y = 0.5 * (np.asarray(alpha_y_top, np.float64) + np.asarray(alpha_y_bot, np.float64))
            ay_i = _interp_segment_1d(mid_y, a_act & np.isfinite(mid_y), cuts)
        else:
            ay_i = np.full(n, cy_f, dtype=np.float64)
        win_y = max(5, int(round(fps * max(pos_y_win_sec, 0.65))) | 1)
        ay_sm = _smooth_segments_1d(ay_i, win_y, cuts, polyorder=2)

    # 7. Posición horizontal X (suavizada para conservar sway natural y cancelar paneos/cortes)
    if has_alpha and alpha_cx_mass is not None:
        cx_m = np.asarray(alpha_cx_mass, dtype=np.float64)
        cx_ok = a_act & np.isfinite(cx_m)
        ax_i = _interp_segment_1d(cx_m, cx_ok, cuts)
    else:
        ax_ok = np.isfinite(pose_hip_x)
        ax_i = _interp_segment_1d(pose_hip_x, ax_ok, cuts) if np.any(ax_ok) else np.full(n, cx_f, dtype=np.float64)

    win_x = max(5, int(round(fps * pos_x_win_sec)) | 1)
    ax_sm = _smooth_segments_1d(ax_i, win_x, cuts, polyorder=2)

    # 8. Encuadre de referencia (sin recortar cabezas ni pies en 1080p)
    ref_ax = float(cx_f)
    if target_floor_y > 0.0:
        ref_ay = float(target_floor_y)
    elif anchor_mode == "floor":
        # Calcular margen superior real para sombreros/brazos levantados si hay alfa
        if has_alpha and alpha_y_top is not None and alpha_y_bot is not None:
            ok_tb = a_act & (~crop_any) & np.isfinite(alpha_y_top) & np.isfinite(alpha_y_bot)
            if np.count_nonzero(ok_tb) >= 10:
                warped_h = (alpha_y_bot[ok_tb] - alpha_y_top[ok_tb]) * final_scales[ok_tb]
                p98_h = float(np.percentile(warped_h, 98.0))
                # Si los brazos/sombreros exceden ~88% del alto, encoger suavemente ref_h
                if target_height_px <= 0.0 and p98_h > height * 0.88:
                    shrink = (height * 0.86) / p98_h
                    ref_h *= shrink
                    final_scales = np.clip(final_scales * shrink, s_min, s_max)
                    p98_h *= shrink
                # Colocar el piso cerca de y = 0.905 * H dejando ~10% abajo para glow y holgura arriba
                ref_ay = float(np.clip(max(height * 0.87, p98_h + height * 0.06), height * 0.84, height * 0.925))
            else:
                ref_ay = float(height * 0.90)
        else:
            ref_ay = float(np.clip(np.percentile(ay_sm[valid_ref], 80.0), height * 0.80, height * 0.91))
    else:
        ref_ay = float(cy_f)

    # 9. Transformación AE: p_out = pos + sc * (p_in - center) => pos = ref_a - sc * (a_in - center)
    out_data = np.zeros((n, 3), dtype=np.float64)
    out_data[:, 0] = ref_ax - final_scales * (ax_sm - cx_f)
    out_data[:, 1] = ref_ay - final_scales * (ay_sm - cy_f)
    out_data[:, 2] = final_scales * 100.0

    # 9b. Continuidad C1 local en X/Y a través de cortes duros registrados por silueta
    if cuts and reconcile_cuts and has_alpha and cut_align:
        out_data = _reconcile_cut_positions(
            out_data,
            cuts,
            cut_align,
            taper_x=max(8, int(round(fps * 1.4))),
            taper_y=max(6, int(round(fps * 0.45))),
            max_shift_px=max(80.0, width * 0.06),
        )

    diag = {
        "noraw": True,
        "has_alpha": bool(has_alpha),
        "eff_scale_mode": eff_scale_mode,
        "glow": glow_info,
        "cuts": [int(c) for c in cuts],
        "n_cuts": int(len(cuts)),
        "n_cut_reconciled": int(len(cut_log_ratios)),
        "ref_h_px": round(float(ref_h), 1),
        "ref_ax_px": round(float(ref_ax), 1),
        "ref_ay_px": round(float(ref_ay), 1),
        "scale_min_pct": round(float(out_data[:, 2].min()), 1),
        "scale_med_pct": round(float(np.median(out_data[:, 2])), 1),
        "scale_max_pct": round(float(out_data[:, 2].max()), 1),
        "crop_bot_frames": int(np.count_nonzero(a_act & crop_bot)),
        "bone_ratios": [round(float(x), 4) for x in bone_ratios],
    }
    return out_data, np.clip(confs, 0.0, 1.0), cuts, diag
