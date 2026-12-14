from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

try:
    from scipy.signal import savgol_filter as _scipy_savgol
except Exception:
    _scipy_savgol = None


from .auto_tune import (
    _robust_median_1d,
    compute_auto_conf_threshold,
    compute_auto_smooth_2d,
    compute_auto_smooth_3d,
    homographies_to_transform_2d_pivot,
    masked_noise_sigma_1d,
    verify_motion_model_probes,
)

# Perfiles unificados de suavizado (clave -> (etiqueta UI, parámetros))
SMOOTH_PRESETS: Dict[str, Tuple[str, Optional[dict]]] = {
    "auto": ("Auto (noise-calibrated — recommended)", None),
    "off": ("Off (raw unsmoothed)", None),
    "soft": ("Soft (maximum fidelity)", {"piv": 5, "sr": 7, "sh": 11, "g": 15, "sg_2d": 5}),
    "balanced": ("Balanced (medium fixed)", {"piv": 7, "sr": 11, "sh": 15, "g": 21, "sg_2d": 7}),
    "strong": ("Strong (very steady corners)", {"piv": 9, "sr": 13, "sh": 17, "g": 25, "sg_2d": 11}),
    "ultra": ("Ultra (slow motion)", {"piv": 13, "sr": 17, "sh": 21, "g": 31, "sg_2d": 15}),
    "custom": ("Manual (Median / Savitzky-Golay)", None),
}


def corners_to_homography(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    """Convierte 4 esquinas [UL, UR, LL, LR] (orden AE) en homografía 3x3 float64."""
    src = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
    dst = np.asarray(corners, dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    if abs(H[2, 2]) > 1e-9:
        H = H / H[2, 2]
    return H.astype(np.float64)


def homography_to_corners(H: np.ndarray, width: int, height: int) -> np.ndarray:
    """Proyecta las 4 esquinas [UL, UR, LL, LR] de (width x height) usando H (3x3)."""
    src = np.float32([[0, 0], [width, 0], [0, height], [width, height]]).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(src, np.asarray(H, dtype=np.float64)).reshape(4, 2)


def is_valid_homography(
    H: Optional[np.ndarray],
    w: int,
    h: int,
    max_persp: float = 0.003,
    max_area_ratio: float = 20.0,
    min_area_ratio: float = 0.05,
    check_inv: bool = False,
) -> bool:
    """Valida que H (3x3) sea finita, convexa, sin perspectiva extrema y con área razonable."""
    if H is None or H.shape != (3, 3) or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-6:
        return False
    Hn = H.astype(np.float64) / float(H[2, 2])
    if abs(Hn[2, 0]) > max_persp or abs(Hn[2, 1]) > max_persp:
        return False
    esq = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(esq, Hn)
    if not np.all(np.isfinite(dst)):
        return False
    poly = dst.reshape(-1, 2).astype(np.float32)
    if not cv2.isContourConvex(poly):
        return False
    area = cv2.contourArea(poly)
    if not ((w * h * float(min_area_ratio)) <= area <= (w * h * float(max_area_ratio))):
        return False
    if check_inv:
        try:
            Hinv = np.linalg.inv(Hn)
        except np.linalg.LinAlgError:
            return False
        if abs(Hinv[2, 2]) < 1e-6 or not np.all(np.isfinite(Hinv)):
            return False
        Hinv = Hinv / float(Hinv[2, 2])
        if abs(Hinv[2, 0]) > max_persp or abs(Hinv[2, 1]) > max_persp:
            return False
        dst_i = cv2.perspectiveTransform(esq, Hinv)
        if not np.all(np.isfinite(dst_i)):
            return False
        poly_i = dst_i.reshape(-1, 2).astype(np.float32)
        if float(np.max(np.abs(poly_i))) > 12.0 * float(max(w, h)):
            return False
        if not cv2.isContourConvex(poly_i):
            return False
    return True


def _numpy_savgol_1d(y: np.ndarray, window: int, polyorder: int) -> np.ndarray:
    """Filtro Savitzky-Golay en NumPy puro si SciPy no está instalado."""
    n = len(y)
    if n < window or window < 3:
        return y.copy()
    if window % 2 == 0:
        window += 1
    polyorder = min(polyorder, window - 1)
    half = window // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    A = np.vander(x, polyorder + 1, increasing=True)
    coeffs = np.linalg.pinv(A)[0]
    padded = np.pad(y.astype(np.float64), half, mode="edge")
    return np.convolve(padded, coeffs[::-1], mode="valid")


def _savgol_1d(y: np.ndarray, window: int, polyorder: int = 2) -> np.ndarray:
    n = len(y)
    if window < 3 or n < 5:
        return y.astype(np.float64, copy=True)
    w = int(window)
    if w % 2 == 0:
        w += 1
    if w > n:
        w = n if (n % 2 == 1) else (n - 1)
    if w < 3:
        return y.astype(np.float64, copy=True)
    p = max(1, min(int(polyorder), w - 2))
    if _scipy_savgol is not None:
        return _scipy_savgol(y.astype(np.float64), w, p, mode="interp")
    return _numpy_savgol_1d(y.astype(np.float64), w, p)


def estimate_noise_sigma(y: np.ndarray) -> float:
    """Estima la desviación estándar de ruido blanco de una serie 1D usando MAD de 3.ª derivada."""
    arr = np.asarray(y, dtype=np.float64)
    if len(arr) < 6:
        return 0.0
    d3 = np.diff(arr, 3)
    med = float(np.median(d3))
    mad = float(np.median(np.abs(d3 - med)))
    return mad / (0.67448975 * np.sqrt(20.0))


def _savgol_adaptive_1d(y: np.ndarray, window: int, polyorder: int = 2, k_sig: float = 4.5) -> np.ndarray:
    """
    Savitzky-Golay adaptativo al ruido: atenúa vibración de alta frecuencia (<= k_sig * sigma)
    y preserva intactas las transiciones rápidas / paradas nítidas (ease-in-out sin redondeo).
    """
    arr = np.asarray(y, dtype=np.float64)
    ys = _savgol_1d(arr, window, polyorder)
    if k_sig <= 0.0 or len(arr) < 6:
        return ys
    sig = estimate_noise_sigma(arr)
    if sig < 1e-12:
        return arr.copy()
    delta = ys - arr
    thr = k_sig * sig
    weight = 1.0 / (1.0 + (np.abs(delta) / thr) ** 4)
    return arr + delta * weight


def _median_1d(y: np.ndarray, window: int) -> np.ndarray:
    n = len(y)
    if window < 3 or n < window:
        return y.copy()
    if window % 2 == 0:
        window += 1
    half = window // 2
    padded = np.pad(y.astype(np.float64), half, mode="edge")
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = np.median(padded[i : i + window])
    return out


# ------------------ Descomposición local y suavizado 3D ------------------

def _corners_seq_to_hs(corners: np.ndarray, width: int, height: int) -> np.ndarray:
    n = corners.shape[0]
    Hs = np.repeat(np.eye(3, dtype=np.float64)[None, :, :], n, axis=0)
    last_good = np.eye(3, dtype=np.float64)
    for i in range(n):
        try:
            H = corners_to_homography(corners[i], width, height)
            if np.all(np.isfinite(H)) and abs(np.linalg.det(H)) > 1e-12:
                Hs[i] = H
                last_good = H
                continue
        except (cv2.error, np.linalg.LinAlgError):
            pass
        Hs[i] = last_good.copy()
    return Hs


def _prepare_smooth_pivots(
    pivots: Optional[np.ndarray],
    n: int,
    width: int,
    height: int,
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    if pivots is None or len(pivots) != n:
        return np.tile(np.array([width / 2.0, height / 2.0], dtype=np.float64), (n, 1))
    piv = np.asarray(pivots, dtype=np.float64).copy()
    # Interpolar pivotes en fotogramas inválidos/alfa corrupta antes de suavizar:
    # evita que un centroide saltado (ej. flash blanco 99% en la máscara del thumbnail)
    # desfase `compose_homography_local` al interpolar `p_hd` y dispare cortes falsos.
    if valid_mask is not None and len(valid_mask) == n:
        vm = np.asarray(valid_mask, dtype=bool)
        if np.any(vm) and not np.all(vm):
            v_idx = np.where(vm)[0]
            all_x = np.arange(n, dtype=np.float64)
            piv[:, 0] = np.interp(all_x, v_idx, piv[v_idx, 0])
            piv[:, 1] = np.interp(all_x, v_idx, piv[v_idx, 1])
    # Suaviza el centroide sin arrastrar a través de saltos grandes (cortes de escena)
    jumps = np.where(np.linalg.norm(piv[1:] - piv[:-1], axis=1) > 120.0)[0] + 1
    bounds = [0] + jumps.tolist() + [n]
    out = piv.copy()
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b1 - b0 >= 7:
            out[b0:b1, 0] = _savgol_1d(piv[b0:b1, 0], 31, 2)
            out[b0:b1, 1] = _savgol_1d(piv[b0:b1, 1], 31, 2)
    return out


def decompose_homography_local(
    Hs: np.ndarray,
    pivots: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Descompone cada homografía H (destino->ref) alrededor de su pivote `pivots[i]` (centroide del coach):
        H = T(pivot_ref) · [[A, 0], [g, 1]] · T(-pivot_hd)
    Devuelve (pivot_hd (N,2), A (N,2,2), g (N,2)).
    """
    n = len(Hs)
    p_hd = np.zeros((n, 2), dtype=np.float64)
    A = np.zeros((n, 2, 2), dtype=np.float64)
    g = np.zeros((n, 2), dtype=np.float64)
    for i in range(n):
        H = Hs[i] / float(Hs[i, 2, 2])
        cx, cy = float(pivots[i, 0]), float(pivots[i, 1])
        Hinv = np.linalg.inv(H)
        ph = Hinv @ np.array([cx, cy, 1.0], dtype=np.float64)
        ph = ph[:2] / float(ph[2])
        Tr = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        Tp = np.array([[1.0, 0.0, ph[0]], [0.0, 1.0, ph[1]], [0.0, 0.0, 1.0]], dtype=np.float64)
        Hl = Tr @ H @ Tp
        Hl /= float(Hl[2, 2])
        p_hd[i] = ph
        A[i] = Hl[:2, :2]
        g[i] = Hl[2, :2]
    return p_hd, A, g


def compose_homography_local(
    p_hd: np.ndarray,
    A: np.ndarray,
    g: np.ndarray,
    pivots: np.ndarray,
) -> np.ndarray:
    """Recompone homografías 3x3 desde los parámetros locales centrados en el coach."""
    n = len(p_hd)
    Hs = np.zeros((n, 3, 3), dtype=np.float64)
    for i in range(n):
        cx, cy = float(pivots[i, 0]), float(pivots[i, 1])
        px, py = float(p_hd[i, 0]), float(p_hd[i, 1])
        Hl = np.eye(3, dtype=np.float64)
        Hl[:2, :2] = A[i]
        Hl[2, :2] = g[i]
        Tr_inv = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        Tp_inv = np.array([[1.0, 0.0, -px], [0.0, 1.0, -py], [0.0, 0.0, 1.0]], dtype=np.float64)
        H = Tr_inv @ Hl @ Tp_inv
        Hs[i] = H / float(H[2, 2])
    return Hs


def detect_homography_cuts(
    Hs: np.ndarray,
    pivots: np.ndarray,
    pos_thr: float = 48.0,
    scale_thr: float = 0.05,
    rot_thr_deg: float = 3.5,
) -> List[int]:
    """
    Detecta cortes reales de cámara en espacio local del coach (inmune al ruido de perspectiva
    en esquinas y a paneos continuos rápidos).
    """
    n = len(Hs)
    if n < 5:
        return []
    _, A, _ = decompose_homography_local(Hs, pivots)
    sc = np.sqrt(np.maximum(np.abs(np.linalg.det(A)), 1e-8))
    rot = np.degrees(np.unwrap(np.arctan2(A[:, 1, 0], A[:, 0, 0])))

    dp = np.zeros(n - 1, dtype=np.float64)
    for i in range(n - 1):
        c_pt = np.array([pivots[i, 0], pivots[i, 1], 1.0], dtype=np.float64)
        q0 = np.linalg.inv(Hs[i]) @ c_pt
        q1 = np.linalg.inv(Hs[i + 1]) @ c_pt
        dp[i] = float(np.linalg.norm(q1[:2] / q1[2] - q0[:2] / q0[2]))

    dls = np.abs(np.log(sc[1:] / sc[:-1]))
    dr = np.abs(rot[1:] - rot[:-1])

    cuts: List[int] = []
    for i in range(n - 1):
        lo = max(0, i - 4)
        hi = min(n - 1, i + 5)
        nb_dp = np.delete(dp[lo:hi], i - lo) if (hi - lo) > 1 else dp[lo:hi]
        loc_v = float(np.median(nb_dp)) if len(nb_dp) else 0.0
        is_pos_cut = dp[i] > max(pos_thr, 2.8 * loc_v + 15.0)
        is_sc_cut = dls[i] > scale_thr
        is_rot_cut = dr[i] > rot_thr_deg
        if is_pos_cut or is_sc_cut or is_rot_cut:
            fc = i + 1
            if not cuts or (fc - cuts[-1]) >= 2:
                cuts.append(fc)
    return cuts


def _decompose_polar_2x2(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Descompone A (N,2,2) en exp(log_s) * R(theta) * P_sym con det(P_sym)=1."""
    n = len(A)
    detA = np.linalg.det(A)
    log_s = 0.5 * np.log(np.maximum(np.abs(detA), 1e-8))
    theta = np.zeros(n, dtype=np.float64)
    u00 = np.ones(n, dtype=np.float64)
    u01 = np.zeros(n, dtype=np.float64)
    u11 = np.ones(n, dtype=np.float64)
    for i in range(n):
        An = A[i] / np.exp(log_s[i])
        U, _, Vt = np.linalg.svd(An)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1.0
            R = U @ Vt
        theta[i] = float(np.arctan2(R[1, 0], R[0, 0]))
        Ps = R.T @ An
        u00[i] = float(Ps[0, 0])
        u01[i] = 0.5 * float(Ps[0, 1] + Ps[1, 0])
        u11[i] = float(Ps[1, 1])
    return log_s, np.unwrap(theta), u00, u01, u11


def _compose_polar_2x2(
    log_s: np.ndarray,
    theta: np.ndarray,
    u00: np.ndarray,
    u01: np.ndarray,
    u11: np.ndarray,
) -> np.ndarray:
    n = len(log_s)
    A = np.zeros((n, 2, 2), dtype=np.float64)
    for i in range(n):
        ct, st = float(np.cos(theta[i])), float(np.sin(theta[i]))
        R = np.array([[ct, -st], [st, ct]], dtype=np.float64)
        Ps = np.array([[u00[i], u01[i]], [u01[i], u11[i]]], dtype=np.float64)
        det_p = float(np.linalg.det(Ps))
        if det_p > 1e-6:
            Ps /= np.sqrt(det_p)
        else:
            Ps = np.eye(2, dtype=np.float64)
        A[i] = np.exp(log_s[i]) * (R @ Ps)
    return A


def smooth_homography_local(
    corners: np.ndarray,
    width: int,
    height: int,
    pivots: Optional[np.ndarray] = None,
    confidences: Optional[np.ndarray] = None,
    visibilities: Optional[np.ndarray] = None,
    conf_threshold: float = 0.45,
    repair_bad: bool = True,
    respect_cuts: bool = True,
    win_pivot: int = 7,
    win_scale_rot: int = 11,
    win_shear: int = 15,
    win_persp: int = 21,
    adaptive_sr: bool = False,
    adaptive_sh: bool = False,
    adaptive_g: bool = False,
    g_direct: bool = False,
) -> Tuple[np.ndarray, List[int], int]:
    """
    Repara y suaviza Corner Pin 3D / Afín en parámetros polares locales centrados en el coach:
      - `pivot` (posición del coach): ventana corta -> precisión subpíxel sobre el coach.
      - `scale / rot`: ventana media -> cancela micro-vibración sin desfasar zooms.
      - `shear / aniso` y `g` (perspectiva): ventana más ancha -> elimina la respiración de esquinas.
      - Suaviza estrictamente dentro del tramo activo visible y entre cortes (sin contaminar bordes).
      - Si el coach sale/entra por un borde de pantalla, desacelera suavemente para mantener bloqueado
        el último fragmento visible sin disparar las esquinas.
    Devuelve (corners_suavizados, lista_cortes, frames_reparados).
    """
    arr = np.asarray(corners, dtype=np.float64).copy()
    n = arr.shape[0]
    if n < 3:
        return arr, [], 0

    Hs = _corners_seq_to_hs(arr, width, height)
    conf = np.asarray(confidences, dtype=np.float64) if (confidences is not None and len(confidences) == n) else np.ones(n)
    vis = np.asarray(visibilities, dtype=np.float64) if (visibilities is not None and len(visibilities) == n) else np.ones(n)

    good_pos = (conf >= conf_threshold) & (vis >= 0.35)
    good_sr = (conf >= conf_threshold) & (vis >= 0.50)
    good_shape = (conf >= conf_threshold) & (vis >= 0.70)

    # Usar pivotes interpolados en frames corruptos/baja confianza desde la descomposición inicial
    piv_init_mask = good_pos | ((conf >= 0.55) & (vis >= 0.70))
    piv_sm = _prepare_smooth_pivots(pivots, n, width, height, valid_mask=piv_init_mask if np.any(piv_init_mask) else None)
    p_hd, A, g = decompose_homography_local(Hs, piv_sm)
    log_s, theta, u00, u01, u11 = _decompose_polar_2x2(A)

    # Evitar doble penalización en entradas/salidas parciales limpias por borde de cuadro (`0.0025 <= vis < 0.55`):
    # `precise.py` multiplica `conf` por `vis / 0.55`, lo que hacía imposible pasar `conf >= 0.85` con `vis < 0.47`
    # aunque el fragmento visible estuviera bloqueado con precisión subpíxel (ej. BubblesKids f=0..10,
    # ChasmonauteKids f=3064, BoyWithLuv f=55..68 con thumbnail sin color grading).
    if repair_bad and np.any(good_pos):
        partial_cand = (~good_pos) & (vis >= 0.0010) & (vis < 0.55)
        if np.any(partial_cand):
            raw_cc_est = np.where(partial_cand, conf / np.maximum(vis / 0.55, 1e-6), conf)

            def _adj_plateau_cc(start_i: int, step_d: int) -> float:
                vals = []
                k_i = start_i
                lim = 0
                while 0 <= k_i < n and lim < 30 and len(vals) < 8:
                    if good_pos[k_i] and vis[k_i] >= 0.65:
                        vals.append(float(conf[k_i]))
                    k_i += step_d
                    lim += 1
                if vals:
                    return float(np.median(vals))
                hv_g = conf[good_pos & (vis >= 0.65)]
                return float(np.median(hv_g)) if len(hv_g) else float(conf_threshold)

            def _accept_partial(idx: int, nb: int, step_d: int) -> bool:
                v_i = float(vis[idx])
                adj_c = _adj_plateau_cc(nb, step_d)
                sc_i = float(np.exp(log_s[idx]))
                dp_p = float(np.linalg.norm(p_hd[idx] - p_hd[nb])) * min(1.0, sc_i)
                ds_p = abs(float(log_s[idx] - log_s[nb]))
                if v_i >= 0.22:
                    # Bit-exacto con v1.13 en mapas limpios (`adj_c >= 0.93`); adaptativo en refs sin color grading
                    thr_p = max(0.95, float(conf_threshold) + 0.06) if adj_c >= 0.93 else max(0.62, adj_c - 0.12)
                    return (raw_cc_est[idx] >= thr_p) and (dp_p <= 95.0) and (ds_p <= 0.22)
                # Ultra-baja visibilidad (`0.0025 <= vis < 0.22`, generada por `gn_ic_align_low_vis`)
                if v_i > float(vis[nb]) + 0.05:
                    return False
                thr_u = 0.65 if v_i < 0.01 else min(0.76, max(0.46, adj_c - 0.26))
                if raw_cc_est[idx] < thr_u or dp_p > 85.0 or ds_p > 0.05:
                    return False
                nb2 = nb + step_d
                if 0 <= nb2 < n and good_pos[nb2]:
                    p_pred = 2.0 * p_hd[nb] - p_hd[nb2]
                    dev_p = float(np.linalg.norm(p_hd[idx] - p_pred)) * min(1.0, sc_i)
                    if dev_p > 18.0:
                        return False
                return True

            # Hacia atrás (entradas por borde)
            for idx in range(n - 2, -1, -1):
                if partial_cand[idx] and good_pos[idx + 1] and _accept_partial(idx, idx + 1, +1):
                    good_pos[idx] = True
                    if vis[idx] >= 0.28 or vis[idx] < 0.22:
                        good_sr[idx] = True
            # Hacia adelante (salidas por borde)
            for idx in range(1, n):
                if partial_cand[idx] and good_pos[idx - 1] and _accept_partial(idx, idx - 1, -1):
                    good_pos[idx] = True
                    if vis[idx] >= 0.28 or vis[idx] < 0.22:
                        good_sr[idx] = True

    # Proteger tramos largos (>=12 F) en sombra translúcida / baja luz bien rastreados
    # (ej. intros oscuras con zoom real como 10000Lucht f=0..320, cc~0.70 continuo y estable):
    # no confundirlos con frames perdidos/negros/siluetas erráticas (que saltan en el borde o cc<0.58).
    dim_kept = np.zeros(n, dtype=bool)
    if repair_bad and conf_threshold > 0.62 and np.any(good_pos):
        bad_m = ~good_pos
        i_s = 0
        while i_s < n:
            if not bad_m[i_s]:
                i_s += 1
                continue
            i_e = i_s
            while i_e < n and bad_m[i_e]:
                i_e += 1
            span_len = i_e - i_s
            if span_len >= 12:
                sc_span = conf[i_s:i_e]
                vs_span = vis[i_s:i_e]
                is_edge_span = (i_s == 0) or (i_e == n)
                min_med_c = 0.62 if is_edge_span else 0.64
                min_p10_c = 0.54 if is_edge_span else 0.58
                min_p10_v = 0.25 if is_edge_span else 0.85
                if (
                    float(np.median(sc_span)) >= min_med_c
                    and float(np.percentile(sc_span, 10)) >= min_p10_c
                    and float(np.percentile(vs_span, 10)) >= min_p10_v
                ):
                    # Verificar continuidad en el borde con el frame bueno adyacente (sin salto de escala/pos/g)
                    cont_ok = True
                    for b_in, b_out in ((i_s, i_s - 1), (i_e - 1, i_e)):
                        if 0 <= b_out < n and good_pos[b_out]:
                            sc_b = max(1.0, float(np.exp(log_s[b_in])), float(np.exp(log_s[b_out])))
                            dp_b = float(np.linalg.norm(p_hd[b_in] - p_hd[b_out]))
                            ds_b = abs(float(log_s[b_in] - log_s[b_out]))
                            dg_b = float(np.hypot(g[b_in, 0] - g[b_out, 0], g[b_in, 1] - g[b_out, 1]))
                            max_dp_b = (24.0 * sc_b) if is_edge_span else 18.0
                            max_ds_b = 0.08 if is_edge_span else 0.022
                            max_dg_b = 1.2e-4 if is_edge_span else 0.5e-4
                            if dp_b > max_dp_b or ds_b > max_ds_b or dg_b > max_dg_b:
                                cont_ok = False
                                break
                    # Verificar estabilidad temporal dentro del tramo (descarta siluetas ruidosas/erráticas)
                    if cont_ok and span_len >= 5:
                        acc_p = np.linalg.norm(p_hd[i_s + 2 : i_e] - 2.0 * p_hd[i_s + 1 : i_e - 1] + p_hd[i_s : i_e - 2], axis=1)
                        acc_s = np.abs(log_s[i_s + 2 : i_e] - 2.0 * log_s[i_s + 1 : i_e - 1] + log_s[i_s : i_e - 2])
                        med_sc_sp = max(1.0, float(np.median(np.exp(log_s[i_s:i_e]))))
                        max_ap = (2.2 * med_sc_sp) if is_edge_span else 1.2
                        max_as = 0.008 if is_edge_span else 0.003
                        if float(np.median(acc_p)) <= max_ap and float(np.median(acc_s)) <= max_as:
                            dim_kept[i_s:i_e] = True
            i_s = i_e
        if np.any(dim_kept):
            good_pos = good_pos | dim_kept
            good_sr = good_sr | dim_kept
            good_shape = good_shape | dim_kept

    if not np.any(good_pos):
        good_pos = np.ones(n, dtype=bool)
    if not np.any(good_sr):
        good_sr = good_pos.copy()
    if not np.any(good_shape):
        good_shape = good_sr.copy()

    # Re-suavizar pivotes estrictamente con `good_pos` final si algún frame `~good_pos` tenía pivote dudoso
    if repair_bad and not np.array_equal(good_pos, piv_init_mask) and np.any(~good_pos):
        piv_sm = _prepare_smooth_pivots(pivots, n, width, height, valid_mask=good_pos)
        p_hd, A, g = decompose_homography_local(Hs, piv_sm)
        log_s, theta, u00, u01, u11 = _decompose_polar_2x2(A)

    gp_idx = np.where(good_pos)[0]
    first_act = int(gp_idx[0])
    last_act = int(gp_idx[-1])
    repaired = 0

    if repair_bad:
        repaired = int(np.sum(~good_pos))
        # Interpolar huecos internos dentro de [first_act .. last_act] en espacio polar local
        act_x = np.arange(first_act, last_act + 1, dtype=np.float64)
        for c in range(2):
            p_hd[first_act : last_act + 1, c] = np.interp(act_x, gp_idx, p_hd[gp_idx, c])
        gsr_idx = np.where(good_sr)[0]
        for vec in (log_s, theta):
            vec[first_act : last_act + 1] = np.interp(act_x, gsr_idx, vec[gsr_idx])
        gs_idx = np.where(good_shape)[0]
        for vec in (u00, u01, u11):
            vec[first_act : last_act + 1] = np.interp(act_x, gs_idx, vec[gs_idx])
        for c in range(2):
            g[first_act : last_act + 1, c] = np.interp(act_x, gs_idx, g[gs_idx, c])

    # Detectar cortes únicamente en el tramo activo
    cuts: List[int] = []
    if respect_cuts and (last_act - first_act + 1) >= 5:
        A_act = _compose_polar_2x2(
            log_s[first_act : last_act + 1],
            theta[first_act : last_act + 1],
            u00[first_act : last_act + 1],
            u01[first_act : last_act + 1],
            u11[first_act : last_act + 1],
        )
        Hs_act = compose_homography_local(
            p_hd[first_act : last_act + 1],
            A_act,
            g[first_act : last_act + 1],
            piv_sm[first_act : last_act + 1],
        )
        cuts = [first_act + c for c in detect_homography_cuts(Hs_act, piv_sm[first_act : last_act + 1])]

    # Suavizar por segmentos dentro del tramo activo (sin arrastrar a través del clamp de entrada/salida)
    # Savitzky-Golay adaptativo al ruido: limpia jitter sin redondear curvas ease-in-out nítidas.
    bounds = [first_act] + sorted(c for c in cuts if first_act < c <= last_act) + [last_act + 1]
    fn_sr = _savgol_adaptive_1d if adaptive_sr else _savgol_1d
    fn_sh = _savgol_adaptive_1d if adaptive_sh else _savgol_1d
    if adaptive_g:
        fn_g = _savgol_adaptive_1d
    elif g_direct:
        fn_g = _savgol_1d
    else:
        fn_g = lambda y, w, p: _savgol_adaptive_1d(y, w, p, k_sig=12.0)

    # En mapas con ruido alto en `g` (`g_direct=True`), un zoom continuo muy rápido (>5%/F)
    # puede fragmentar `bounds` en tramos de 2F donde `g` no se suavizaría; ignorar esos
    # micro-cortes puramente de zoom continuo al suavizar `g` (sin alterar `cuts` ni mapas limpios).
    if g_direct and cuts:
        dls_all = np.abs(np.diff(log_s))
        dr_all = np.abs(np.degrees(np.diff(theta)))
        dp_all = np.linalg.norm(np.diff(p_hd, axis=0), axis=1)
        g_cuts: List[int] = []
        for fc in sorted(c for c in cuts if first_act < c <= last_act):
            ic = fc - 1
            lo_c, hi_c = max(0, ic - 4), min(len(dls_all), ic + 5)
            nb_d = np.delete(dls_all[lo_c:hi_c], ic - lo_c) if (hi_c - lo_c) > 1 else dls_all[lo_c:hi_c]
            med_d = float(np.median(nb_d)) if len(nb_d) else 0.0
            is_cont_zoom = (dp_all[ic] <= 48.0) and (dr_all[ic] <= 3.5) and (dls_all[ic] <= 2.5 * med_d + 0.025)
            if not is_cont_zoom:
                g_cuts.append(fc)
        bounds_g = [first_act] + g_cuts + [last_act + 1]
    else:
        bounds_g = bounds

    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        if b1 - b0 < 5:
            continue
        sl = slice(b0, b1)
        if win_pivot >= 5:
            p_hd[sl, 0] = _savgol_adaptive_1d(p_hd[sl, 0], win_pivot, 2)
            p_hd[sl, 1] = _savgol_adaptive_1d(p_hd[sl, 1], win_pivot, 2)
        if win_scale_rot >= 5:
            log_s[sl] = fn_sr(log_s[sl], win_scale_rot, 2)
            theta[sl] = fn_sr(theta[sl], win_scale_rot, 2)
        if win_shear >= 5:
            u00[sl] = fn_sh(u00[sl], win_shear, 2)
            u01[sl] = fn_sh(u01[sl], win_shear, 2)
            u11[sl] = fn_sh(u11[sl], win_shear, 2)

    if win_persp >= 5:
        for b0, b1 in zip(bounds_g[:-1], bounds_g[1:]):
            if b1 - b0 < 5:
                continue
            sl = slice(b0, b1)
            # Limpiar impulsos aislados de 1 solo frame en perspectiva `g` (ej. BubblesKids f=25)
            # que el SG adaptativo conservaría por superar k_sig*sigma cuando sus vecinos están planos.
            if (b1 - b0) >= 7:
                for col_g in (0, 1):
                    gv = g[sl, col_g].copy()
                    sg_loc = max(estimate_noise_sigma(gv), 1e-7)
                    dl = gv[1:-1] - gv[:-2]
                    dr_g = gv[1:-1] - gv[2:]
                    nb_step = np.abs(gv[2:] - gv[:-2])
                    mid_g = 0.5 * (gv[:-2] + gv[2:])
                    imp = (dl * dr_g > 0.0) & (np.abs(gv[1:-1] - mid_g) > np.maximum(8.0 * sg_loc, 2.8 * nb_step))
                    # Solo reemplazar picos estrictamente aislados (no sacudidas alternantes de 12.5 Hz)
                    if np.any(imp):
                        imp_idx = np.where(imp)[0]
                        for k_im in imp_idx:
                            if (k_im > 0 and imp[k_im - 1]) or (k_im + 1 < len(imp) and imp[k_im + 1]):
                                continue
                            gv[k_im + 1] = mid_g[k_im]
                        g[sl, col_g] = gv
            g[sl, 0] = fn_g(g[sl, 0], win_persp, 2)
            g[sl, 1] = fn_g(g[sl, 1], win_persp, 2)

    # En tramos oscuros/translúcidos preservados (`dim_kept`), suavizar un poco más sesgo y
    # perspectiva (donde la baja señal aumenta micro-vibración de esquinas) sin afectar el resto.
    if np.any(dim_kept) and (win_persp >= 5 or win_shear >= 5):
        w_d_sh = max(win_shear, 13)
        w_d_g = max(win_persp, 19)
        w_d_sr = max(win_scale_rot, 9)
        i_s = 0
        while i_s < n:
            if not dim_kept[i_s]:
                i_s += 1
                continue
            i_e = i_s
            while i_e < n and dim_kept[i_e]:
                i_e += 1
            if i_e - i_s >= 9:
                pad_l = max(first_act, i_s - 6)
                pad_r = min(last_act + 1, i_e + 6)
                sl_p = slice(pad_l, pad_r)
                sl_i = slice(i_s - pad_l, i_e - pad_l)
                log_s[i_s:i_e] = _savgol_1d(log_s[sl_p], w_d_sr, 2)[sl_i]
                theta[i_s:i_e] = _savgol_1d(theta[sl_p], w_d_sr, 2)[sl_i]
                u00[i_s:i_e] = _savgol_1d(u00[sl_p], w_d_sh, 2)[sl_i]
                u01[i_s:i_e] = _savgol_1d(u01[sl_p], w_d_sh, 2)[sl_i]
                u11[i_s:i_e] = _savgol_1d(u11[sl_p], w_d_sh, 2)[sl_i]
                g[i_s:i_e, 0] = _savgol_1d(g[sl_p, 0], w_d_g, 2)[sl_i]
                g[i_s:i_e, 1] = _savgol_1d(g[sl_p, 1], w_d_g, 2)[sl_i]
            i_s = i_e

    A_out = _compose_polar_2x2(log_s, theta, u00, u01, u11)
    Hs_out = compose_homography_local(p_hd, A_out, g, piv_sm)

    # Extensión limpia de extremos fuera de pantalla (entrada < first_act y salida > last_act)
    def _fill_edge(edge_i: int, indices: List[int], step_sign: int):
        if not indices:
            return
        H_edge = Hs_out[edge_i].copy()
        p_edge = p_hd[edge_i].copy()
        A_edge = A_out[edge_i].copy()
        g_edge = g[edge_i].copy()
        piv_edge = piv_sm[edge_i].copy()

        # Solo continuar inercia si el coach salió/entró por un borde con velocidad clara
        vel = np.zeros(2, dtype=np.float64)
        sample_lo = edge_i - 4 if step_sign > 0 else edge_i
        sample_hi = edge_i if step_sign > 0 else edge_i + 4
        if vis[edge_i] < 0.85 and sample_lo >= first_act and sample_hi <= last_act:
            diffs = np.diff(p_hd[sample_lo : sample_hi + 1], axis=0)
            v_est = np.median(diffs, axis=0) * float(step_sign)
            if 3.0 <= float(np.linalg.norm(v_est)) <= 80.0:
                vel = v_est

        cur_p = p_edge.copy()
        last_ok_H = H_edge.copy()
        for k, idx in enumerate(indices, start=1):
            if repair_bad:
                if np.any(vel != 0.0):
                    decay = 1.0 if k <= 3 else (0.72 ** (k - 3))
                    cand_p = cur_p + vel * decay
                    H_cand = compose_homography_local(
                        cand_p[None, :], A_edge[None, :, :], g_edge[None, :], piv_edge[None, :]
                    )[0]
                    if is_valid_homography(H_cand, width, height, max_persp=0.004):
                        cur_p = cand_p
                        last_ok_H = H_cand
                Hs_out[idx] = last_ok_H.copy()

    if repair_bad and first_act > 0:
        _fill_edge(first_act, list(range(first_act - 1, -1, -1)), step_sign=-1)
    if repair_bad and last_act < n - 1:
        _fill_edge(last_act, list(range(last_act + 1, n)), step_sign=+1)

    src_c = np.float32([[0, 0], [width, 0], [0, height], [width, height]]).reshape(-1, 1, 2)
    out = np.zeros_like(arr)
    for i in range(n):
        out[i] = cv2.perspectiveTransform(src_c, Hs_out[i]).reshape(4, 2)
    return out, cuts, repaired


def classify_and_simplify_result(
    result,
    conf_threshold: Optional[float] = None,
    persp_px_thr: float = 1.2,
    shear_px_thr: float = 1.0,
    rot_px_thr: float = 0.8,
    probe_frames: Optional[List[dict]] = None,
    use_color_probes: bool = False,
) -> Tuple[str, dict]:
    """
    Analiza un TrackResult `corner_pin_3d` y elige automáticamente el modelo de cámara
    más simple y exacto (v1.5, inmune al ruido de palanca en coaches pequeños):
      1. Filtra con umbral de confianza adaptativo para excluir intros oscuras / fade-outs.
      2. Descompone alrededor del centroide suavizado del coach (`pivots`) para desacoplar
         el ruido de perspectiva de la traslación/escala.
      3. Mide p99/p95 en esquinas sobre parámetros suavizados (mediana + SG por plano) y su
         relación señal/ruido (SNR) frente al piso de ruido temporal.
      4. Si hay `probe_frames` cacheados en RAM, verifica directamente la ganancia real de
         Edge-ZNCC entre `pos_scale`, `similarity`, `affine` y `homography`.
    Devuelve `(modelo, info_dict)`: `"pos_scale" | "similarity" | "affine" | "homography"`.
    """
    n = result.num_frames
    if result.kind != "corner_pin_3d" or n < 3:
        return "pos_scale" if result.kind == "transform_2d" else "homography", {}

    W, Hh = result.width, result.height
    Hs = _corners_seq_to_hs(result.raw_data, W, Hh)

    conf = (
        np.asarray(result.confidences, dtype=np.float64)
        if (result.confidences is not None and len(result.confidences) == n)
        else np.ones(n, dtype=np.float64)
    )
    vis = (
        np.asarray(result.visibilities, dtype=np.float64)
        if (result.visibilities is not None and len(result.visibilities) == n)
        else np.ones(n, dtype=np.float64)
    )

    auto_thr = compute_auto_conf_threshold(conf, vis, default=0.45)
    eff_thr = max(auto_thr if conf_threshold is None else float(conf_threshold), 0.52)
    hi = (conf >= eff_thr) & (vis >= 0.80)
    if int(np.sum(hi)) < max(3, min(15, n // 4)):
        hi = (conf >= 0.50) & (vis >= 0.70)
    c_tight_probe = eff_thr
    if int(np.sum(hi)) >= 40:
        cv_hi = conf[hi]
        med_cv = float(np.median(cv_hi))
        if med_cv >= 0.95:
            mad_cv = float(np.median(np.abs(cv_hi - med_cv)))
            q25_c, q75_c = np.percentile(cv_hi, [25.0, 75.0])
            sig_cv = max(mad_cv / 0.67448975, float(q75_c - q25_c) * 0.7413)
            c_tight = med_cv - max(0.015, 10.0 * sig_cv)
            cand_hi = hi & (conf >= c_tight)
            if int(np.sum(cand_hi)) >= int(0.90 * np.sum(hi)):
                hi = cand_hi
                c_tight_probe = max(eff_thr, c_tight)
    piv_sm = _prepare_smooth_pivots(result.pivots, n, W, Hh, valid_mask=hi if np.any(hi) else None)
    p_hd, A, g = decompose_homography_local(Hs, piv_sm)
    log_s, theta, u00, u01, u11 = _decompose_polar_2x2(A)
    hi_idx = np.where(hi)[0]
    if len(hi_idx) < max(3, min(15, n // 4)):
        return "homography", {"reason": "few_high_conf_frames"}

    # Interpolar huecos y suavizar por plano (sin arrastrar a través de cortes reales)
    xs_all = np.arange(n, dtype=np.float64)
    cuts = detect_homography_cuts(Hs, piv_sm) if n >= 10 else []
    bounds = [0] + [c for c in cuts if 0 < c < n] + [n]

    def _sm_robust(vec: np.ndarray, mwin: int = 9, swin: int = 21) -> np.ndarray:
        vi = np.interp(xs_all, hi_idx, vec[hi_idx])
        out = vi.copy()
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg_len = b1 - b0
            if seg_len >= 11:
                seg = _robust_median_1d(vi[b0:b1], min(mwin, seg_len if seg_len % 2 == 1 else seg_len - 1))
                out[b0:b1] = _savgol_1d(seg, min(swin, seg_len if seg_len % 2 == 1 else seg_len - 1), 2)
            elif seg_len >= 5:
                out[b0:b1] = _savgol_1d(vi[b0:b1], 5, 2)
        return out

    g_sm = np.column_stack([_sm_robust(g[:, 0], 9, 21), _sm_robust(g[:, 1], 9, 21)])
    u00_sm = _sm_robust(u00, 9, 21)
    u01_sm = _sm_robust(u01, 9, 21)
    u11_sm = _sm_robust(u11, 9, 21)
    th_sm = _sm_robust(theta, 9, 21)
    ls_sm = _savgol_1d(np.interp(xs_all, hi_idx, log_s[hi_idx]), 11, 2) if n >= 11 else np.interp(xs_all, hi_idx, log_s[hi_idx])
    ph_sm = np.column_stack([
        _savgol_1d(np.interp(xs_all, hi_idx, p_hd[hi_idx, 0]), 7, 2) if n >= 7 else np.interp(xs_all, hi_idx, p_hd[hi_idx, 0]),
        _savgol_1d(np.interp(xs_all, hi_idx, p_hd[hi_idx, 1]), 7, 2) if n >= 7 else np.interp(xs_all, hi_idx, p_hd[hi_idx, 1]),
    ])

    corners_h = np.array([[0.0, 0.0, 1.0], [float(W), 0.0, 1.0], [0.0, float(Hh), 1.0], [float(W), float(Hh), 1.0]], dtype=np.float64)

    def _corner_diff_pcts(Hs_a: np.ndarray, Hs_b: np.ndarray) -> Tuple[float, float, float]:
        ca = np.einsum("nij,kj->nki", Hs_a[hi_idx], corners_h)
        ca = ca[:, :, :2] / ca[:, :, 2:3]
        cb = np.einsum("nij,kj->nki", Hs_b[hi_idx], corners_h)
        cb = cb[:, :, :2] / cb[:, :, 2:3]
        d = np.linalg.norm(ca - cb, axis=2).max(axis=1)
        # Máximo sostenido durante >= 6 frames contiguos reales (captura intros/outros 3D o con
        # rotación que duren < 1% de la canción y queden por encima del percentil 99, ej. ChasmonauteKids).
        sust = 0.0
        min_run = 6
        if len(hi_idx) >= min_run:
            # Separar en tramos contiguos de `hi_idx`
            breaks = np.where(np.diff(hi_idx) > 1)[0] + 1
            for r0, r1 in zip([0] + breaks.tolist(), breaks.tolist() + [len(hi_idx)]):
                if r1 - r0 >= min_run:
                    win_v = np.lib.stride_tricks.sliding_window_view(d[r0:r1], min_run)
                    sust = max(sust, float(np.max(np.min(win_v, axis=1))))
        return float(np.percentile(d, 99)), float(np.percentile(d, 95)), sust

    zeros_g = np.zeros_like(g)
    ones = np.ones(n, dtype=np.float64)
    zeros = np.zeros(n, dtype=np.float64)

    A_sm = _compose_polar_2x2(ls_sm, th_sm, u00_sm, u01_sm, u11_sm)
    Hf_s = compose_homography_local(ph_sm, A_sm, g_sm, piv_sm)
    Ha_s = compose_homography_local(ph_sm, A_sm, zeros_g, piv_sm)
    Hs_s = compose_homography_local(ph_sm, _compose_polar_2x2(ls_sm, th_sm, ones, zeros, ones), zeros_g, piv_sm)
    H2_s = compose_homography_local(ph_sm, _compose_polar_2x2(ls_sm, zeros, ones, zeros, ones), zeros_g, piv_sm)

    persp_px, persp_p95, persp_sust = _corner_diff_pcts(Hf_s, Ha_s)
    shear_px, shear_p95, shear_sust = _corner_diff_pcts(Ha_s, Hs_s)
    rot_px, rot_p95, rot_sust = _corner_diff_pcts(Hs_s, H2_s)

    diag_r = 0.5 * float(np.hypot(W, Hh))
    sig_g = max(
        float(np.hypot(masked_noise_sigma_1d(g[:, 0], hi) * (W * 0.5) * diag_r, masked_noise_sigma_1d(g[:, 1], hi) * (Hh * 0.5) * diag_r)),
        0.04,
    )
    res_g = float(np.hypot(
        np.median(np.abs(g[hi, 0] - g_sm[hi, 0])) / 0.6745 * (W * 0.5) * diag_r,
        np.median(np.abs(g[hi, 1] - g_sm[hi, 1])) / 0.6745 * (Hh * 0.5) * diag_r,
    ))
    sig_sh = max(float(np.hypot(0.5 * masked_noise_sigma_1d(u00 - u11, hi), masked_noise_sigma_1d(u01, hi))) * diag_r, 0.04)
    sig_r = max(masked_noise_sigma_1d(theta, hi) * diag_r, 0.04)

    snr_p = float(persp_px / max(sig_g, res_g))
    snr_s = float(shear_px / sig_sh)
    snr_r = float(rot_px / sig_r)

    # Etapa 1: decisión geométrica robusta al ruido
    has_persp = (persp_px >= persp_px_thr) and (snr_p >= 18.0 or persp_p95 >= 25.0)
    has_shear = (shear_px >= shear_px_thr) and (snr_s >= 20.0 or shear_p95 >= 12.0)
    has_rot = (rot_px >= rot_px_thr) and (snr_r >= 15.0 or rot_p95 >= 6.0)

    # Etapa 2: verificación directa Edge-ZNCC en fotogramas pico (cuando algún DOF supera el umbral
    # en p99 O tiene un tramo sostenido >=6F claro, ej. outro con rotación/tilt <1% de la canción).
    probe_stats = None
    any_sust = (persp_sust >= 12.0) or (shear_sust >= 8.0) or (rot_sust >= 5.0)
    any_candidate = (persp_px >= persp_px_thr) or (shear_px >= shear_px_thr) or (rot_px >= rot_px_thr) or any_sust
    if probe_frames and any_candidate:
        # Excluir frames justo en el borde (±5 F) de un tramo de baja confianza (cortina/fade como
        # Buttons f=422), permitiendo salidas limpias por borde de cuadro (conf >= eff_thr, vis >= 0.70 en ±2 F).
        unpen_conf = np.where((vis >= 0.25) & (vis < 0.55), conf / np.maximum(vis / 0.55, 1e-6), conf)
        conf_ok_arr = unpen_conf >= eff_thr
        vis_ok_arr = vis >= 0.70
        interior_probes = [
            pf for pf in probe_frames
            if (0 <= int(pf["frame_idx"]) < n)
            and bool(np.all(conf_ok_arr[max(0, int(pf["frame_idx"]) - 5) : min(n, int(pf["frame_idx"]) + 6)]))
            and bool(np.all(vis_ok_arr[max(0, int(pf["frame_idx"]) - 2) : min(n, int(pf["frame_idx"]) + 3)]))
        ]
        use_probes = interior_probes if len(interior_probes) >= 2 else probe_frames
        if c_tight_probe > eff_thr:
            tight_probes = [pf for pf in use_probes if float(pf.get("conf", 0.0)) >= c_tight_probe]
            if len(tight_probes) >= 2:
                use_probes = tight_probes
        probe_stats = verify_motion_model_probes(
            use_probes, W, Hh, min_conf=max(eff_thr, 0.56), use_color=use_color_probes
        )
        if probe_stats is not None and probe_stats.get("all_glitch"):
            # Every candidate peak probe failed chromatic-split / edge-integrity checks:
            # tighten Stage-1 fallback SNR gates so transient glitch bursts cannot promote to 3D/Affine.
            has_persp = (persp_px >= persp_px_thr) and (snr_p >= 45.0 or persp_p95 >= 25.0)
            has_shear = (shear_px >= shear_px_thr) and (snr_s >= 45.0 or shear_p95 >= 12.0)
            has_rot = (rot_px >= rot_px_thr) and (snr_r >= 35.0 or rot_p95 >= 6.0)
        elif probe_stats is not None:
            d_hp_2 = float(probe_stats.get("d_hom_pos_2nd", 0.0))
            d_hp_m = float(probe_stats.get("d_hom_pos_max", 0.0))
            d_ap_2 = float(probe_stats.get("d_aff_pos_2nd", d_hp_2))
            d_ap_m = float(probe_stats.get("d_aff_pos_max", d_hp_m))
            # Exigir también ganancia real frente a `pos_scale`: evita que una cancelación falsa
            # perspectiva+sesgo (donde 3D>afín pero 3D<2D, ej. capa lisa en NaughtyGirl) pase como 3D.
            if persp_px >= persp_px_thr:
                has_persp = (
                    (probe_stats["d_hom_aff_2nd"] >= 0.0015 and d_hp_2 >= 0.0015)
                    or (
                        probe_stats["d_hom_aff_max"] >= 0.0040
                        and d_hp_m >= 0.0040
                        and snr_p >= 12.0
                        and (persp_p95 >= 10.0 or probe_stats["d_hom_aff_2nd"] >= 0.0008)
                    )
                    or (snr_p >= 60.0 and persp_px >= 3.0 and d_hp_2 >= 0.0)
                )
            elif persp_sust >= 12.0:
                has_persp = (
                    (probe_stats["d_hom_aff_2nd"] >= 0.0040 and d_hp_2 >= 0.0040)
                    or (persp_sust >= 20.0 and probe_stats["d_hom_aff_max"] >= 0.020 and d_hp_m >= 0.020)
                )
            if shear_px >= shear_px_thr:
                has_shear = (
                    (probe_stats["d_aff_sim_2nd"] >= 0.0012 and d_ap_2 >= 0.0012)
                    or (
                        probe_stats["d_aff_sim_max"] >= 0.0035
                        and d_ap_m >= 0.0035
                        and snr_s >= 12.0
                        and (shear_p95 >= 5.0 or probe_stats["d_aff_sim_2nd"] >= 0.0006)
                    )
                    or (snr_s >= 60.0 and shear_px >= 2.5 and d_ap_2 >= 0.0)
                )
            elif shear_sust >= 8.0:
                has_shear = (
                    (probe_stats["d_aff_sim_2nd"] >= 0.0040 and d_ap_2 >= 0.0040)
                    or (shear_sust >= 15.0 and probe_stats["d_aff_sim_max"] >= 0.020 and d_ap_m >= 0.020)
                )
            if rot_px >= rot_px_thr:
                has_rot = (
                    (probe_stats["d_sim_pos_2nd"] >= 0.0010)
                    or (probe_stats["d_sim_pos_max"] >= 0.0030 and snr_r >= 10.0 and (rot_p95 >= 3.0 or probe_stats["d_sim_pos_2nd"] >= 0.0005))
                    or (snr_r >= 50.0 and rot_px >= 2.0 and probe_stats["d_sim_pos_2nd"] >= 0.0)
                )
            elif rot_sust >= 5.0:
                has_rot = (
                    (probe_stats["d_sim_pos_2nd"] >= 0.0040)
                    or (rot_sust >= 12.0 and probe_stats["d_sim_pos_max"] >= 0.015)
                )

    max_rot_deg = float(np.percentile(np.abs(np.degrees(th_sm[hi])), 99))
    info: dict = {
        "persp_px_p99": round(persp_px, 3),
        "shear_px_p99": round(shear_px, 3),
        "rot_px_p99": round(rot_px, 3),
        "rot_deg_p99": round(max_rot_deg, 4),
        "snr_persp": round(snr_p, 1),
        "snr_shear": round(snr_s, 1),
        "snr_rot": round(snr_r, 1),
        "classify_conf_thr": round(eff_thr, 3),
    }
    if probe_stats is not None:
        info.update(probe_stats)

    src_c = np.float32([[0, 0], [W, 0], [0, Hh], [W, Hh]]).reshape(-1, 1, 2)

    if not has_persp and not has_shear and not has_rot:
        arr2d = homographies_to_transform_2d_pivot(Hs, piv_sm, W, Hh)
        result.kind = "transform_2d"
        result.raw_data = arr2d.copy()
        result.data = arr2d.copy()
        result.mode_name = "Auto → Pure 2D (Position + Scale)"
        return "pos_scale", info

    if not has_persp and not has_shear:
        A_sim = _compose_polar_2x2(log_s, theta, ones, zeros, ones)
        Hs_sim = compose_homography_local(p_hd, A_sim, zeros_g, piv_sm)
        c_out = np.array([cv2.perspectiveTransform(src_c, Hs_sim[i]).reshape(4, 2) for i in range(n)], dtype=np.float64)
        result.raw_data = c_out.copy()
        result.data = c_out.copy()
        result.mode_name = "Auto → Similarity (Pos + Scale + Rot)"
        return "similarity", info

    if not has_persp:
        Hs_aff = compose_homography_local(p_hd, A, zeros_g, piv_sm)
        c_out = np.array([cv2.perspectiveTransform(src_c, Hs_aff[i]).reshape(4, 2) for i in range(n)], dtype=np.float64)
        result.raw_data = c_out.copy()
        result.data = c_out.copy()
        result.mode_name = "Auto → Affine (No 3D perspective)"
        return "affine", info

    result.mode_name = "Auto → Full 3D (Perspective)"
    return "homography", info


# ------------------ Filtros generales (2D y modo manual) ------------------

def detect_cut_indices(data: np.ndarray, sensitivity: float = 1.0) -> List[int]:
    """
    Detecta cortes bruscos de cámara (cambios de plano instantáneos) para evitar que
    el suavizado genere rebotes o arrastre a través de un corte.
    Devuelve los índices `i` donde comienza un nuevo plano.
    """
    arr = np.asarray(data, dtype=np.float64)
    n = arr.shape[0]
    if n < 5:
        return []

    if arr.ndim == 3:
        steps = np.linalg.norm(arr[1:] - arr[:-1], axis=2).mean(axis=1)
        min_floor = 70.0
    else:
        pos_step = np.linalg.norm(arr[1:, :2] - arr[:-1, :2], axis=1)
        sc_step = np.abs(arr[1:, 2] - arr[:-1, 2]) * 4.0 if arr.shape[1] >= 3 else 0.0
        steps = pos_step + sc_step
        min_floor = 45.0

    med = float(np.median(steps))
    mad = float(np.median(np.abs(steps - med)))
    thr = max(min_floor, med + 9.0 * max(mad, 1.5)) / max(0.25, float(sensitivity))

    cuts: List[int] = []
    for idx in range(len(steps)):
        if steps[idx] > thr:
            frame_cut = idx + 1
            if not cuts or (frame_cut - cuts[-1]) >= 3:
                cuts.append(frame_cut)
    return cuts


def _smooth_segment(flat_seg: np.ndarray, median_win: int, savgol_win: int, savgol_poly: int) -> np.ndarray:
    seg = flat_seg.copy()
    n = seg.shape[0]
    if n < 3:
        return seg

    if median_win and median_win >= 3:
        w = int(median_win)
        if w % 2 == 0:
            w += 1
        if n >= w:
            for c in range(seg.shape[1]):
                seg[:, c] = _median_1d(seg[:, c], w)

    if savgol_win and savgol_win >= 5:
        for c in range(seg.shape[1]):
            seg[:, c] = _savgol_1d(seg[:, c], int(savgol_win), int(savgol_poly))
    return seg


def smooth_array(
    data: np.ndarray,
    median_win: int = 0,
    savgol_win: int = 0,
    savgol_poly: int = 2,
    respect_cuts: bool = True,
    cut_sensitivity: float = 1.0,
) -> np.ndarray:
    """
    Suaviza un arreglo 2D (N, D) o 3D (N, 4, 2) por cada canal independiente.
    Con respect_cuts=True, detecta cortes de cámara y suaviza cada plano por separado.
    """
    arr = np.asarray(data, dtype=np.float64).copy()
    n = arr.shape[0]
    if n < 3:
        return arr

    orig_shape = arr.shape
    flat = arr.reshape(n, -1)

    if respect_cuts:
        cuts = detect_cut_indices(arr, sensitivity=cut_sensitivity)
        bounds = [0] + cuts + [n]
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            if b1 - b0 >= 3:
                flat[b0:b1] = _smooth_segment(flat[b0:b1], median_win, savgol_win, savgol_poly)
    else:
        flat = _smooth_segment(flat, median_win, savgol_win, savgol_poly)

    return flat.reshape(orig_shape)


def interpolate_low_confidence(
    data: np.ndarray,
    confidences: np.ndarray,
    threshold: float,
) -> Tuple[np.ndarray, int]:
    """
    Interpola linealmente los fotogramas con confianza inferior al umbral
    usando los fotogramas válidos más cercanos antes y después.
    """
    arr = np.asarray(data, dtype=np.float64).copy()
    conf = np.asarray(confidences, dtype=np.float64)
    n = arr.shape[0]
    if n == 0:
        return arr, 0

    good_idx = np.where(conf >= threshold)[0]
    bad_idx = np.where(conf < threshold)[0]
    if len(good_idx) == 0 or len(bad_idx) == 0:
        return arr, 0

    orig_shape = arr.shape
    flat = arr.reshape(n, -1)
    for c in range(flat.shape[1]):
        flat[bad_idx, c] = np.interp(bad_idx, good_idx, flat[good_idx, c])

    return flat.reshape(orig_shape), int(len(bad_idx))


def interpolate_range(data: np.ndarray, start_idx: int, end_idx: int) -> np.ndarray:
    """
    Interpola un tramo manual [start_idx .. end_idx] usando los extremos
    start_idx - 1 y end_idx + 1 (útil para arreglar flashes o entradas).
    """
    arr = np.asarray(data, dtype=np.float64).copy()
    n = arr.shape[0]
    if n < 2:
        return arr
    s = max(0, min(n - 1, int(start_idx)))
    e = max(s, min(n - 1, int(end_idx)))

    orig_shape = arr.shape
    flat = arr.reshape(n, -1)

    left = max(0, s - 1)
    right = min(n - 1, e + 1)

    if left == s and right == e:
        return arr

    if s == 0:
        flat[s : e + 1] = flat[right]
    elif e == n - 1:
        flat[s : e + 1] = flat[left]
    else:
        xs = np.arange(s, e + 1, dtype=np.float64)
        for c in range(flat.shape[1]):
            flat[s : e + 1, c] = np.interp(xs, [float(left), float(right)], [flat[left, c], flat[right, c]])

    return flat.reshape(orig_shape)


def apply_postprocess(
    result,
    smooth_preset: str = "auto",
    median_win: int = 0,
    savgol_win: int = 0,
    conf_threshold: float = 0.45,
    repair_bad: bool = True,
    respect_cuts: bool = True,
    from_raw: bool = True,
    auto_conf: bool = False,
) -> Tuple[List[int], int]:
    """
    Aplica reparación y suavizado de forma idempotente (si from_raw=True parte de raw_data,
    evitando sobre-suavizar al pulsar varias veces).
    - `smooth_preset="auto"`: calcula automáticamente ventanas Savitzky-Golay óptimas por canal
      a partir del ruido blanco real del mapa (y activa SG adaptativo en canales 3D ultra-limpios).
    - `auto_conf=True`: deriva el umbral de confianza automáticamente desde la distribución ZNCC.
    Devuelve (cortes_detectados, frames_reparados).
    """
    base = result.raw_data.copy() if from_raw else result.data.copy()
    if from_raw:
        if hasattr(result, "pre_edge_data"):
            result.pre_edge_data = None
        if hasattr(result, "edge_feather"):
            result.edge_feather = None
        if hasattr(result, "edge_feather_spans"):
            result.edge_feather_spans = None
        if hasattr(result, "alpha_edge_mode"):
            result.alpha_edge_mode = "off"
    n = base.shape[0]
    if n < 2:
        result.data = base
        return [], 0

    eff_conf = (
        compute_auto_conf_threshold(result.confidences, result.visibilities, default=conf_threshold)
        if auto_conf
        else float(conf_threshold)
    )
    info = dict(getattr(result, "auto_info", None) or {})
    info["conf_threshold"] = round(eff_conf, 3)
    info["auto_conf"] = bool(auto_conf)
    info["smooth_preset"] = smooth_preset
    # Limpiar claves de suavizado previas para reflejar exactamente la última ejecución
    for k in ("win_3d", "win_2d", "ad_sr", "ad_sh", "ad_g", "sig_pos", "sig_sr_c", "sig_sh_c", "sig_g_c", "sig_sc_pct", "sig_sc_c"):
        info.pop(k, None)

    preset_key = smooth_preset if smooth_preset in SMOOTH_PRESETS else "custom"
    preset_cfg = SMOOTH_PRESETS[preset_key][1]

    if result.kind == "corner_pin_3d" and preset_key != "custom":
        if preset_key == "off":
            if repair_bad:
                out, cuts, fixed = smooth_homography_local(
                    base, result.width, result.height,
                    pivots=result.pivots, confidences=result.confidences,
                    visibilities=result.visibilities, conf_threshold=eff_conf,
                    repair_bad=True, respect_cuts=respect_cuts,
                    win_pivot=0, win_scale_rot=0, win_shear=0, win_persp=0,
                )
                result.data = out
                info["repaired"] = int(fixed)
                info["cuts"] = int(len(cuts))
                result.auto_info = info
                return cuts, fixed
            result.data = base
            info["repaired"] = 0
            info["cuts"] = 0
            result.auto_info = info
            return [], 0

        ad_sr = ad_sh = ad_g = g_direct = False
        if preset_key == "auto":
            Hs = _corners_seq_to_hs(base, result.width, result.height)
            c_arr = (
                np.asarray(result.confidences, dtype=np.float64)
                if (result.confidences is not None and len(result.confidences) == n)
                else np.ones(n, dtype=np.float64)
            )
            v_arr = (
                np.asarray(result.visibilities, dtype=np.float64)
                if (result.visibilities is not None and len(result.visibilities) == n)
                else np.ones(n, dtype=np.float64)
            )
            vm_a = (c_arr >= eff_conf) & (v_arr >= 0.35)
            piv_sm = _prepare_smooth_pivots(result.pivots, n, result.width, result.height, valid_mask=vm_a if np.any(vm_a) else None)
            p_hd, A, g = decompose_homography_local(Hs, piv_sm)
            log_s, theta, u00, u01, u11 = _decompose_polar_2x2(A)
            auto3 = compute_auto_smooth_3d(
                Hs, piv_sm, p_hd, log_s, theta, u00, u01, u11, g,
                c_arr, v_arr, result.width, result.height,
                fps=float(getattr(result, "fps", 25.0) or 25.0),
                conf_threshold=eff_conf,
            )
            wp, wsr, wsh, wg = auto3["piv"], auto3["sr"], auto3["sh"], auto3["g"]
            ad_sr, ad_sh, ad_g = auto3["ad_sr"], auto3["ad_sh"], auto3["ad_g"]
            g_direct = bool((not ad_g) and float(auto3.get("sig_g_c", 0.0)) >= 1.75)
            info.update({
                "win_3d": (wp, wsr, wsh, wg),
                "ad_sr": ad_sr, "ad_sh": ad_sh, "ad_g": ad_g,
                "sig_pos": auto3["sig_pos"], "sig_sr_c": auto3["sig_sr_c"],
                "sig_sh_c": auto3["sig_sh_c"], "sig_g_c": auto3["sig_g_c"],
            })
        else:
            wp, wsr, wsh, wg = preset_cfg["piv"], preset_cfg["sr"], preset_cfg["sh"], preset_cfg["g"]
            info["win_3d"] = (wp, wsr, wsh, wg)

        out, cuts, fixed = smooth_homography_local(
            base, result.width, result.height,
            pivots=result.pivots, confidences=result.confidences,
            visibilities=result.visibilities, conf_threshold=eff_conf,
            repair_bad=repair_bad, respect_cuts=respect_cuts,
            win_pivot=wp, win_scale_rot=wsr, win_shear=wsh, win_persp=wg,
            adaptive_sr=ad_sr, adaptive_sh=ad_sh, adaptive_g=ad_g, g_direct=g_direct,
        )
        result.data = out
        info["repaired"] = int(fixed)
        info["cuts"] = int(len(cuts))
        result.auto_info = info
        return cuts, fixed

    # Modo 2D o manual clásico
    fixed = 0
    dim_kept_2d = np.zeros(n, dtype=bool)
    if repair_bad and n > 2 and len(result.confidences) == n:
        c2 = np.asarray(result.confidences, dtype=np.float64)
        v2 = (
            np.asarray(result.visibilities, dtype=np.float64)
            if (result.visibilities is not None and len(result.visibilities) == n)
            else None
        )
        if result.kind == "transform_2d" and base.ndim == 2 and base.shape[1] >= 3 and v2 is not None and np.any(c2 >= eff_conf):
            good2 = c2 >= eff_conf
            # 1) Encadenar entradas/salidas parciales limpias por borde (`0.0010 <= vis < 0.55`)
            pc2 = (~good2) & (v2 >= 0.0010) & (v2 < 0.55)
            if np.any(pc2):
                rcc2 = np.where(pc2, c2 / np.maximum(v2 / 0.55, 1e-6), c2)
                hv2 = c2[good2 & (v2 >= 0.65)]
                med_g2 = float(np.median(hv2)) if len(hv2) else float(eff_conf)
                for rng, step_d in ((range(n - 2, -1, -1), +1), (range(1, n), -1)):
                    for idx in rng:
                        nb = idx + step_d
                        if not (pc2[idx] and good2[nb]):
                            continue
                        vi = float(v2[idx])
                        dp2 = float(np.hypot(base[idx, 0] - base[nb, 0], base[idx, 1] - base[nb, 1]))
                        ds2 = abs(float(base[idx, 2] - base[nb, 2])) / max(float(base[nb, 2]), 1.0)
                        if vi >= 0.22:
                            thr2 = max(0.95, float(eff_conf) + 0.06) if med_g2 >= 0.93 else max(0.62, med_g2 - 0.12)
                            if rcc2[idx] >= thr2 and dp2 <= 95.0 and ds2 <= 0.22:
                                good2[idx] = True
                        elif vi <= float(v2[nb]) + 0.05:
                            thr2 = 0.65 if vi < 0.01 else min(0.76, max(0.46, med_g2 - 0.26))
                            if rcc2[idx] >= thr2 and dp2 <= 85.0 and ds2 <= 0.05:
                                good2[idx] = True
            # 2) Proteger tramos oscuros/con halo bien rastreados (>=6 F, ej. NaughtyGirl intro/outro),
            # segmentando por `cand_dim` para que un intro vacío (conf~0.1) antes del tramo oscuro no
            # diluya su mediana y lo descarte.
            if eff_conf > 0.72:
                cand_dim2 = (~good2) & (c2 >= 0.68) & (v2 >= 0.75)
                i_s = 0
                while i_s < n:
                    if not cand_dim2[i_s]:
                        i_s += 1
                        continue
                    i_e = i_s
                    while i_e < n and cand_dim2[i_e]:
                        i_e += 1
                    slen = i_e - i_s
                    if slen >= 4:
                        sc_sp = c2[i_s:i_e]
                        vs_sp = v2[i_s:i_e]
                        if (
                            float(np.median(sc_sp)) >= 0.72
                            and float(np.percentile(sc_sp, 10)) >= 0.68
                            and float(np.percentile(vs_sp, 10)) >= 0.75
                        ):
                            has_adj = False
                            ok_edges = True
                            for b_in, b_out in ((i_s, i_s - 1), (i_e - 1, i_e)):
                                if 0 <= b_out < n and good2[b_out]:
                                    has_adj = True
                                    dp_b = float(np.hypot(base[b_in, 0] - base[b_out, 0], base[b_in, 1] - base[b_out, 1]))
                                    ds_b = abs(float(base[b_in, 2] - base[b_out, 2]))
                                    if dp_b > 18.0 or ds_b > 2.8:
                                        ok_edges = False
                                        break
                            if has_adj and ok_edges:
                                acc_p = np.hypot(
                                    base[i_s + 2 : i_e, 0] - 2.0 * base[i_s + 1 : i_e - 1, 0] + base[i_s : i_e - 2, 0],
                                    base[i_s + 2 : i_e, 1] - 2.0 * base[i_s + 1 : i_e - 1, 1] + base[i_s : i_e - 2, 1],
                                )
                                acc_s = np.abs(base[i_s + 2 : i_e, 2] - 2.0 * base[i_s + 1 : i_e - 1, 2] + base[i_s : i_e - 2, 2])
                                med_sc_sp = float(np.median(sc_sp))
                                if med_sc_sp >= 0.78 and float(np.min(sc_sp)) >= 0.75:
                                    max_ap, max_as = 4.5, 1.80
                                elif med_sc_sp >= 0.76:
                                    max_ap, max_as = 3.0, 1.25
                                else:
                                    max_ap, max_as = 1.8, 0.55
                                if float(np.median(acc_p)) <= max_ap and float(np.median(acc_s)) <= max_as:
                                    dim_kept_2d[i_s:i_e] = True
                    i_s = i_e
                if np.any(dim_kept_2d):
                    good2 = good2 | dim_kept_2d
            if np.any(good2) and np.any(~good2):
                g_idx = np.where(good2)[0]
                b_idx = np.where(~good2)[0]
                for col_k in range(base.shape[1]):
                    base[b_idx, col_k] = np.interp(b_idx, g_idx, base[g_idx, col_k])
                fixed = int(len(b_idx))
        else:
            base, fixed = interpolate_low_confidence(base, result.confidences, eff_conf)

    mw, sw_pos, sw_sc = median_win, savgol_win, savgol_win
    if preset_key == "off":
        mw, sw_pos, sw_sc = 0, 0, 0
    elif preset_key == "auto" and result.kind == "transform_2d":
        auto2 = compute_auto_smooth_2d(
            base, result.confidences, result.width, result.height,
            fps=float(getattr(result, "fps", 25.0) or 25.0),
            conf_threshold=eff_conf,
        )
        mw = 0
        sw_pos, sw_sc = auto2["w_pos"], auto2["w_sc"]
        info.update({
            "win_2d": (sw_pos, sw_sc),
            "sig_pos": auto2["sig_pos"],
            "sig_sc_pct": auto2["sig_sc_pct"],
            "sig_sc_c": auto2["sig_sc_c"],
        })
    elif preset_cfg is not None:
        mw, sw_pos, sw_sc = 0, preset_cfg["sg_2d"], preset_cfg["sg_2d"]
        info["win_2d"] = (sw_pos, sw_sc)

    cuts = []
    if (mw >= 3 or sw_pos >= 5 or sw_sc >= 5) and n >= 3:
        cuts = detect_cut_indices(base) if respect_cuts else []
        if preset_key != "custom" and mw == 0:
            # En perfiles automáticos 2D usa Savitzky-Golay adaptativo al ruido (preserva eases/zooms rápidos)
            flat = base.reshape(n, -1).copy()
            bounds = [0] + cuts + [n]
            for b0, b1 in zip(bounds[:-1], bounds[1:]):
                if b1 - b0 >= 5:
                    for c in range(flat.shape[1]):
                        wc = sw_sc if (result.kind == "transform_2d" and c == 2) else sw_pos
                        if wc >= 5:
                            flat[b0:b1, c] = _savgol_adaptive_1d(flat[b0:b1, c], int(wc), 2)
            # Suavizado ligero adicional únicamente dentro de tramos oscuros/con halo preservados (`dim_kept_2d`)
            if np.any(dim_kept_2d) and result.kind == "transform_2d":
                wd_p = max(int(sw_pos), 7)
                wd_s = max(int(sw_sc), 9)
                i_s = 0
                while i_s < n:
                    if not dim_kept_2d[i_s]:
                        i_s += 1
                        continue
                    i_e = i_s
                    while i_e < n and dim_kept_2d[i_e]:
                        i_e += 1
                    if i_e - i_s >= 7:
                        pl = max(0, i_s - 5)
                        pr = min(n, i_e + 5)
                        # No cruzar un corte de cámara
                        for ct_i in cuts:
                            if pl < ct_i <= i_s:
                                pl = ct_i
                            if i_e <= ct_i < pr:
                                pr = ct_i
                        if pr - pl >= 7:
                            si = slice(i_s - pl, i_e - pl)
                            flat[i_s:i_e, 0] = _savgol_1d(flat[pl:pr, 0], wd_p, 2)[si]
                            flat[i_s:i_e, 1] = _savgol_1d(flat[pl:pr, 1], wd_p, 2)[si]
                            flat[i_s:i_e, 2] = _savgol_1d(flat[pl:pr, 2], wd_s, 2)[si]
                    i_s = i_e
            base = flat.reshape(base.shape)
        else:
            base = smooth_array(base, median_win=mw, savgol_win=sw_pos, respect_cuts=respect_cuts)

    result.data = base
    info["repaired"] = int(fixed)
    info["cuts"] = int(len(cuts))
    result.auto_info = info
    return cuts, fixed
