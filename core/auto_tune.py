"""
Auto-calibración basada en datos del mapa (v1.5).

Selecciona automáticamente, sin ajuste manual por canción:
  1. Umbral adaptativo de confianza (`compute_auto_conf_threshold`) según la mediana y
     dispersión robusta (MAD / IQR) de los fotogramas válidos del propio mapa.
  2. Modelo de cámara más simple y exacto (2D `pos_scale`, `similarity`, `affine`, `homography`)
     combinando:
       - Filtrado temporal robusto (mediana + Savitzky-Golay por plano) y SNR señal/ruido
         para no confundir ruido de palanca en coaches pequeños con perspectiva 3D real.
       - Verificación directa de Edge-ZNCC sobre hasta 10 fotogramas pico cacheados en RAM
         (`PeakProbeCollector` + `verify_motion_model_probes`, ~1.5 MB JPEG, cero lecturas extra).
  3. Ventanas de suavizado Savitzky-Golay por canal (`compute_auto_smooth_3d` / `_2d`)
     derivadas del ruido blanco real (MAD de 3.ª derivada en pivote fijo, escalado por FPS),
     activando suavizado adaptativo en canales 3D ultra-limpios para preservar sacudidas
     rápidas intencionales (ej. 12.5 Hz) y picos de inclinación sin redondearlos.
"""
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

try:
    from scipy.ndimage import median_filter as _scipy_median
except Exception:
    _scipy_median = None


def color_grad_mag(img: np.ndarray) -> np.ndarray:
    """
    Magnitud máxima de gradiente Sobel 3x3 entre canales BGR (o gris si es 2D).
    Detecta contornos de vestuario incluso con colores recolorizados, inversión R↔B
    o bordes isoluminantes donde la escala de grises pierde contraste.
    """
    f = img.astype(np.float32, copy=False)
    gx = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    sq = gx * gx + gy * gy
    if sq.ndim == 3:
        sq = np.max(sq, axis=2)
    return np.sqrt(sq)


def color_grad_mag_u8(img: np.ndarray) -> np.ndarray:
    """Versión uint8 escalada de `color_grad_mag` lista para SIFT sobre bordes."""
    g = color_grad_mag(img)
    p99 = float(np.percentile(g, 99.5)) if g.size else 0.0
    scale = (240.0 / p99) if p99 > 1e-3 else 1.0
    return np.clip(g * scale, 0.0, 255.0).astype(np.uint8)


def _robust_median_1d(y: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    if size < 3 or n < size:
        return arr.copy()
    w = int(size) | 1
    if _scipy_median is not None:
        return _scipy_median(arr, size=w, mode="nearest")
    half = w // 2
    padded = np.pad(arr, half, mode="edge")
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = float(np.median(padded[i : i + w]))
    return out


def masked_noise_sigma_1d(y: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    """
    Estima la desviación estándar de ruido blanco (MAD de 3.ª derivada) usando
    únicamente cuádruples contiguos de fotogramas válidos para no contaminar con huecos.
    """
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    if n < 6:
        return 0.0
    if mask is not None and len(mask) == n:
        m = np.asarray(mask, dtype=bool)
        ok = m[:-3] & m[1:-2] & m[2:-1] & m[3:]
        if int(ok.sum()) >= 20:
            d3 = arr[3:] - 3.0 * arr[2:-1] + 3.0 * arr[1:-2] - arr[:-3]
            d3 = d3[ok]
            med = float(np.median(d3))
            mad = float(np.median(np.abs(d3 - med)))
            return mad / (0.67448975 * np.sqrt(20.0))
        sub = arr[m]
        if len(sub) >= 6:
            arr = sub
    d3 = np.diff(arr, 3)
    med = float(np.median(d3))
    mad = float(np.median(np.abs(d3 - med)))
    return mad / (0.67448975 * np.sqrt(20.0))


def fixed_pivot_pos_sigma(
    Hs: np.ndarray,
    pivots: np.ndarray,
    mask: np.ndarray,
) -> float:
    """
    Estima el ruido blanco real de traslación de cámara (px en el centroide del coach)
    evaluando cada cuádruple contiguo en un mismo punto fijo local `pivots[i+1]`.
    Elimina por completo el acoplamiento con el movimiento del centroide del bailarín
    y el efecto palanca de escala/rotación/perspectiva respecto al origen (0, 0).
    """
    n = len(Hs)
    if n < 6:
        return 0.0
    m = np.asarray(mask, dtype=bool)
    ok_idx = np.where(m[:-3] & m[1:-2] & m[2:-1] & m[3:])[0]
    if len(ok_idx) < 12:
        return 0.0

    # Inversas precalculadas solo una vez
    Hinvs = np.linalg.inv(Hs)
    # Evaluar H_inv[k] en c = (piv[i+1, 0], piv[i+1, 1], 1) para k = i, i+1, i+2, i+3
    pts = np.ones((len(ok_idx), 3), dtype=np.float64)
    pts[:, :2] = pivots[ok_idx + 1]

    def _eval(shift: int) -> np.ndarray:
        q = np.einsum("nij,nj->ni", Hinvs[ok_idx + shift], pts)
        return q[:, :2] / np.where(np.abs(q[:, 2:3]) > 1e-9, q[:, 2:3], 1.0)

    d3 = _eval(3) - 3.0 * _eval(2) + 3.0 * _eval(1) - _eval(0)
    sx = float(np.median(np.abs(d3[:, 0] - np.median(d3[:, 0])))) / (0.67448975 * np.sqrt(20.0))
    sy = float(np.median(np.abs(d3[:, 1] - np.median(d3[:, 1])))) / (0.67448975 * np.sqrt(20.0))
    return float(np.hypot(sx, sy))


def compute_auto_conf_threshold(
    confidences: Optional[np.ndarray],
    visibilities: Optional[np.ndarray] = None,
    default: float = 0.45,
) -> float:
    """
    Calcula automáticamente el umbral de confianza para detectar intros oscuras,
    fade-outs, flashes o frames vacíos sin falsos positivos en mapas con tintes de color.
    """
    if confidences is None or len(confidences) < 10:
        return float(default)
    c = np.asarray(confidences, dtype=np.float64)
    n = len(c)
    v = (
        np.asarray(visibilities, dtype=np.float64)
        if (visibilities is not None and len(visibilities) == n)
        else np.ones(n, dtype=np.float64)
    )
    hv = c[(v >= 0.70) & (c > 0.35)]
    if len(hv) < min(15, max(5, n // 5)):
        hv = c[c > 0.25]
    if len(hv) < 8:
        return float(default)

    med = float(np.median(hv))
    q25, q75 = np.percentile(hv, [25.0, 75.0])
    iqr = float(q75 - q25)
    mad = float(np.median(np.abs(hv - med)))
    sig = max(mad / 0.67448975, iqr * 0.7413)

    if med >= 0.75:
        drop = max(0.14, 1.6 * (1.0 - med) + 0.08, 12.0 * sig)
        return round(float(np.clip(med - drop, 0.42, 0.85)), 3)

    # Régimen de baja correlación (IA Pose sin RAW, copy_2d o .txt importado)
    drop = max(0.20, 6.0 * sig)
    return round(float(np.clip(med - drop, 0.25, 0.55)), 3)


def _odd_win(val: float, lo: int, hi: int) -> int:
    if val < lo:
        return 0
    w = int(round(val))
    w = max(lo, min(hi, w))
    return w if (w % 2 == 1) else min(hi, w + 1)


def _win_from_sigma(sig_px: float, target_px: float, fps: float, min_w: int = 5, max_w: int = 31) -> int:
    """Convierte 1-sigma de ruido (px) en ventana impar Savitzky-Golay cuadrática."""
    if sig_px <= 1e-6:
        return 0
    fps_scale = float(np.clip(fps / 25.0, 0.6, 2.4))
    ratio = sig_px / max(target_px, 1e-4)
    if ratio <= 1.0:
        return _odd_win(min_w * fps_scale, 5, max_w)
    w_raw = 2.25 * (ratio ** 1.35) + 3.5
    return _odd_win(w_raw * fps_scale, min_w, max_w)


def project_homography_local(H: np.ndarray, pivot: Tuple[float, float], motion: str) -> np.ndarray:
    """
    Proyecta una homografía 3x3 (HD -> Ref) al subgrupo `motion` (`pos_scale`, `similarity`,
    `affine`, `homography`) de forma ortogonal alrededor del centroide `pivot` del coach.
    """
    if motion == "homography":
        Hn = np.asarray(H, dtype=np.float64)
        return Hn / float(Hn[2, 2])
    Hn = np.asarray(H, dtype=np.float64) / float(H[2, 2])
    cx, cy = float(pivot[0]), float(pivot[1])
    try:
        Hinv = np.linalg.inv(Hn)
    except np.linalg.LinAlgError:
        return Hn.copy()
    ph = Hinv @ np.array([cx, cy, 1.0], dtype=np.float64)
    if abs(ph[2]) < 1e-9:
        return Hn.copy()
    px, py = float(ph[0] / ph[2]), float(ph[1] / ph[2])

    Tr = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    Tp = np.array([[1.0, 0.0, px], [0.0, 1.0, py], [0.0, 0.0, 1.0]], dtype=np.float64)
    Hl = Tr @ Hn @ Tp
    Hl /= float(Hl[2, 2])
    A = Hl[:2, :2]

    if motion == "affine":
        A_out = A
    else:
        det = float(np.linalg.det(A))
        s = float(np.sqrt(max(abs(det), 1e-8)))
        if motion == "pos_scale":
            A_out = np.array([[s, 0.0], [0.0, s]], dtype=np.float64)
        else:  # similarity
            U, _, Vt = np.linalg.svd(A / max(s, 1e-8))
            R = U @ Vt
            if np.linalg.det(R) < 0:
                U[:, -1] *= -1.0
                R = U @ Vt
            A_out = s * R

    Ho = np.eye(3, dtype=np.float64)
    Ho[:2, :2] = A_out
    Ho[0, 2] = cx - (A_out[0, 0] * px + A_out[0, 1] * py)
    Ho[1, 2] = cy - (A_out[1, 0] * px + A_out[1, 1] * py)
    return Ho


def homographies_to_transform_2d_pivot(
    Hs: np.ndarray,
    pivots: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    """
    Convierte una secuencia de homografías (HD -> Ref) a `[pos_x, pos_y, scale_pct]` de AE
    proyectando alrededor del centroide `pivots[i]` del coach (desacopla ruido de `g` en
    coaches pequeños y reduce la varianza de escala ~2× frente a proyectar en el centro).
    """
    n = len(Hs)
    cx, cy = width / 2.0, height / 2.0
    out = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        Hn = Hs[i] / float(Hs[i, 2, 2])
        px_r, py_r = float(pivots[i, 0]), float(pivots[i, 1])
        try:
            Hinv = np.linalg.inv(Hn)
            ph = Hinv @ np.array([px_r, py_r, 1.0], dtype=np.float64)
            phx, phy = float(ph[0] / ph[2]), float(ph[1] / ph[2])
            Tr = np.array([[1.0, 0.0, -px_r], [0.0, 1.0, -py_r], [0.0, 0.0, 1.0]], dtype=np.float64)
            Tp = np.array([[1.0, 0.0, phx], [0.0, 1.0, phy], [0.0, 0.0, 1.0]], dtype=np.float64)
            Hl = Tr @ Hn @ Tp
            Hl /= float(Hl[2, 2])
            s = float(np.sqrt(max(abs(np.linalg.det(Hl[:2, :2])), 1e-8)))
            # H_2d(x_hd) = piv + s * (x_hd - ph) => evaluar en el centro (cx, cy) del video HD
            out[i] = (px_r + s * (cx - phx), py_r + s * (cy - phy), s * 100.0)
        except np.linalg.LinAlgError:
            out[i] = (cx, cy, 100.0)
    return out


def compute_auto_smooth_3d(
    Hs: np.ndarray,
    pivots_smooth: np.ndarray,
    p_hd: np.ndarray,
    log_s: np.ndarray,
    theta: np.ndarray,
    u00: np.ndarray,
    u01: np.ndarray,
    u11: np.ndarray,
    g: np.ndarray,
    confidences: np.ndarray,
    visibilities: np.ndarray,
    width: int,
    height: int,
    fps: float = 25.0,
    conf_threshold: float = 0.45,
) -> dict:
    """
    Calcula ventanas óptimas por canal `(piv, sr, sh, g)` y banderas de adaptatividad
    midiendo el ruido blanco 1-sigma real de cada canal en píxeles de esquina/coach.
    """
    n = len(Hs)
    hi = (confidences >= conf_threshold) & (visibilities >= 0.75)
    if int(hi.sum()) < 12:
        hi = np.ones(n, dtype=bool)

    sig_pos = fixed_pivot_pos_sigma(Hs, pivots_smooth, hi)
    if sig_pos <= 0.0:
        sig_pos = float(np.hypot(masked_noise_sigma_1d(p_hd[:, 0], hi), masked_noise_sigma_1d(p_hd[:, 1], hi)))

    diag_r = 0.5 * float(np.hypot(width, height))
    sig_ls = masked_noise_sigma_1d(log_s, hi)
    sig_th = masked_noise_sigma_1d(theta, hi)
    sig_aniso = float(np.hypot(0.5 * masked_noise_sigma_1d(u00 - u11, hi), masked_noise_sigma_1d(u01, hi)))
    sig_gx = masked_noise_sigma_1d(g[:, 0], hi)
    sig_gy = masked_noise_sigma_1d(g[:, 1], hi)

    sig_sr_c = max(sig_ls, sig_th) * diag_r
    sig_sh_c = sig_aniso * diag_r
    sig_g_c = float(np.hypot(sig_gx * (width * 0.5) * diag_r, sig_gy * (height * 0.5) * diag_r))

    wp = _win_from_sigma(sig_pos, target_px=0.055, fps=fps, min_w=5, max_w=13)
    wsr = _win_from_sigma(sig_sr_c, target_px=0.14, fps=fps, min_w=5, max_w=19)
    wsh = _win_from_sigma(sig_sh_c, target_px=0.14, fps=fps, min_w=5, max_w=23)
    wg = _win_from_sigma(sig_g_c, target_px=0.65, fps=fps, min_w=5, max_w=31)

    # Jerarquía monótona (pivote <= escala/rot <= sesgo <= perspectiva)
    wsr = max(wsr, wp)
    wsh = max(wsh, wsr)
    wg = max(wg, wsh)

    # En mapas 3D limpios, Savitzky-Golay adaptativo conserva transiciones bruscas de zoom
    # (ej. DanzaKuduro f=785/881), sacudidas rápidas (12.5 Hz) y picos de inclinación sin redondeo.
    # En perspectiva `g`, solo se activa adaptativo en mapas ultra-limpios (<0.35 px) para que
    # el SG directo siga limpiando ruido de palanca en esquinas.
    ad_sr = bool(sig_sr_c < 0.55)
    ad_sh = bool(sig_sh_c < 0.40)
    ad_g = bool(sig_g_c < 0.35)

    return {
        "piv": int(wp),
        "sr": int(wsr),
        "sh": int(wsh),
        "g": int(wg),
        "ad_sr": ad_sr,
        "ad_sh": ad_sh,
        "ad_g": ad_g,
        "sig_pos": round(sig_pos, 4),
        "sig_sr_c": round(sig_sr_c, 3),
        "sig_sh_c": round(sig_sh_c, 3),
        "sig_g_c": round(sig_g_c, 3),
    }


def compute_auto_smooth_2d(
    arr2d: np.ndarray,
    confidences: Optional[np.ndarray],
    width: int,
    height: int,
    fps: float = 25.0,
    conf_threshold: float = 0.45,
) -> dict:
    """Calcula ventanas adaptativas `(w_pos, w_sc)` para `transform_2d` [px, py, scale_pct]."""
    arr = np.asarray(arr2d, dtype=np.float64)
    n = len(arr)
    hi = (
        (np.asarray(confidences, dtype=np.float64) >= conf_threshold)
        if (confidences is not None and len(confidences) == n)
        else np.ones(n, dtype=bool)
    )
    if int(hi.sum()) < 12:
        hi = np.ones(n, dtype=bool)

    diag_r = 0.5 * float(np.hypot(width, height))
    sig_pos = float(np.hypot(masked_noise_sigma_1d(arr[:, 0], hi), masked_noise_sigma_1d(arr[:, 1], hi)))
    sig_sc_pct = masked_noise_sigma_1d(arr[:, 2], hi) if arr.shape[1] >= 3 else 0.0
    sig_sc_c = (sig_sc_pct / 100.0) * diag_r

    w_pos = _win_from_sigma(sig_pos, target_px=0.025, fps=fps, min_w=5, max_w=15)
    w_sc = _win_from_sigma(sig_sc_c, target_px=0.055, fps=fps, min_w=5, max_w=17)
    return {
        "w_pos": int(w_pos),
        "w_sc": int(w_sc),
        "sig_pos": round(sig_pos, 4),
        "sig_sc_pct": round(sig_sc_pct, 5),
        "sig_sc_c": round(sig_sc_c, 3),
    }


class PeakProbeCollector:
    """
    Recolector ultraligero en RAM (~1.5 MB JPEG máx.) de los fotogramas con mayor
    desviación geométrica (`|gx|`, `|gy|`, sesgo, `|rot|`) durante el rastreo.
    Permite verificar Edge-ZNCC real por modelo en ~0.25 s sin re-leer los videos.
    """

    def __init__(self, min_gap: int = 12):
        self.min_gap = int(min_gap)
        self._caps = {"gx": 3, "gy": 3, "shear": 2, "rot": 3}
        # bucket -> list of (score, frame_idx)
        self._buckets: Dict[str, List[Tuple[float, int]]] = {k: [] for k in self._caps}
        # frame_idx -> payload (jpg_buf, ref_w, mk_w, H_hd, piv, conf, vis)
        self._payloads: Dict[int, dict] = {}

    def consider(
        self,
        frame_idx: int,
        H_hd: np.ndarray,
        piv: Tuple[float, float],
        conf: float,
        vis: float,
        hd_bgr: np.ndarray,
        ref_w: np.ndarray,
        mk_w: np.ndarray,
        min_conf: float = 0.62,
        is_clean: bool = True,
    ):
        thr = max(0.62, float(min_conf))
        if conf < thr or vis < 0.85:
            return
        # Purgar muestras viejas de baja confianza (fades/cortinas) cuando el umbral dinámico sube,
        # para que no desplacen a los verdaderos picos de rotación/perspectiva de alta confianza.
        purge_thr = thr - 0.02
        if self._payloads and any(pl["conf"] < purge_thr for pl in self._payloads.values()):
            bad_ids = {fi for fi, pl in self._payloads.items() if pl["conf"] < purge_thr}
            for k in self._buckets:
                self._buckets[k] = [(s, fi) for s, fi in self._buckets[k] if fi not in bad_ids]
            for fi in bad_ids:
                self._payloads.pop(fi, None)
        try:
            Hn = H_hd / float(H_hd[2, 2])
            cx, cy = float(piv[0]), float(piv[1])
            ph = np.linalg.inv(Hn) @ np.array([cx, cy, 1.0], dtype=np.float64)
            px, py = float(ph[0] / ph[2]), float(ph[1] / ph[2])
            Tr = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            Tp = np.array([[1.0, 0.0, px], [0.0, 1.0, py], [0.0, 0.0, 1.0]], dtype=np.float64)
            Hl = Tr @ Hn @ Tp
            Hl /= float(Hl[2, 2])
        except np.linalg.LinAlgError:
            return

        A = Hl[:2, :2]
        det = float(np.linalg.det(A))
        if det <= 1e-6:
            return
        An = A / np.sqrt(det)
        # Rápido sin SVD completo: rotación aproximada y desviación de ortogonalidad
        rot_mag = abs(float(np.arctan2(An[1, 0] - An[0, 1], An[0, 0] + An[1, 1])))
        AtA = An.T @ An
        shear_mag = float(np.hypot(0.5 * (AtA[0, 0] - AtA[1, 1]), AtA[0, 1]))
        scores = {
            "gx": abs(float(Hl[2, 0])),
            "gy": abs(float(Hl[2, 1])),
            "shear": shear_mag,
            "rot": rot_mag,
        }

        clean_flag = bool(is_clean)
        def _rank(sc_val: float, fi_val: int, is_c: Optional[bool] = None) -> Tuple[int, float]:
            c_v = clean_flag if is_c is None else is_c
            return (1 if c_v else 0, float(sc_val))

        accepted = False
        for key, sc in scores.items():
            cap_k = self._caps[key]
            lst = self._buckets[key]
            cand_rk = _rank(sc, frame_idx, clean_flag)
            # Agrupar por cubeta fija `frame_idx // min_gap` (evita efecto "oruga" en rampas
            # monótonas de intro/outro donde un único slot se deslizaría hasta el borde de salida).
            # Priorizar frames limpios (`is_clean=True`) sobre frames degradados/IRLS para que
            # un glitch aislado con sesgo/perspectiva falsa nunca desplace picos limpios reales.
            cur_bin = frame_idx // max(1, self.min_gap)
            near_i = next((k for k, (_, fi) in enumerate(lst) if (fi // max(1, self.min_gap)) == cur_bin), -1)
            if near_i >= 0:
                old_sc, old_fi = lst[near_i]
                old_c = bool(self._payloads.get(old_fi, {}).get("clean", True))
                if cand_rk > _rank(old_sc, old_fi, old_c):
                    lst[near_i] = (sc, frame_idx)
                    lst.sort(key=lambda x: _rank(x[0], x[1], clean_flag if x[1] == frame_idx else bool(self._payloads.get(x[1], {}).get("clean", True))), reverse=True)
                    accepted = True
            elif len(lst) < cap_k:
                lst.append((sc, frame_idx))
                lst.sort(key=lambda x: _rank(x[0], x[1], clean_flag if x[1] == frame_idx else bool(self._payloads.get(x[1], {}).get("clean", True))), reverse=True)
                accepted = True
            else:
                last_sc, last_fi = lst[-1]
                last_c = bool(self._payloads.get(last_fi, {}).get("clean", True))
                if cand_rk > _rank(last_sc, last_fi, last_c):
                    lst[-1] = (sc, frame_idx)
                    lst.sort(key=lambda x: _rank(x[0], x[1], clean_flag if x[1] == frame_idx else bool(self._payloads.get(x[1], {}).get("clean", True))), reverse=True)
                    accepted = True

        if accepted:
            if frame_idx not in self._payloads:
                ok_enc, buf = cv2.imencode(".jpg", hd_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok_enc:
                    return
                self._payloads[frame_idx] = {
                    "frame_idx": int(frame_idx),
                    "jpg": buf,
                    "ref_w": ref_w.copy(),
                    "mk_w": mk_w.copy(),
                    "H_hd": Hn.copy(),
                    "piv": (cx, cy),
                    "conf": float(conf),
                    "vis": float(vis),
                    "clean": clean_flag,
                }
            # Liberar frames desplazados de todos los buckets
            keep = {fi for lst in self._buckets.values() for _, fi in lst}
            for dead in [fi for fi in list(self._payloads.keys()) if fi not in keep]:
                del self._payloads[dead]

    def export(self) -> List[dict]:
        return [self._payloads[k] for k in sorted(self._payloads.keys())]


def _zncc_1d(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64)
    x -= x.mean()
    y = b.astype(np.float64)
    y -= y.mean()
    dn = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / dn) if dn > 1e-6 else 0.0


def _is_chromatic_split(w_bgr: np.ndarray, ref_bgr: np.ndarray, mask_bool: np.ndarray) -> bool:
    """
    Detect RGB channel separation (chromatic aberration / horizontal RGB-split glitch)
    by comparing median pairwise inter-channel Sobel gradient correlation against the reference.
    Invariant to rigid/affine/3D warps, linear gain/tint (per-channel normalization), and R<->B swaps.
    Skips detection if any channel lacks gradient contrast (e.g. single-channel spotlight).
    """
    if w_bgr.ndim != 3 or ref_bgr.ndim != 3 or int(mask_bool.sum()) < 80:
        return False
    we = [color_grad_mag(w_bgr[:, :, k])[mask_bool] for k in range(3)]
    re = [color_grad_mag(ref_bgr[:, :, k])[mask_bool] for k in range(3)]
    if any(float(a.std()) < 3.0 for a in we) or any(float(a.std()) < 3.0 for a in re):
        return False
    hd_pairs = sorted((_zncc_1d(we[2], we[1]), _zncc_1d(we[0], we[1]), _zncc_1d(we[2], we[0])))
    rf_pairs = sorted((_zncc_1d(re[2], re[1]), _zncc_1d(re[0], re[1]), _zncc_1d(re[2], re[0])))
    hd_med = hd_pairs[1]
    rf_med = rf_pairs[1]
    return bool(rf_med >= 0.35 and hd_med < 0.35 and (rf_med - hd_med) >= 0.22)


def verify_motion_model_probes(
    probe_frames: List[dict],
    width: int,
    height: int,
    min_conf: float = 0.78,
    use_color: bool = False,
) -> Optional[dict]:
    """
    Re-alinea cada fotograma pico desde su proyección local limpia en los 4 modelos
    (`pos_scale`, `similarity`, `affine`, `homography`) y mide la ganancia real de Edge-ZNCC
    (magnitud Sobel estrictamente dentro de la máscara erosionada).
    Descarta sondas corruptas por aberración cromática / split RGB o glitch no rígido severo.
    """
    valid = [p for p in (probe_frames or []) if p.get("conf", 0.0) >= min_conf and p.get("vis", 0.0) >= 0.85]
    clean_valid = [p for p in valid if p.get("clean", True)]
    if len(clean_valid) >= 2:
        valid = clean_valid
    if len(valid) < 2:
        return None

    from .precise import gn_ic_align
    from .video_io import scale_matrix_centered

    models = ("pos_scale", "similarity", "affine", "homography")
    scores: Dict[str, List[float]] = {m: [] for m in models}
    kern = np.ones((3, 3), np.uint8)
    n_glitch = 0

    for p in valid:
        hd_bgr = cv2.imdecode(p["jpg"], cv2.IMREAD_COLOR)
        if hd_bgr is None:
            continue
        ref_w = p["ref_w"]
        mk_w = p["mk_w"]
        rw, rh = ref_w.shape[1], ref_w.shape[0]
        me = cv2.erode(mk_w, kern, iterations=1)
        ix = me > 0
        if int(ix.sum()) < 80:
            continue

        Sr = scale_matrix_centered(width, height, rw, rh)
        blur_sigma = max(0.0, 0.5 * (width / float(max(rw, 1)) - 1.0))

        ry = cv2.cvtColor(ref_w, cv2.COLOR_BGR2GRAY)
        re = color_grad_mag(ref_w)
        re_y = color_grad_mag(ry)
        hd_y = cv2.cvtColor(hd_bgr, cv2.COLOR_BGR2GRAY)
        hd_blur = cv2.GaussianBlur(hd_bgr, (0, 0), blur_sigma) if blur_sigma > 0.05 else hd_bgr

        ref_in = ref_w if use_color else ry
        hd_in = hd_bgr if use_color else hd_y

        H_raw = p["H_hd"]
        piv = p["piv"]
        H_ps0 = project_homography_local(H_raw, piv, "pos_scale")

        row_e = {}
        best_e = -2.0
        best_wb = None
        ok_all = True
        for mot in models:
            H0 = project_homography_local(H_raw, piv, mot)
            cc, Hf, _ = gn_ic_align(
                hd_in, ref_in, mk_w, Sr @ H0,
                motion=mot, max_iter=28, eps=0.001, blur_sigma=blur_sigma,
                roi_margin=72, max_points=12000, start_cubic=True,
            )
            if mot != "pos_scale":
                cc2, Hf2, _ = gn_ic_align(
                    hd_in, ref_in, mk_w, Sr @ H_ps0,
                    motion=mot, max_iter=28, eps=0.001, blur_sigma=blur_sigma,
                    roi_margin=72, max_points=12000, start_cubic=True,
                )
                if Hf2 is not None and (Hf is None or cc2 > cc):
                    cc, Hf = cc2, Hf2
            if Hf is None:
                ok_all = False
                break
            w_bgr = cv2.warpPerspective(hd_blur, Hf, (rw, rh), flags=cv2.INTER_CUBIC)
            we = color_grad_mag(w_bgr)
            ev = _zncc_1d(re[ix], we[ix])
            row_e[mot] = ev
            if ev > best_e:
                best_e = ev
                best_wb = w_bgr

        if ok_all and best_wb is not None:
            ez_y = _zncc_1d(re_y[ix], color_grad_mag(cv2.cvtColor(best_wb, cv2.COLOR_BGR2GRAY))[ix])
            if _is_chromatic_split(best_wb, ref_w, ix) or max(best_e, ez_y) < 0.48:
                n_glitch += 1
                continue
            for mot in models:
                scores[mot].append(row_e[mot])

    n_ok = len(scores["pos_scale"])
    if n_ok < 2:
        if n_glitch >= 2:
            return {"n_probes": n_ok, "n_glitch_rejected": n_glitch, "all_glitch": True}
        return None

    def _gain(hi_m: str, lo_m: str) -> Tuple[float, float]:
        d = sorted((float(a - b) for a, b in zip(scores[hi_m], scores[lo_m])), reverse=True)
        return d[0], d[1] if len(d) >= 2 else d[0]

    g_ha_max, g_ha_2 = _gain("homography", "affine")
    g_as_max, g_as_2 = _gain("affine", "similarity")
    g_sp_max, g_sp_2 = _gain("similarity", "pos_scale")
    g_ap_max, g_ap_2 = _gain("affine", "pos_scale")
    g_hp_max, g_hp_2 = _gain("homography", "pos_scale")
    return {
        "n_probes": n_ok,
        "n_glitch_rejected": n_glitch,
        "d_hom_aff_max": round(g_ha_max, 5),
        "d_hom_aff_2nd": round(g_ha_2, 5),
        "d_aff_sim_max": round(g_as_max, 5),
        "d_aff_sim_2nd": round(g_as_2, 5),
        "d_sim_pos_max": round(g_sp_max, 5),
        "d_sim_pos_2nd": round(g_sp_2, 5),
        "d_aff_pos_max": round(g_ap_max, 5),
        "d_aff_pos_2nd": round(g_ap_2, 5),
        "d_hom_pos_max": round(g_hp_max, 5),
        "d_hom_pos_2nd": round(g_hp_2, 5),
    }


def format_auto_summary(auto_info: Optional[dict]) -> str:
    """Formatea un resumen corto y legible de los parámetros elegidos automáticamente."""
    if not auto_info:
        return ""
    parts: List[str] = []
    if "conf_threshold" in auto_info:
        tag = "auto" if auto_info.get("auto_conf") else "manual"
        parts.append(f"threshold {auto_info['conf_threshold']:.2f} ({tag})")
    if "win_3d" in auto_info:
        wp, wsr, wsh, wg = auto_info["win_3d"]
        ad = " adapt." if auto_info.get("ad_g") else ""
        parts.append(f"SG 3D ({wp}/{wsr}/{wsh}/{wg}{ad})")
    elif "win_2d" in auto_info:
        wpos, wsc = auto_info["win_2d"]
        parts.append(f"SG 2D adapt. (pos={wpos}, scale={wsc})")
    if "sig_g_c" in auto_info:
        parts.append(f"σ_pos={auto_info.get('sig_pos', 0):.3f}px σ_3D={auto_info['sig_g_c']:.2f}px")
    elif "sig_pos" in auto_info and "sig_sc_pct" in auto_info:
        parts.append(f"σ_pos={auto_info['sig_pos']:.3f}px σ_scale={auto_info['sig_sc_pct']:.4f}%")
    if "d_hom_pos_2nd" in auto_info:
        parts.append(f"Δedge={auto_info['d_hom_pos_2nd']:+.4f}")
    return " | ".join(parts)
