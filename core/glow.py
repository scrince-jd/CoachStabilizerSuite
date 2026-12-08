from typing import Optional, Tuple
import cv2
import numpy as np


# Pares de articulaciones COCO (YOLOv8-Pose) para construir una máscara corporal limpia
SKELETON_PAIRS = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
]


def _build_body_band_mask(
    roi_h: int,
    roi_w: int,
    roi_x0: int,
    roi_y0: int,
    keypoints: Optional[np.ndarray],
    kp_conf: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """
    Crea una banda alrededor de la silueta del esqueleto para ignorar luces/neones
    del fondo que estén lejos del coach.
    """
    if keypoints is None or len(keypoints) < 12:
        return None
    if kp_conf is None:
        kp_conf = np.ones((len(keypoints),), dtype=np.float32)

    valid_pts = []
    for i in range(len(keypoints)):
        if kp_conf[i] > 0.30:
            x = int(round(keypoints[i, 0] - roi_x0))
            y = int(round(keypoints[i, 1] - roi_y0))
            if 0 <= x < roi_w and 0 <= y < roi_h:
                valid_pts.append((i, (x, y)))

    if len(valid_pts) < 4:
        return None

    pts_map = dict(valid_pts)
    body = np.zeros((roi_h, roi_w), dtype=np.uint8)
    scale_ref = max(12, int(round(max(roi_h, roi_w) * 0.08)))

    for a, b in SKELETON_PAIRS:
        if a in pts_map and b in pts_map:
            cv2.line(body, pts_map[a], pts_map[b], 255, thickness=max(8, scale_ref))

    # Torso relleno si existen hombros y caderas
    torso_ids = [i for i in (5, 6, 12, 11) if i in pts_map]
    if len(torso_ids) >= 3:
        poly = np.array([pts_map[i] for i in torso_ids], dtype=np.int32)
        cv2.fillConvexPoly(body, poly, 255)

    # Cabeza (nariz/ojos/orejas 0..4)
    head_pts = [pts_map[i] for i in range(5) if i in pts_map]
    if head_pts:
        hx = int(round(np.mean([p[0] for p in head_pts])))
        hy = int(round(np.mean([p[1] for p in head_pts])))
        cv2.circle(body, (hx, hy), max(10, int(scale_ref * 0.9)), 255, -1)

    # Banda anular alrededor del cuerpo (incluye el borde del traje + el halo de glow)
    k_outer = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(15, scale_ref * 2 + 1), max(15, scale_ref * 2 + 1)))
    outer = cv2.dilate(body, k_outer, iterations=1)
    k_inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, scale_ref // 2 * 2 + 1), max(5, scale_ref // 2 * 2 + 1)))
    inner = cv2.erode(body, k_inner, iterations=1)
    band = cv2.subtract(outer, inner)
    return band if cv2.countNonZero(band) > 50 else outer


def _measure_profile_fwhm(profile: np.ndarray, center_idx: int, min_contrast: float = 16.0) -> Optional[float]:
    """
    Mide el ancho a media altura (FWHM) del pico de glow/contorno a lo largo de un perfil 1D.
    Al ser FWHM relativo al pico local, es resistente a pulsos de brillo en cada beat.
    """
    n = len(profile)
    if n < 9:
        return None

    # Busca el pico más brillante cerca del borde detectado (±7 px del centro)
    s0 = max(2, center_idx - 7)
    s1 = min(n - 2, center_idx + 8)
    local_seg = profile[s0:s1]
    if len(local_seg) == 0:
        return None
    peak_idx = s0 + int(np.argmax(local_seg))
    peak_val = float(profile[peak_idx])

    # Línea base local en los extremos del perfil (percentil 20 para ignorar reflejos)
    tail_left = profile[: max(2, peak_idx - 3)]
    tail_right = profile[min(n - 2, peak_idx + 4) :]
    if len(tail_left) == 0 or len(tail_right) == 0:
        return None
    base_l = float(np.percentile(tail_left, 20))
    base_r = float(np.percentile(tail_right, 20))
    baseline = min(base_l, base_r)

    contrast = peak_val - baseline
    if contrast < min_contrast:
        return None

    half_level = baseline + 0.5 * contrast

    # Cruce izquierdo (con interpolación lineal subpíxel)
    left_pos = None
    for i in range(peak_idx, 0, -1):
        if profile[i - 1] <= half_level <= profile[i]:
            denom = float(profile[i] - profile[i - 1])
            frac = (half_level - float(profile[i - 1])) / denom if abs(denom) > 1e-6 else 0.5
            left_pos = (i - 1) + frac
            break

    # Cruce derecho (con interpolación lineal subpíxel)
    right_pos = None
    for i in range(peak_idx, n - 1):
        if profile[i] >= half_level >= profile[i + 1]:
            denom = float(profile[i] - profile[i + 1])
            frac = (float(profile[i]) - half_level) / denom if abs(denom) > 1e-6 else 0.5
            right_pos = i + frac
            break

    if left_pos is None or right_pos is None:
        return None

    width = float(right_pos - left_pos)
    if 1.2 <= width <= 42.0:
        return width
    return None


def measure_coach_glow_width(
    frame_bgr: np.ndarray,
    roi_box: Optional[Tuple[int, int, int, int]] = None,
    keypoints: Optional[np.ndarray] = None,
    kp_conf: Optional[np.ndarray] = None,
    max_samples: int = 64,
) -> Tuple[float, float, int]:
    """
    Estima el grosor radial (px) del glow / contorno luminoso alrededor del coach.
    Devuelve (glow_width_px, confidence [0..1], valid_sample_count).

    Funciona en mapas de JD Next / Just Dance incluso cuando el coach se agacha o
    abre los brazos, porque toma la mediana de decenas de perfiles perpendiculares
    al borde corporal.
    """
    h, w = frame_bgr.shape[:2]

    if roi_box is not None:
        bx, by, bw, bh = roi_box
        pad_x = max(24, int(round(bw * 0.18)))
        pad_y = max(24, int(round(bh * 0.18)))
        x0 = max(0, int(bx) - pad_x)
        y0 = max(0, int(by) - pad_y)
        x1 = min(w, int(bx + bw) + pad_x)
        y1 = min(h, int(by + bh) + pad_y)
    else:
        # Región central por defecto si no se pasó caja de detección
        x0, x1 = int(w * 0.15), int(w * 0.85)
        y0, y1 = int(h * 0.05), int(h * 0.98)

    if x1 - x0 < 32 or y1 - y0 < 32:
        return 0.0, 0.0, 0

    roi = frame_bgr[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]

    # Mapa de energía del glow: combina luminancia + saturación de color (brillo neón/blanco)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    val = hsv[:, :, 2].astype(np.float32)
    sat = hsv[:, :, 1].astype(np.float32)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)

    # El glow suele ser el anillo de máxima luminancia/color alrededor del borde
    glow_map = 0.65 * val + 0.35 * gray
    glow_smooth = cv2.GaussianBlur(glow_map, (3, 3), 0)

    # Gradiente para localizar los bordes del contorno y su dirección normal exacta
    gx = cv2.Sobel(glow_smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(glow_smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)

    band_mask = _build_body_band_mask(rh, rw, x0, y0, keypoints, kp_conf)
    if band_mask is not None:
        mag_masked = np.where(band_mask > 0, mag, 0.0)
    else:
        mag_masked = mag

    # Umbral adaptativo para quedarnos solo con bordes fuertes del contorno luminoso
    nonzero = mag_masked[mag_masked > 10.0]
    if len(nonzero) < 30:
        return 0.0, 0.0, 0

    thr = max(25.0, float(np.percentile(nonzero, 82)))
    ys, xs = np.where(mag_masked >= thr)
    if len(xs) < 12:
        return 0.0, 0.0, 0

    # Evita puntos demasiado cerca del borde del recorte
    max_r = 26
    keep = (xs >= max_r) & (xs < rw - max_r) & (ys >= max_r) & (ys < rh - max_r)
    xs, ys = xs[keep], ys[keep]
    if len(xs) < 8:
        return 0.0, 0.0, 0

    # Selección determinística espaciada alrededor del coach
    step = max(1, len(xs) // max_samples)
    xs = xs[::step][:max_samples]
    ys = ys[::step][:max_samples]

    t_steps = np.arange(-max_r, max_r + 1, dtype=np.float32)
    widths = []

    for px, py in zip(xs, ys):
        gxv = float(gx[py, px])
        gyv = float(gy[py, px])
        m = float(np.hypot(gxv, gyv))
        if m < 1e-4:
            continue
        nx, ny = gxv / m, gyv / m

        sx = px + nx * t_steps
        sy = py + ny * t_steps

        # Muestreo bilineal rápido sobre glow_smooth
        x_lo = np.floor(sx).astype(np.int32)
        y_lo = np.floor(sy).astype(np.int32)
        fx = sx - x_lo
        fy = sy - y_lo

        x_lo = np.clip(x_lo, 0, rw - 2)
        y_lo = np.clip(y_lo, 0, rh - 2)

        v00 = glow_smooth[y_lo, x_lo]
        v10 = glow_smooth[y_lo, x_lo + 1]
        v01 = glow_smooth[y_lo + 1, x_lo]
        v11 = glow_smooth[y_lo + 1, x_lo + 1]
        profile = (
            v00 * (1.0 - fx) * (1.0 - fy)
            + v10 * fx * (1.0 - fy)
            + v01 * (1.0 - fx) * fy
            + v11 * fx * fy
        )

        # Preferimos perfiles cuyo pico sea realmente brillante (luminancia/saturación de glow)
        w_fwhm = _measure_profile_fwhm(profile, max_r, min_contrast=18.0)
        if w_fwhm is not None:
            widths.append(w_fwhm)

    if len(widths) < 5:
        return 0.0, 0.0, len(widths)

    arr_w = np.array(widths, dtype=np.float64)
    # Descarta extremos (zonas donde el fondo se mezcló con el glow) usando recorte 20%-80%
    p20, p80 = np.percentile(arr_w, [20, 80])
    core = arr_w[(arr_w >= p20) & (arr_w <= p80)]
    if len(core) == 0:
        core = arr_w

    med = float(np.median(core))
    mad = float(np.median(np.abs(core - med)))
    rel_spread = mad / max(med, 1.0)

    # Confianza basada en cantidad de muestras válidas + consistencia entre ellas
    sample_factor = min(1.0, len(widths) / 24.0)
    consistency = float(np.clip(1.0 - rel_spread * 1.4, 0.15, 1.0))
    conf = float(np.clip(sample_factor * consistency, 0.0, 1.0))

    return med, conf, len(widths)
