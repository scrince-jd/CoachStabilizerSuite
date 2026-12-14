from collections import OrderedDict
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


MASK_MODES = {
    "auto": "Auto-detect (Recommended)",
    "auto_black": "Auto (Black background)",
    "packed_2_3": "Packed WebM (2/3 RGB + 1/3 Alpha)",
    "chroma_green": "Green chroma key",
    "chroma_cyan": "Cyan chroma key",
    "external_alpha": "Separate mask video",
    "mov_alpha": "Native alpha channel (.mov/.webm via FFmpeg)",
}


@dataclass
class VideoMeta:
    path: str
    width: int
    height: int
    fps: float
    frame_count: int

    @property
    def duration(self) -> float:
        return self.frame_count / max(self.fps, 1e-6)


def is_packed_thumbnail(path: str, meta: Optional[VideoMeta] = None) -> bool:
    """Detecta automáticamente videos empaquetados 2/3 RGB + 1/3 Alfa (ej. 640x540 -> ratio 1.185)."""
    if meta is None:
        if not path or not os.path.exists(path):
            return False
        try:
            meta = probe_video(path)
        except Exception:
            return False
    ratio = meta.width / max(meta.height, 1)
    return 1.14 <= ratio <= 1.23 and path.lower().endswith((".webm", ".mp4", ".mov", ".mkv"))


def scale_matrix_centered(src_w: int, src_h: int, dst_w: int, dst_h: int) -> np.ndarray:
    """
    Matriz de escala exacta alineada a esquinas (igual que cv2.resize y After Effects).
    Evita el corrimiento constante de 0.5–1.0 px producido por diag(sx, sy, 1).
    """
    sx = dst_w / float(max(src_w, 1))
    sy = dst_h / float(max(src_h, 1))
    return np.array(
        [
            [sx, 0.0, 0.5 * (sx - 1.0)],
            [0.0, sy, 0.5 * (sy - 1.0)],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


_PROBE_CACHE = {}
_ALPHA_CACHE = {}
_MASK_DETECT_CACHE = {}

_ALPHA_PIX_FMTS = (
    "rgba", "bgra", "argb", "abgr",
    "ya8", "ya16", "yuva", "gbra", "ayuv",
)


def has_alpha_channel(path: str) -> bool:
    """Detecta vía ffprobe si el stream de video contiene canal alfa real (ej. ProRes 4444 yuva444p12le, VP9 yuva420p)."""
    if not path or not os.path.exists(path):
        return False
    norm = os.path.abspath(path)
    try:
        st = os.stat(norm)
        ck = (norm, st.st_mtime_ns, st.st_size)
    except OSError:
        ck = None
    if ck is not None and ck in _ALPHA_CACHE:
        return bool(_ALPHA_CACHE[ck])

    res = False
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            out = subprocess.check_output(
                [
                    ffprobe, "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=pix_fmt",
                    "-of", "csv=p=0", path,
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=15,
            ).strip().lower()
            pf = out.splitlines()[0].strip() if out else ""
            res = any(pf.startswith(pfx) for pfx in _ALPHA_PIX_FMTS)
        except Exception:
            res = False
    if ck is not None:
        if len(_ALPHA_CACHE) > 64:
            _ALPHA_CACHE.clear()
        _ALPHA_CACHE[ck] = res
    return res


def detect_reference_mask_mode(path: str, meta: Optional[VideoMeta] = None) -> Tuple[str, str]:
    """
    Auto-detects the reference video mask format:
      1. `packed_2_3` (e.g. 640x540 2/3 RGB + 1/3 Alpha thumbnail)
      2. `mov_alpha` (native alpha stream via ffprobe, e.g. ProRes 4444 / VP9 yuva)
      3. `chroma_green` / `chroma_cyan` / `auto_black` by inspecting uniform border strips
         across up to 3 sampled frames.
    Returns `(mask_mode, human_description)`.
    """
    if not path or not os.path.exists(path):
        return "auto_black", "Black background"
    norm = os.path.abspath(path)
    try:
        st = os.stat(norm)
        ck = (norm, st.st_mtime_ns, st.st_size)
    except OSError:
        ck = None
    if ck is not None and ck in _MASK_DETECT_CACHE:
        return _MASK_DETECT_CACHE[ck]

    if meta is None:
        try:
            meta = probe_video(norm)
        except Exception:
            meta = None

    if is_packed_thumbnail(norm, meta):
        out = ("packed_2_3", "Packed WebM (2/3 RGB + 1/3 Alpha)")
    elif has_alpha_channel(norm):
        out = ("mov_alpha", "Native alpha channel")
    else:
        out = ("auto_black", "Black background")
        cap = cv2.VideoCapture(norm)
        if cap.isOpened():
            try:
                fc = meta.frame_count if (meta is not None and meta.frame_count > 0) else 0
                cands = [int(fc * 0.20), int(fc * 0.45), int(fc * 0.70)] if fc >= 30 else [0]
                border_bgr = []
                top_black_fracs = []
                for fi in cands:
                    if fi > 0:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
                    ok, fr = cap.read()
                    if not ok or fr is None or fr.ndim != 3:
                        continue
                    h, w = fr.shape[:2]
                    bh = max(4, h // 24)
                    bw = max(4, w // 24)
                    top_strip = fr[:bh, ::2].reshape(-1, 3)
                    left_strip = fr[bh : int(h * 0.75) : 2, :bw].reshape(-1, 3)
                    right_strip = fr[bh : int(h * 0.75) : 2, w - bw :].reshape(-1, 3)
                    top_black_fracs.append(float(np.mean(np.max(top_strip, axis=1) <= 24)))
                    border_bgr.append(np.vstack([top_strip, left_strip, right_strip]))
                    if len(border_bgr) >= 3:
                        break
                if border_bgr:
                    pts = np.vstack(border_bgr)
                    hsv = cv2.cvtColor(pts.reshape(-1, 1, 3), cv2.COLOR_BGR2HSV).reshape(-1, 3)
                    max_c = np.max(pts, axis=1)
                    frac_black = float(np.mean(max_c <= 24))
                    med_top_black = float(np.median(top_black_fracs)) if top_black_fracs else frac_black
                    frac_green = float(np.mean((hsv[:, 0] >= 35) & (hsv[:, 0] <= 86) & (hsv[:, 1] >= 80) & (hsv[:, 2] >= 40)))
                    frac_cyan = float(np.mean((hsv[:, 0] >= 80) & (hsv[:, 0] <= 108) & (hsv[:, 1] >= 80) & (hsv[:, 2] >= 50) & (pts[:, 0] >= 100) & (pts[:, 1] >= 100) & (pts[:, 2] <= 80)))
                    if frac_green >= 0.72:
                        out = ("chroma_green", "Green chroma key")
                    elif frac_cyan >= 0.72:
                        out = ("chroma_cyan", "Cyan chroma key")
                    elif frac_black >= 0.72 and med_top_black >= 0.94:
                        out = ("auto_black", "Black background")
                    else:
                        out = ("auto_black", "Full frame / non-packed")
            finally:
                cap.release()

    if ck is not None:
        if len(_MASK_DETECT_CACHE) > 64:
            _MASK_DETECT_CACHE.clear()
        _MASK_DETECT_CACHE[ck] = out
    return out


def looks_like_reference_video(path: str, meta: Optional[VideoMeta] = None) -> bool:
    """Returns True if the video looks like a cutout/reference (packed 2/3, native alpha, chroma, or uniform black bg)."""
    if not path or not os.path.exists(path):
        return False
    mode, desc = detect_reference_mask_mode(path, meta)
    if mode in ("packed_2_3", "mov_alpha", "chroma_green", "chroma_cyan"):
        return True
    return desc == "Black background"


def composite_alpha_bgr(
    bgr: np.ndarray,
    alpha: np.ndarray,
    bg_color: Tuple[int, int, int] = (0, 0, 0),
) -> np.ndarray:
    """Premultiplica BGR (alfa recto o premultiplicado) sobre un color sólido, eliminando basura RGB en alfa=0."""
    a = alpha.astype(np.uint16)[:, :, None]
    if bg_color == (0, 0, 0):
        return ((bgr.astype(np.uint16) * a + 127) // 255).astype(np.uint8)
    bg = np.array(bg_color, dtype=np.uint16).reshape(1, 1, 3)
    inv_a = 255 - a
    return ((bgr.astype(np.uint16) * a + bg * inv_a + 127) // 255).astype(np.uint8)


def _is_valid_frame_count(count: int) -> bool:
    return 0 < int(count) <= 10_000_000


def _count_frames_fallback(path: str) -> int:
    """Cuenta fotogramas reales cuando la cabecera del contenedor (ej. WebM sin duración/Cues) está dañada."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            out = subprocess.check_output(
                [
                    ffprobe, "-v", "error", "-select_streams", "v:0",
                    "-count_packets", "-show_entries", "stream=nb_read_packets",
                    "-of", "csv=p=0", path,
                ],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=45,
            ).strip()
            if out:
                n = int(out.splitlines()[0].strip())
                if _is_valid_frame_count(n):
                    return n
        except Exception:
            pass
    cap = cv2.VideoCapture(path)
    n = 0
    if cap.isOpened():
        while cap.grab():
            n += 1
        cap.release()
    return n


def probe_video(path: str) -> VideoMeta:
    norm = os.path.abspath(path)
    try:
        st = os.stat(norm)
        ck = (norm, st.st_mtime_ns, st.st_size)
    except OSError:
        ck = None
    if ck is not None and ck in _PROBE_CACHE:
        cached = _PROBE_CACHE[ck]
        return VideoMeta(path=path, width=cached.width, height=cached.height, fps=cached.fps, frame_count=cached.frame_count)

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    raw_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    try:
        count = int(raw_count) if (raw_count is not None and np.isfinite(raw_count)) else 0
    except (OverflowError, ValueError):
        count = 0
    if not _is_valid_frame_count(count):
        count = _count_frames_fallback(path)
    meta = VideoMeta(path=path, width=w, height=h, fps=fps, frame_count=count)
    if ck is not None:
        if len(_PROBE_CACHE) > 64:
            _PROBE_CACHE.clear()
        _PROBE_CACHE[ck] = meta
    return meta


def exact_seek_capture(cap: cv2.VideoCapture, target_frame: int) -> bool:
    """
    Posicionamiento preciso incluso en VP8/VP9 (.webm) donde CAP_PROP_POS_FRAMES
    puede saltar al keyframe anterior o fallar si falta el índice Cues.
    """
    target_frame = max(0, int(target_frame))
    cur_pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
    if cur_pos is None or not np.isfinite(cur_pos) or int(round(cur_pos)) != 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for _ in range(target_frame):
        if not cap.grab():
            return False
    return True


class _VideoCaptureCache:
    """Mantiene abiertas las últimas capturas para scrubbing y Play fluidos (especialmente en .webm)."""

    def __init__(self, max_open: int = 3):
        self.max_open = max_open
        self._lock = threading.Lock()
        # path -> (cap, next_frame_idx, last_idx, last_frame)
        self._entries: "OrderedDict[str, list]" = OrderedDict()

    def read(self, path: str, frame_idx: int) -> Optional[np.ndarray]:
        norm = os.path.abspath(path)
        frame_idx = max(0, int(frame_idx))
        with self._lock:
            entry = self._entries.get(norm)
            if entry is not None:
                self._entries.move_to_end(norm)
                cap, next_idx, last_idx, last_fr, broken_seek = entry
                if frame_idx == last_idx and last_fr is not None:
                    return last_fr.copy()
                if not cap.isOpened():
                    entry = None
            if entry is None:
                cap = cv2.VideoCapture(norm)
                if not cap.isOpened():
                    return None
                rc = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                try:
                    broken_seek = not (rc is not None and np.isfinite(rc) and _is_valid_frame_count(int(rc)))
                except (OverflowError, ValueError):
                    broken_seek = True
                entry = [cap, 0, -1, None, broken_seek]
                self._entries[norm] = entry
                while len(self._entries) > self.max_open:
                    _, old = self._entries.popitem(last=False)
                    try:
                        old[0].release()
                    except Exception:
                        pass

            cap, next_idx, _, _, broken_seek = entry
            ext = os.path.splitext(norm)[1].lower()
            delta = frame_idx - next_idx
            if delta == 0:
                pass
            elif broken_seek:
                # Contenedor WebM/MKV con duración/Cues corruptos: `cap.set` suele devolver frame 0;
                # avanzar secuencialmente (reabriendo desde 0 solo si retrocede).
                if delta < 0 or next_idx < 0:
                    try:
                        cap.release()
                    except Exception:
                        pass
                    cap = cv2.VideoCapture(norm)
                    if not cap.isOpened():
                        return None
                    entry[0] = cap
                    delta = frame_idx
                for _ in range(delta):
                    if not cap.grab():
                        entry[1] = -1
                        return None
            elif 0 < delta <= 240:
                for _ in range(delta):
                    if not cap.grab():
                        return None
            elif ext == ".webm" and frame_idx < 450:
                if not exact_seek_capture(cap, frame_idx):
                    return None
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)

            ok, frame = cap.read()
            if not ok or frame is None:
                entry[1] = -1
                entry[2] = -1
                entry[3] = None
                return None
            entry[1] = frame_idx + 1
            entry[2] = frame_idx
            entry[3] = frame
            return frame.copy()

    def clear(self):
        with self._lock:
            while self._entries:
                _, old = self._entries.popitem(last=False)
                try:
                    old[0].release()
                except Exception:
                    pass


_FRAME_CACHE = _VideoCaptureCache(max_open=3)


def clear_frame_cache():
    """Libera las capturas cacheadas del visor."""
    _FRAME_CACHE.clear()


def read_frame_at(path: str, frame_idx: int) -> Optional[np.ndarray]:
    """Lee un fotograma específico usando caché persistente para previsualización rápida."""
    return _FRAME_CACHE.read(path, frame_idx)


class FFmpegAlphaReader:
    """Lee cuadros BGRA (con canal alfa real) desde .mov / .webm usando FFmpeg (con reescalado y FPS opcionales)."""

    def __init__(
        self,
        path: str,
        width: int,
        height: int,
        start_sec: float = 0.0,
        out_fps: float = 0.0,
        out_size: Optional[Tuple[int, int]] = None,
        threads: int = 0,
        duration_sec: float = 0.0,
    ):
        self.ffmpeg = shutil.which("ffmpeg")
        if not self.ffmpeg:
            raise RuntimeError("FFmpeg is not installed on PATH to read native alpha.")
        out_w, out_h = (int(out_size[0]), int(out_size[1])) if out_size is not None else (int(width), int(height))
        self.width = out_w
        self.height = out_h
        self.frame_bytes = out_w * out_h * 4
        cmd = [self.ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", str(int(threads))]
        if start_sec > 0:
            cmd += ["-ss", f"{start_sec:.6f}"]
        if duration_sec > 0:
            cmd += ["-t", f"{duration_sec:.6f}"]
        cmd += ["-i", path]
        vf_parts = []
        if out_fps > 0:
            vf_parts.append(f"fps={out_fps:.6f}")
        if (out_w, out_h) != (int(width), int(height)):
            vf_parts.append(f"scale={out_w}:{out_h}:flags=bilinear")
        if vf_parts:
            cmd += ["-vf", ",".join(vf_parts)]
        cmd += [
            "-f", "rawvideo",
            "-pix_fmt", "bgra",
            "pipe:1",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self.frame_bytes * 4,
        )

    def read(self) -> Tuple[bool, Optional[np.ndarray], Optional[np.ndarray]]:
        if self.proc is None or self.proc.stdout is None:
            return False, None, None
        raw = self.proc.stdout.read(self.frame_bytes)
        if len(raw) != self.frame_bytes:
            return False, None, None
        bgra = np.frombuffer(raw, dtype=np.uint8).reshape((self.height, self.width, 4))
        return True, bgra[:, :, :3].copy(), bgra[:, :, 3].copy()

    def release(self):
        if self.proc is not None:
            try:
                if self.proc.stdout:
                    self.proc.stdout.close()
                self.proc.terminate()
                self.proc.wait(timeout=2)
            except Exception:
                pass
            self.proc = None


def extract_rgb_and_mask(
    frame_ref: np.ndarray,
    mask_mode: str = "auto_black",
    target_size: Optional[Tuple[int, int]] = None,
    external_mask_frame: Optional[np.ndarray] = None,
    alpha_channel: Optional[np.ndarray] = None,
    black_threshold: int = 15,
    alpha_threshold: int = 200,
    erode_px: int = 0,
    dilate_px: int = 0,
    flip_h: bool = False,
    flip_v: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Devuelve (rgb_bgr, mask_u8) adaptados al tamaño deseado.
    Soporta .webm empaquetado 2/3 RGB + 1/3 Alfa, fondo negro, chroma verde/cian y alfa externo.
    """
    if mask_mode == "packed_2_3":
        h_raw = frame_ref.shape[0]
        split_y = int(round(h_raw * 2.0 / 3.0))
        rgb = frame_ref[:split_y, :]
        alpha_raw = cv2.cvtColor(frame_ref[split_y:, :], cv2.COLOR_BGR2GRAY)
        if target_size is not None and (rgb.shape[1], rgb.shape[0]) != target_size:
            tw, th = target_size
            interp = cv2.INTER_AREA if tw < rgb.shape[1] else cv2.INTER_CUBIC
            rgb = cv2.resize(rgb, (tw, th), interpolation=interp)
            alpha_raw = cv2.resize(alpha_raw, (tw, th), interpolation=cv2.INTER_LINEAR)
        elif (alpha_raw.shape[1], alpha_raw.shape[0]) != (rgb.shape[1], rgb.shape[0]):
            alpha_raw = cv2.resize(alpha_raw, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
        _, mask = cv2.threshold(alpha_raw, int(alpha_threshold), 255, cv2.THRESH_BINARY)
        # Eliminar ruido estático sal-y-pimienta en el canal alfa de transiciones glitch
        # (ej. TillTheWorldEnds f=2559/3609 donde el fondo alfa tiene estática de TV con mediana ~96;
        # en alfas normales la mediana es 0, por lo que el coste/efecto es nulo).
        a_med = int(np.median(alpha_raw[::4, ::4]))
        if 15 <= a_med <= 215:
            mask = cv2.medianBlur(mask, 5)
    else:
        rgb = frame_ref
        if target_size is not None and (rgb.shape[1], rgb.shape[0]) != target_size:
            interp = cv2.INTER_AREA if target_size[0] < rgb.shape[1] else cv2.INTER_CUBIC
            rgb = cv2.resize(rgb, target_size, interpolation=interp)

        if mask_mode == "mov_alpha" and alpha_channel is not None:
            a = alpha_channel
            if (a.shape[1], a.shape[0]) != (rgb.shape[1], rgb.shape[0]):
                a = cv2.resize(a, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            rgb = composite_alpha_bgr(rgb, a, (0, 0, 0))
            _, mask = cv2.threshold(a, 127, 255, cv2.THRESH_BINARY)
        elif mask_mode == "external_alpha" and external_mask_frame is not None:
            g = cv2.cvtColor(external_mask_frame, cv2.COLOR_BGR2GRAY)
            if (g.shape[1], g.shape[0]) != (rgb.shape[1], rgb.shape[0]):
                g = cv2.resize(g, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
            _, mask = cv2.threshold(g, 127, 255, cv2.THRESH_BINARY)
        elif mask_mode == "chroma_green":
            hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
            bg = cv2.inRange(hsv, np.array([35, 50, 40]), np.array([85, 255, 255]))
            mask = cv2.bitwise_not(bg)
        elif mask_mode == "chroma_cyan":
            hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
            bg = cv2.inRange(hsv, np.array([80, 60, 50]), np.array([105, 255, 255]))
            mask = cv2.bitwise_not(bg)
        else:
            # auto_black
            max_ch = np.max(rgb, axis=2)
            _, mask = cv2.threshold(max_ch, int(black_threshold), 255, cv2.THRESH_BINARY)
            k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close)

    if erode_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (erode_px * 2 + 1, erode_px * 2 + 1))
        eroded = cv2.erode(mask, k, iterations=1)
        if cv2.countNonZero(eroded) >= 60:
            mask = eroded
    if dilate_px > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
        mask = cv2.dilate(mask, k, iterations=1)

    if flip_h and flip_v:
        rgb = cv2.flip(rgb, -1)
        mask = cv2.flip(mask, -1)
    elif flip_h:
        rgb = cv2.flip(rgb, 1)
        mask = cv2.flip(mask, 1)
    elif flip_v:
        rgb = cv2.flip(rgb, 0)
        mask = cv2.flip(mask, 0)

    return rgb, mask


def compute_edges(frame_bgr: np.ndarray, use_clahe: bool = False) -> np.ndarray:
    """Mapa de bordes Sobel con compensación opcional CLAHE para sombras duras."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    return np.clip(mag * 0.5, 0, 255).astype(np.uint8)


def compute_gray(frame_bgr: np.ndarray, use_clahe: bool = False) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        gray = clahe.apply(gray)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def apply_clahe_bgr(frame_bgr: np.ndarray, clip_limit: float = 2.2) -> np.ndarray:
    """Aplica CLAHE solo sobre luminancia L en Lab para preservar tonos en rastreo RGB."""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class VideoExporter:
    """Exporta .mp4 (NVENC si hay GPU NVIDIA + FFmpeg), .webm o .mov (con soporte opcional de canal alfa)."""

    def __init__(
        self,
        out_path: str,
        width: int,
        height: int,
        fps: float,
        use_nvenc: bool = True,
        with_alpha: bool = False,
    ):
        self.out_path = out_path
        self.width = width
        self.height = height
        self.fps = fps
        self.proc = None
        self.cv_writer = None

        parent = os.path.dirname(os.path.abspath(out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)

        ext = os.path.splitext(out_path)[1].lower()
        self.with_alpha = bool(with_alpha and ext in (".mov", ".webm"))
        ffmpeg = shutil.which("ffmpeg")

        if ffmpeg:
            in_pix = "bgra" if self.with_alpha else "bgr24"
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo",
                "-vcodec", "rawvideo",
                "-pix_fmt", in_pix,
                "-s", f"{width}x{height}",
                "-r", f"{fps:.6f}",
                "-i", "pipe:0",
            ]
            if ext == ".webm":
                out_pix = "yuva420p" if self.with_alpha else "yuv420p"
                cmd += ["-c:v", "libvpx-vp9", "-crf", "24", "-b:v", "0", "-pix_fmt", out_pix, out_path]
            elif ext == ".mov":
                if self.with_alpha:
                    cmd += ["-c:v", "prores_ks", "-profile:v", "4444", "-pix_fmt", "yuva444p10le", out_path]
                else:
                    cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le", out_path]
            else:
                if use_nvenc:
                    cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18", "-pix_fmt", "yuv420p", out_path]
                else:
                    cmd += ["-c:v", "libx264", "-crf", "18", "-preset", "fast", "-pix_fmt", "yuv420p", out_path]
            try:
                self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
                return
            except Exception:
                self.proc = None

        fourcc = cv2.VideoWriter_fourcc(*("VP80" if ext == ".webm" else "mp4v"))
        self.cv_writer = cv2.VideoWriter(out_path, fourcc, fps, (width, height))

    def write(self, frame_bgr: np.ndarray):
        if frame_bgr.shape[1] != self.width or frame_bgr.shape[0] != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_LINEAR)
        if self.with_alpha:
            if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA)
        elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4:
            frame_bgr = frame_bgr[:, :, :3]
        if self.proc is not None and self.proc.stdin is not None:
            self.proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
        elif self.cv_writer is not None:
            self.cv_writer.write(frame_bgr[:, :, :3] if frame_bgr.shape[2] == 4 else frame_bgr)

    def release(self):
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.wait(timeout=60)
            except Exception:
                pass
            self.proc = None
        if self.cv_writer is not None:
            self.cv_writer.release()
            self.cv_writer = None
