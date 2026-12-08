# Formatos de Video, Máscaras y Detalles de Decodificación

## 1. WebM empaquetado de Just Dance (`packed_2_3`)

Un formato muy habitual para los videos de referencia (*thumbnails* / extractos quietos) es un `.webm` (VP80) de resolución **`640x540`** (relación de aspecto ~`1.185`):
- **2/3 superiores (`640x360`):** Imagen RGB del coach ya editado sobre fondo **cian sólido**.
- **1/3 inferior (`640x180`):** Máscara alfa en blanco y negro comprimida verticalmente a la mitad de altura.

### Manejo en la suite (`core/video_io.py` y `ui/main_window.py`)
- Al cargar un `.webm` de referencia con relación `1.15 <= width/height <= 1.22`, la interfaz selecciona automáticamente el modo `WebM empaquetado (2/3 RGB + 1/3 Alfa)`.
- `extract_rgb_and_mask` corta por proporción exacta (`round(h * 2 / 3)`), por lo que también funciona si ese video empaquetado fue reescalado previamente (por ejemplo, con Topaz Video).
- Aplica umbral alto (`200`) y erosión opcional (`erode_px=2` en 3D/sync) para eliminar cualquier halo cian en el contorno antes de calcular `ECC`/`SIFT`.

---

## 2. Referencias escaladas con Topaz Video

Cuando el usuario reescala un coach de `360p` con **Topaz Video**, la IA suele introducir micro-texturas artificiales, halos de nitidez y ligero parpadeo temporal que no existen en el video terminado real de 1080p.

**Mitigaciones implementadas:**
- Tanto `compute_gray` como `compute_edges` aplican un `GaussianBlur(3, 3)` previo.
- Los motores 3D y Afín calculan la transformación al 50% de resolución (`fine_res = 0.50`, es decir `960x540`) por defecto.
- *Recomendación práctica:* Si el usuario tiene el `.webm` original de `640x540` con su canal alfa empaquetado, suele estabilizar incluso más firme que la versión de Topaz para calcular la homografía (y el resultado se aplica igualmente sobre el terminado 1080p original sin pérdida).

---

## 3. RAW invertido (espejo horizontal)

Muchos RAWs de sesiones de captura vienen grabados en espejo horizontal respecto al video final.
- `extract_rgb_and_mask(..., flip_h=True, flip_v=False)` voltea tanto el RGB como la máscara inmediatamente después de extraerlos.
- Se aplica de forma coherente en:
  - Previsualización en el mini-editor.
  - Sincronizador automático (`core/sync.py`).
  - Motores `copy_2d`, `stabilize_2d_ref`, `stabilize_3d`, `stabilize_affine`.
  - Renderizado final (`render_result_video`).

---

## 4. Seeking exacto en VP8/VP9 (`.webm`)

En archivos `.webm` (VP8/VP9), `cv2.VideoCapture.set(cv2.CAP_PROP_POS_FRAMES, n)` frecuentemente salta al *keyframe* más cercano y provoca desfases de varios frames.
- Por ello `exact_seek_capture` en `core/video_io.py` reinicia al frame `0` y avanza cuadro por cuadro usando `cap.grab()` (rápido, sin decodificar a BGR hasta el objetivo) para garantizar sincronía exacta al fotograma en los motores y el renderizado.
- En la vista previa interactiva (`read_frame_at`), usa `exact_seek_capture` para `frame_idx < 400` en `.webm` y `CAP_PROP_POS_FRAMES` para saltos más largos por velocidad. *Nota para Antigravity:* si el usuario hace scrubbing fino en `.webm` más allá del frame 400 y nota imprecisión en preview, conviene mantener un `VideoCapture` persistente o decodificar desde el último keyframe.

---

## 5. Otros tipos de máscara y exportación de video

- **Máscaras soportadas (`MASK_MODES`):**
  - `auto_black`: umbral sobre `max(B, G, R)` + apertura/cierre morfológico.
  - `packed_2_3`: 2/3 RGB arriba + 1/3 Alfa abajo.
  - `chroma_green` / `chroma_cyan`: segmentación HSV.
  - `external_alpha`: archivo de video máscara blanco/negro aparte.
  - `mov_alpha`: lectura de canal alfa real (`bgra`) mediante subproceso `FFmpegAlphaReader`.
- **Exportación (`VideoExporter`):**
  - Usa `ffmpeg` por pipe (`rawvideo bgr24`) cuando está disponible: `.mp4` con `h264_nvenc` (si `use_nvenc=True`) o `libx264`, `.webm` con `libvpx-vp9`, `.mov` con `prores_ks`.
  - Si no hay `ffmpeg`, hace fallback automático a `cv2.VideoWriter`.
