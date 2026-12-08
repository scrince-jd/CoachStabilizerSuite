# Arquitectura de la Aplicación

## Estructura de carpetas

```text
CoachStabilizerSuite/
├── main.py                        # Punto de entrada PySide6 (lanza MainWindow)
├── requirements.txt               # Dependencias base y notas opcionales CUDA/YOLO
├── instalar_dependencias.bat      # Instalador interactivo para Windows
├── LEEME.txt                      # Guía rápida de usuario
├── presets/                       # Presets guardados por el usuario (user_presets.json)
├── docs/                          # Documentación de contexto (esta carpeta)
├── core/                          # Lógica pura (sin dependencias de Qt/GUI)
│   ├── __init__.py
│   ├── hardware.py                # Detección CPU/CUDA/NVENC/YOLO + matchTemplate en GPU
│   ├── video_io.py                # Lectura/seeking exacto, máscaras, CLAHE, FFmpegAlphaReader, VideoExporter
│   ├── sync.py                    # Detector automático visual de desfase (SIFT + RANSAC)
│   ├── glow.py                    # Medición radial FWHM de grosor de glow para JD Next
│   ├── filters.py                 # Mediana, Savitzky-Golay, detección de cortes e interpolación
│   ├── ae_export.py               # TrackResult, export/parse TXT (ES 9.0 / EN 8.0) y generador JSX
│   ├── engines.py                 # JobConfig, 5 motores de rastreo/estabilización y renderizador
│   └── presets.py                 # Presets por defecto y persistencia JSON
└── ui/                            # Capa gráfica en PySide6
    ├── __init__.py
    ├── theme.py                   # Hoja de estilos oscura (DARK_QSS)
    ├── preview_widget.py          # Visor HUD + QLabel con escalado proporcional
    ├── timeline_widget.py         # Timeline interactivo con gráfica de confianza y rango [In..Out]
    ├── workers.py                 # QThreads: SyncWorker, TrackWorker, RenderWorker, QueueWorker
    └── main_window.py             # Ventana principal tipo mini-editor (controles, visor, tabs)
```

---

## Modelos de datos principales

### `JobConfig` (`core/engines.py`)
Define todos los parámetros de un trabajo (usado tanto en ejecución inmediata como en `QueueItem`):
- `mode`: `"copy_2d" | "stabilize_3d" | "stabilize_affine" | "stabilize_2d_ref" | "stabilize_2d_noraw"`
- Entradas: `video_target`, `video_ref`, `video_ext_mask`, `mask_mode`, `flip_ref_h`, `flip_ref_v`
- Sincronización y recorte: `start_target_sec`, `start_ref_sec`, `frame_start`, `frame_end`
- Rastreo 2D: `scale_min`, `scale_max`, `scale_step`, `search_margin`, `fine_res`, `fine_radius`, `black_threshold`
- Sin RAW (JD Next): `noraw_anchor` (`"floor" | "hip"`), `noraw_scale_mode` (`"hybrid" | "glow" | "bones"`)
- Post-procesado: `conf_threshold`, `use_clahe`, `use_gpu`, `median_win`, `savgol_win`, `respect_cuts`, `auto_repair_bad`
- Exportación (cola): `ae_lang`, `out_txt_path`, `out_jsx_path`, `out_video_path`, `use_nvenc`

### `TrackResult` (`core/ae_export.py`)
Resultado unificado que consume el mini-editor, los filtros en vivo, el exportador AE y el renderizador:
- `kind`: `"transform_2d"` (shape `(N, 3)` → `[pos_x, pos_y, scale_pct]`) o `"corner_pin_3d"` (shape `(N, 4, 2)` → `[UL, UR, LL, LR]`).
- `raw_data`: copia inmutable de los datos calculados (permite `Restaurar` en cualquier momento).
- `data`: copia activa modificada por suavizado/interpolación.
- `confidences`: arreglo `(N,)` en `[0.0, 1.0]` que alimenta la gráfica del timeline y la auto-reparación.
- Metadatos de sincronización y flip: `fps`, `width`, `height`, `start_frame_ae`, `flip_ref_h`, `flip_ref_v`, `flip_x_scale`, `flip_y_scale`.

---

## Detalle de los motores (`core/engines.py`)

1. **`copy_2d` / `stabilize_2d_ref` (`_run_2d_with_reference`):**
   - Extrae silueta/máscara del RAW y calcula mapas de bordes Sobel (`compute_edges`, con CLAHE opcional).
   - **Pasada gruesa local:** evalúa 5 escalas alrededor de `last_s` al 25% de resolución con `match_template_masked` (OpenCV CPU o `torch.nn.functional.conv2d` en CUDA).
   - **Recuperación global:** si es el frame 0 o baja la correlación, barre todo `[scale_min .. scale_max]` al 20% de resolución.
   - **Pasada fina subpíxel:** refina posición y escala en `fine_res` (por defecto 50%) dentro de un radio `fine_radius`, con interpolación parabólica en X, Y y escala.
   - Si el modo es `stabilize_2d_ref`, invierte la transformación (`inv_s = 1 / sc`, desplazamiento invertido respecto al centro).

2. **`stabilize_3d` y `stabilize_affine` (`_run_3d_homography`):**
   - Trabaja a `fine_res` (50% por defecto = `960x540` para 1080p) para velocidad y para filtrar micro-artefactos de compresión o Topaz Video.
   - Etapa 1: rastreo continuo desde `H_prev` mediante `cv2.findTransformECC` (`MOTION_HOMOGRAPHY` en 3D o `MOTION_AFFINE` en Afín) restringido estrictamente a `inputMask` (máscara erosionada del coach).
   - Etapa 2 (fallback si `cc < 0.72`): detección global `SIFT` + `BFMatcher` (Lowe ratio `0.75`) + `findHomography`/`estimateAffine2D` con `RANSAC`, seguida de refinamiento `ECC`.
   - Etapa 3 (fallback si `cc < conf_threshold`): intento `ECC` desde identidad; si sigue fallando, conserva `H_prev` y registra baja confianza para reparación posterior.
   - Convierte `H` a resolución completa y proyecta las 4 esquinas en orden AE (`UL, UR, LL, LR`).

3. **`stabilize_2d_noraw` (`_run_2d_no_raw_pose` + `core/glow.py`):**
   - Usa `YOLOv8n-Pose` (si `ultralytics` está instalado; en CUDA si disponible) o respaldo `cv2.HOGDescriptor` de OpenCV.
   - Extrae punto ancla (`floor`: X de cadera + Y del tobillo más bajo; `hip`: centro de cadera) y altura anatómica (`distancia hombro-cadera * 3.1`).
   - En modos `glow` e `hybrid`, llama a `measure_coach_glow_width` (`core/glow.py`), que:
     - Construye una banda anular alrededor del esqueleto para ignorar neones lejanos del escenario.
     - Muestrea hasta 64 perfiles normales al gradiente del contorno luminoso.
     - Calcula el **FWHM** (ancho a media altura relativo al pico y baseline local) de cada perfil, descarta el 20% inferior y 20% superior y devuelve la mediana y la confianza por consistencia (MAD).
   - Fusiona la escala por glow (`ref_glow / glow_smooth`) y por huesos (`ref_h / heights_smooth`) ponderando dinámicamente por la confianza de cada señal en cada fotograma.

---

## Concurrencia y rendimiento (`ui/workers.py`)

Toda operación pesada corre en `QThread` dedicados para no congelar la interfaz:
- `SyncWorker`: ejecuta `detect_video_offset`.
- `TrackWorker`: ejecuta `run_job` emitiendo progreso cada 10 frames y preview cada 5 frames.
- `RenderWorker`: ejecuta `render_result_video` con `VideoExporter` (FFmpeg pipe o OpenCV fallback).
- `QueueWorker`: recorre la lista `QueueItem` secuencialmente y guarda `.txt`, `.jsx` y opcionalmente `.mp4`.
