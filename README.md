# Coach Stabilizer Suite (`v1.15`)

Aplicación de escritorio (**PySide6 + OpenCV + SciPy**) y CLI en Python para **estabilización, rastreo y copia de movimiento** de *coaches* (bailarines) en flujos de edición de **Just Dance / JD Next**, con exportación directa de keyframes para **Adobe After Effects** (Español 9.0, Inglés 8.0 y scripts `.jsx` independientes del idioma) y renderizado de video con **FFmpeg / NVIDIA NVENC**.

---

## Características principales

- **Auto-estabilización inteligente (`stabilize_auto`):** selecciona automáticamente el modelo geométrico mínimo necesario (`2D Pura`, `Similitud`, `Afín` o `3D Completo / Homografía`) validando la ganancia real por Edge-ZNCC, con detección automática de cortes de cámara y calibración de confianza/suavizado.
- **Sincronización visual automática:** calcula el desfase exacto en frames entre un video terminado HD y su referencia (sin requerir audio) y ofrece ajuste fino `±1 F` con vista superpuesta Magenta/Verde.
- **Robusto ante efectos y transiciones difíciles:**
  - **Oclusiones parciales opacas (`v1.15`):** alineador GN-IC anclado con ZNCC local por parche enmascarado para telones abriéndose/cerrándose, puertas, iris, *wipes* y *pop-ins*.
  - **Intros y outros extremos (`v1.14`):** soporte para visibilidad ultra-baja en bordes y *coaches* oscuros o envueltos en humo/halo aditivo.
  - **Efectos y sombras en primer plano (`v1.11`):** pulido robusto Tukey biweight IRLS y re-refinamiento secuencial en el modelo nativo.
  - **Tramos cortos y entradas lejanas (`v1.13`):** detección de rotaciones/3D breves, recuperación en bordes parciales y *fly-ins* de gran escala.
- **Estabilización sin RAW (`stabilize_2d_noraw`, `v1.12`):** utiliza **YOLOv8-Pose** y medición radial de *glow* (FWHM) con lectura de canal alfa nativo (`ProRes 4444`, `VP9 yuva420p`, `RGBA/BGRA`), soporte multi-coach, anclaje al piso/cadera y resampleo de FPS (`--fps 25`).
- **Mini-editor gráfico (`PySide6`):** visor interactivo, línea de tiempo, gráfica de confianza, reparación/interpolación por tramo `[In-Out]`, importador/limpiador de `.txt` de After Effects, presets y cola de tareas.
- **Exportación lista para After Effects y video:**
  - Portapapeles / `.txt` (`Adobe After Effects 9.0 Keyframe Data` en español y `8.0` en inglés, con opción de escala X negativa para RAWs en espejo).
  - `.jsx` (ExtendScript basado en `matchNames`, independiente del idioma de AE).
  - Render `.mp4` (`h264_nvenc` / CPU), `.webm` (VP9) y `.mov` (ProRes) vía FFmpeg.

---

## Requisitos e instalación (Windows)

- **Python 3.10+** (ejecutado con `py` en Windows).
- **Dependencias base:** `PySide6`, `opencv-python`, `numpy`, `scipy`.

### Instalación rápida

Ejecuta `instalar_dependencias.bat` o instala manualmente desde la terminal:

```powershell
py -m pip install -r requirements.txt
```

### Dependencias opcionales (recomendadas)

- **GPU NVIDIA (CUDA) + modo sin RAW (IA Pose):**
  ```powershell
  py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  py -m pip install ultralytics
  ```
  > *Nota:* El modelo `yolov8n-pose.pt` no se incluye en el repositorio; `ultralytics` lo descarga automáticamente la primera vez que se usa el modo `stabilize_2d_noraw`.
- **FFmpeg en el `PATH`:** necesario para renderizado acelerado **NVENC** (`.mp4`), `.webm` VP9, `.mov` ProRes, lectura de canal alfa nativo en `.mov` y recuperación de contenedores WebM con cabeceras dañadas.

---

## Uso

### Interfaz gráfica (GUI)

```powershell
py main.py
```

Arrastra el video terminado HD y el video de referencia (*thumbnail* empaquetado `640x540` o RAW) y pulsa **Estabilizar / Procesar**.

### Línea de comandos (CLI)

**Estabilización automática con referencia y render NVENC:**

```powershell
py main.py --target "video.hd.webm" --ref "video.thumbnail.webm" --render --name MiMapa_estabilizado
```

**Estabilización sin referencia (IA Pose + canal alfa, deduplicando a 25 fps):**

```powershell
py main.py --target "coach_alpha.mov" --mode stabilize_2d_noraw --fps 25 --render
```

**Opciones principales:**

| Argumento | Descripción | Valores / Defecto |
| :--- | :--- | :--- |
| `--target` | Video terminado HD (`.webm`, `.mp4`, `.mov`) | Obligatorio |
| `--ref` | Video thumbnail empaquetado o RAW de referencia | Obligatorio salvo `stabilize_2d_noraw` |
| `--mode` | Motor de rastreo / estabilización | `stabilize_auto` *(defecto)*, `stabilize_3d`, `stabilize_affine`, `stabilize_2d_ref`, `copy_2d`, `stabilize_2d_noraw` |
| `--mask` | Tipo de máscara de la referencia | `auto`, `packed_2_3`, `auto_black`, `chroma_green`, `chroma_cyan`, `external_alpha`, `mov_alpha` |
| `--smooth` | Nivel de suavizado | `auto` *(defecto)*, `off`, `soft`, `balanced`, `strong`, `ultra` |
| `--offset-frames` | Desfase manual en frames (`+` = target adelantado) | Auto-sync si se omite |
| `--conf` | Umbral manual de confianza | Auto-calibrado si se omite |
| `--fps` | FPS de salida (`0` = nativo; ej. `25` para deduplicar `.mov` 30 fps) | `0` |
| `--noraw-anchor` | Ancla en modo sin RAW | `floor` *(defecto)*, `hip` |
| `--noraw-scale` | Estimación de escala en modo sin RAW | `hybrid` *(defecto)*, `bones`, `glow` |
| `--lang` | Idioma del `.txt` de After Effects | `es` *(defecto)*, `en` |
| `--render` | Renderiza también el video resultante | Desactivado |
| `--ext` | Contenedor del render | `mp4` *(defecto)*, `webm`, `mov` |
| `--out-dir` / `--name` | Carpeta y nombre base de salida | `./output` |

Usa `py main.py --help` para ver la lista completa de flags (`--flip-h`, `--flip-v`, `--clahe`, `--gray`, `--no-repair`, `--no-cuts`, `--no-nvenc`, `--render-mode`, etc.).

---

## Estructura del proyecto

```text
CoachStabilizerSuite/
├── main.py                      # Punto de entrada GUI y CLI
├── requirements.txt             # Dependencias Python
├── instalar_dependencias.bat    # Instalador rápido para Windows
├── LEEME.txt                    # Guía rápida e historial detallado de versiones
├── core/
│   ├── ae_export.py             # Exportación After Effects (.txt ES/EN y .jsx)
│   ├── auto_tune.py             # Auto-calibración de modelo, umbral y suavizado
│   ├── engines.py               # Orquestación de modos y renderizado FFmpeg/NVENC
│   ├── filters.py               # Suavizado adaptativo, anti-cortes y postproceso
│   ├── glow.py                  # Medición radial FWHM de glow (JD Next)
│   ├── hardware.py              # Detección de CPU, CUDA y NVENC
│   ├── noraw.py                 # Motor sin RAW (YOLOv8-Pose, alfa nativo, cortes)
│   ├── precise.py               # Alineadores GN-IC (IRLS, dark/halo, low-vis, oclusión)
│   ├── presets.py               # Presets de configuración
│   ├── sync.py                  # Sincronizador visual automático
│   └── video_io.py              # Lectura/escritura de video, máscaras y WebM empaquetado
├── ui/
│   ├── main_window.py           # Ventana principal PySide6
│   ├── preview_widget.py        # Visor con modos de mezcla / diferencia
│   ├── timeline_widget.py       # Línea de tiempo y gráfica de confianza
│   ├── theme.py                 # Tema oscuro
│   └── workers.py               # Hilos de trabajo y cola de tareas
└── docs/                        # Documentación técnica de arquitectura y formatos
```

---

## Historial y documentación

- **Changelog completo (`v1.0` → `v1.15`):** ver [`LEEME.txt`](LEEME.txt).
- **Documentación técnica (`docs/`):**
  - [`docs/README.md`](docs/README.md) — Índice general
  - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Arquitectura y módulos
  - [`docs/AFTER_EFFECTS_SPEC.md`](docs/AFTER_EFFECTS_SPEC.md) — Especificación de keyframes ES 9.0 / EN 8.0 y `.jsx`
  - [`docs/VIDEO_FORMATS_AND_MASKS.md`](docs/VIDEO_FORMATS_AND_MASKS.md) — Formatos `.webm` empaquetados (`640x540`), `.mov` alfa y máscaras
  - [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) — Contexto del proyecto y flujo de trabajo
  - [`docs/KNOWN_ISSUES_AND_ROADMAP.md`](docs/KNOWN_ISSUES_AND_ROADMAP.md) — Notas y hoja de ruta
