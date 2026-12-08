# Contexto del Proyecto e Historial de Desarrollo

## 1. Propósito principal

**Coach Stabilizer Suite** es una aplicación de escritorio en Python (PySide6 + OpenCV) diseñada para automatizar el rastreo, copia de movimiento y estabilización de videos de bailarines (*coaches*), principalmente dentro de flujos de edición de **Just Dance** y **Just Dance Next (JD Next)** en **Adobe After Effects** (en español), Vegas Pro y Topaz Video.

El flujo resuelve cuatro necesidades concretas:

1. **Copiar movimiento (RAW arriba del Terminado):**
   El usuario tiene un video *Terminado* (1080p, típicamente 25 fps, con escenario y movimientos de cámara 2D en posición/escala) y un video *RAW* del coach quieto (frecuentemente grabado en **espejo horizontal** sobre fondo negro o chroma). El objetivo es colocar el RAW exactamente encima del terminado copiando su posición y escala cuadro por cuadro.
2. **Estabilizar 3D con referencia (Perspectiva / `Posicionar bordes`):**
   El coach es una capa 2D moviéndose dentro de un escenario 3D (cambia posición, escala, rotación y sesgo/perspectiva). El usuario tiene el video *Terminado* en 1080p y un video de *Referencia* en baja calidad (ej. `640x540` WebM empaquetado de thumbnails/extracts, o reescalado con Topaz Video) donde el coach está quieto y ya editado con colores similares. El objetivo es estabilizar el video 1080p invirtiendo la homografía 3D.
3. **Estabilizar 2D / Afín con referencia:**
   Variantes más rígidas cuando no se necesita perspectiva 3D completa (o cuando la perspectiva 3D hace que las esquinas "respiren").
4. **Estabilizar sin RAW (JD Next / IA Pose + Grosor de Glow):**
   Cuando no existe video RAW ni thumbnail quieto (como suele pasar en mapas de **JD Next**), cancelar el zoom y el desplazamiento apoyándose en detección de esqueleto (IA Pose) y/o en el grosor radial del glow/contorno luminoso alrededor del coach.

---

## 2. Entorno del usuario

- **Sistema operativo:** Windows 10/11 (PowerShell / CMD, ejecución con `py`).
- **Hardware:** PC con procesador de **16 hilos CPU** y tarjeta gráfica **NVIDIA** (FFmpeg con **NVENC OK** detectado; PyTorch CUDA y Ultralytics opcionales según instalación).
- **Software de edición:**
  - **Adobe After Effects** en **español** (probado en AE 2027, formato de portapapeles `9.0`, efecto `Posicionar bordes` dentro de `Distorsionar`).
  - Composiciones típicas: `1920x1080`, `25 fps`.
  - **Topaz Video** para upscaling de referencias de baja resolución (360p → 1080p).
- **Preferencias de UX solicitadas por el usuario:**
  - Interfaz oscura estilo **mini-editor** en `PySide6` (visor integrado, timeline arrastrable, gráfica de confianza, marcadores `[In]`/`[Out]`, reproducción).
  - Soporte nativo para `.mp4`, `.webm` (normal y empaquetado) y `.mov`.
  - Botón directo para **copiar keyframes al portapapeles** para After Effects, además de exportar `.txt`, `.jsx` y renderizar video.
  - **Cola de tareas** para procesar varios videos o tramos de corrido.
  - **Presets** guardables, suavizado regulable (Mediana / Savitzky-Golay) y casilla **CLAHE** para compensar sombras duras.

---

## 3. Cronología de evolución (Resumen de sesiones previas)

### Fase 0 — Scripts independientes iniciales
- **Alineación 2D (`alinear_coach_escala.py`):** Búsqueda de plantilla con máscara (`TM_CCORR_NORMED`) sobre mapas de bordes Sobel en dos pasadas (gruesa + fina subpíxel) para copiar posición y escala de RAW → Terminado.
- **Estabilización 3D (`estabilizar_3d.py`):** Homografía 3D por fotograma con `cv2.findTransformECC(MOTION_HOMOGRAPHY)` + recuperación global con `SIFT` + `RANSAC`, desempaquetando automáticamente `.webm` `640x540` (2/3 RGB cian arriba + 1/3 Alfa blanco/negro abajo).
- **Detector visual de desfase (`buscar_desfase.py`):** Compara 5 poses ancla de la referencia con `SIFT` + homografía sobre una ventana de búsqueda del terminado, insensible a movimientos de cámara 3D y sin requerir audio.
  - *Caso real probado:* Un video terminado de `03:35` (`1920x1080`, VP80, `25 fps`) vs referencia empaquetada de `03:32` (`640x540`, VP80). El detector encontró un desfase exacto de **`+3.4400s`** (**86 fotogramas**, timecode `0:00:03:11`, 93 inliers) en ~21 segundos. Al procesarlo completo (5312 frames), la correlación alcanzó **`0.99–1.00`** de forma sostenida (~6.4 fps en CPU).
- **Hallazgo crítico de After Effects en español:**
  - Al pegar el `.txt` inicial (`Adobe After Effects 8.0 Keyframe Data` con `Corner Pin #1 / Upper Left #2`), After Effects en español **no hacía nada**.
  - Se inspeccionaron keyframes copiados directamente desde el AE en español del usuario y se confirmó el encabezado exacto requerido (`Adobe After Effects 9.0 Keyframe Data`, etiqueta `Layer`, `Posicionar bordes #1`, `Borde superior izquierdo #2`, etc.).
  - También se añadió generación de scripts **`.jsx`** (ExtendScript usando matchNames internos `ADBE Corner Pin` y `ADBE Transform Group`), totalmente independientes del idioma.

### Versión 1.0 — `CoachStabilizerSuite.zip`
- Unificación de todos los flujos en una sola app modular con GUI estilo mini-editor (`PySide6`).
- Inclusión de:
  - 4 modos: `copy_2d`, `stabilize_3d`, `stabilize_2d_ref`, `stabilize_2d_noraw`.
  - Sincronizador automático integrado con vista Magenta/Verde y ajuste fino `±1F`.
  - Gráfica de confianza interactiva, salto a frames dudosos, reparación automática, interpolación de tramo `[In-Out]` y reprocesamiento parcial sin rehacer todo el video.
  - Importador de `.txt` existentes de AE (8.0/9.0, ES/EN) para limpiar/suavizar sin reprocesar.
  - Aceleración NVIDIA (PyTorch CUDA para `match_template_masked`, YOLOv8-Pose CUDA, FFmpeg `h264_nvenc`).
  - Cola de tareas en segundo plano y gestor de presets.

### Versión 1.1 — `CoachStabilizerSuite_v1.1.zip`
- **Problema reportado por el usuario:** Muchos videos RAW de Just Dance se graban invertidos en **espejo horizontal** respecto al video terminado, haciendo imposible empatar siluetas sin voltearlos antes. Además, en la UI el panel izquierdo recortaba ligeramente los campos de `Paso`, `Radio` y el botón de cola.
- **Cambios aplicados:**
  - Se agregaron casillas **`Voltear RAW horizontal (Espejo)`** y **`Voltear vertical`** en la sección 1 (conectadas a preview, sincronizador, motores 2D/3D y render).
  - Se agregó la casilla **`Escala X negativa en AE`** en el panel de exportación: permite pegar keyframes con escala `-X%, +Y%` directamente sobre una capa RAW sin voltear en After Effects (tanto en portapapeles/`.txt` como en `.jsx`).
  - Se añadió el preset `Just Dance: RAW Invertido (Espejo H) -> Terminado`.
  - Se amplió el ancho mínimo/máximo del panel izquierdo (`425–560 px`) y se compactaron los spinboxes.

### Versión 1.2 — `CoachStabilizerSuite_v1.2.zip` (versión actual)
- **Problemas / peticiones que motivaron esta versión:**
  1. El usuario notó que el resultado de estabilización 3D se veía un poco ***shaky*** (causado por tener `Mediana: 3` sola sin `Savitzky-Golay`, por el efecto palanca de la homografía 3D en las esquinas y por los ~181 frames dudosos sin reparar antes de suavizar).
  2. Una amiga del usuario (Sofie) sugirió dar soporte a **JD Next** sin RAW guiándose por el **tamaño del glow** alrededor del coach (si el glow es más chico, el coach está más lejos; si es más grande, está más cerca).
- **Cambios aplicados:**
  - **Nuevo módulo `core/glow.py`:** Mide el grosor radial del glow/contorno del coach mediante **ancho a media altura (FWHM)** en hasta 64 perfiles perpendiculares al borde del cuerpo (usando una banda corporal guiada por el esqueleto si hay IA Pose). Al ser FWHM relativo al pico local, resiste pulsos de brillo al ritmo de la música.
  - **Modos de escala sin RAW (JD Next):** Selector `Escala sin RAW` con `Híbrido: Huesos + Glow`, `Solo Glow / Contorno` y `Solo Huesos`.
  - **Nuevo modo `Estabilizar Afín (Anti-shaky, sin perspectiva 3D)`:** Usa `MOTION_AFFINE` (`ECC` + `estimateAffine2D` con RANSAC) y exporta igualmente a `Posicionar bordes`, eliminando la "respiración" de perspectiva en esquinas.
  - **Suavizado `Anti-cortes` (`detect_cut_indices` en `core/filters.py`):** Detecta cambios bruscos de cámara mediante MAD (desviación absoluta mediana) y suaviza cada plano de forma independiente para evitar rebotes en cortes.
  - **Nuevos presets** para JD Next (Híbrido / Solo Glow) y Estabilizar Afín.
