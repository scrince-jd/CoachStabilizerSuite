# Hallazgos de Pruebas Reales, Limitaciones y Hoja de Ruta

## 1. Hallazgos confirmados en pruebas reales

### A. Por qué el resultado 3D se sentía *shaky*
En pruebas sobre un mapa de 5312 frames (`Corr: 0.99–1.00`), el resultado visual se percibía tembloroso por tres motivos combinados:
1. **`Mediana: 3` sin `Savitzky-Golay`:** la mediana de 3 frames tiende a repetir valores idénticos 2–3 frames seguidos, creando micro-escalones perceptibles a 25 fps.
   - *Solución aplicada:* recomendar `Mediana: Off` + `Savitzky-Golay: 7–11` con `Anti-cortes` activo.
2. **Efecto palanca en `Posicionar bordes` 3D:** al estimar una homografía de 8 grados de libertad sobre la silueta central del coach, una variación de ~0.5 px en inclinación se amplifica en las 4 esquinas de `1920x1080`, haciendo que el cuadro "respire".
   - *Solución aplicada en v1.2:* se agregó el modo **`Estabilizar Afín (Anti-shaky)`** (6 grados de libertad, sin perspectiva proyectiva).
3. **Frames dudosos en flashes / entrada / salida:** en el mapa probado había tramos aislados con saltos largos (ej. frames `2553–2558`, `3603–3608` y salida final `5196+`). Si se suaviza sin reparar esos tramos primero, los picos contaminan los frames vecinos.
   - *Flujo recomendado:* `Restaurar` → `Reparar dudosos` (o `Interpolar [In-Out]`) → `Aplicar suavizado` (con `Anti-cortes`).

### B. Estabilización sin RAW en JD Next (Glow / Contorno)
- **Ventaja real del glow:** cuando el glow forma parte de la capa del coach antes de la cámara, su grosor radial escala proporcionalmente al zoom y **no cambia cuando el coach se agacha**, a diferencia de la altura del cuerpo.
- **Limitaciones inherentes:**
  - El glow solo informa sobre **escala (zoom)**, no distingue si el coach caminó hacia un lado o si la cámara paneó, ni calcula sesgo 3D. Por eso la posición X/Y se apoya en el esqueleto (ancla al piso o cadera).
  - Si el glow pulsa con el ritmo (cambia de brillo), un umbral fijo falla; por eso `core/glow.py` usa **FWHM** (ancho a media altura relativo al pico local), probado contra caídas del 40% en brillo con variación `< 0.25 px` en pruebas sintéticas.
  - En alejamientos extremos, la compresión del video puede reducir el glow a 1–3 px borrosos; el modo **Híbrido (Huesos + Glow)** mitiga esto ponderando por confianza.
  - **Pendiente de calibrar con video real de JD Next:** `core/glow.py` se validó con videos sintéticos de prueba (el usuario no tenía un clip de JD Next a la mano al crear v1.2). Conviene probarlo en mapas reales de JD Next y ajustar `min_contrast`, `max_r` o el mapa de energía (`val`/`sat`/color del glow) según los resultados reales.

---

## 2. Ideas y mejoras recomendadas para continuar en Antigravity (v1.3+)

1. **Calibración visual de Glow JD Next:**
   - Añadir un modo de vista previa `"glow_debug"` en `ui/main_window.py` que dibuje sobre el coach la banda corporal y los rayos/muestras FWHM aceptadas para que el usuario vea exactamente qué está midiendo el detector de glow.
   - Permitir seleccionar el **color objetivo del glow** (cuentagotas o selector HSV) para aislar glows de color específico frente a fondos brillantes.
2. **Aceleración real de 3D / Afín y rendimiento de preview:**
   - `ECC` y `SIFT` corren actualmente en CPU (~6 fps en 1080p al 50%). Se puede paralelizar por bloques/planos con `ProcessPoolExecutor` o acelerar la fase `ECC` con PyTorch CUDA (optimizador Gauss-Newton/Adam sobre `grid_sample` en GPU) para superar 30–60 fps en tarjetas NVIDIA.
   - Mantener caché de `cv2.VideoCapture` abierto para el scrubbing del mini-editor en lugar de abrir y cerrar el archivo en cada `read_frame_at`, haciendo el playback y arrastre del timeline instantáneos incluso en `.webm`.
3. **Exportación directa con canal alfa (`.mov` ProRes 4444 / WebM VP9 alpha):**
   - Actualmente `VideoExporter` renderiza en `bgr24` sin alfa. Añadir soporte `bgra` + `prores_ks -profile:v 4444 -pix_fmt yuva444p10le` permitiría exportar el RAW ya movido/estabilizado con transparencia directa para Vegas Pro o AE.
4. **Rastreo de fondo/piso para mapas sin RAW (estilo Mocha ligero):**
   - En mapas sin RAW donde el escenario comparte cámara con el coach, enmascarar al coach usando YOLO-Seg/Pose y calcular flujo óptico / homografía sobre el **fondo (piso)** permitiría cancelar paneos, zooms y hasta perspectiva 3D conservando el 100% de los desplazamientos reales de la coreografía.
5. **Atajos de teclado y edición fina de keyframes en el mini-editor:**
   - Atajos tipo NLE: `Espacio` (Play/Pausa), `←`/`→` (±1 frame), `I`/`O` (Marcar In/Out), `Ctrl+Z` (Deshacer edición de keyframes), y un pequeño inspector numérico para editar o borrar keyframes individuales en la gráfica.
6. **Instalación automática/verificación de entorno:**
   - Detectar en `main.py` si existe GPU NVIDIA vía `nvidia-smi` sin PyTorch CUDA instalado y ofrecer en la UI un diálogo de ayuda rápida con el comando exacto para habilitar CUDA.
