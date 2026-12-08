# Documentación de Contexto — Coach Stabilizer Suite (v1.2)

Esta carpeta contiene todo el contexto técnico, historial de desarrollo, especificaciones de After Effects, formatos de video y hallazgos reales obtenidos durante la creación de **Coach Stabilizer Suite**. Está organizada para que cualquier desarrollador o agente en **Antigravity** pueda continuar el proyecto sin perder contexto.

## Índice de documentos

1. **[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**
   Objetivo del proyecto, flujo de trabajo real del usuario (Just Dance / JD Next), entorno de hardware/software y cronología completa de cambios (v1.0 → v1.1 → v1.2).
2. **[ARCHITECTURE.md](ARCHITECTURE.md)**
   Mapa de archivos, responsabilidades de cada módulo (`core/` y `ui/`), estructuras de datos (`JobConfig`, `TrackResult`) y detalle de los 5 motores de análisis.
3. **[AFTER_EFFECTS_SPEC.md](AFTER_EFFECTS_SPEC.md)**
   Especificación exacta del formato de portapapeles de After Effects en **Español (versión 9.0)** vs **Inglés (versión 8.0)**, por qué fallaba el pegado inicial, cómo funciona `Escala X negativa`, y generación de `.jsx` independiente del idioma.
4. **[VIDEO_FORMATS_AND_MASKS.md](VIDEO_FORMATS_AND_MASKS.md)**
   Detalles sobre archivos `.mp4`, `.mov`, `.webm`, el formato empaquetado de Just Dance (`640x540` 2/3 RGB cian + 1/3 Alfa), RAWs grabados en espejo, consideraciones con Topaz Video y posicionamiento exacto en VP8/VP9.
5. **[KNOWN_ISSUES_AND_ROADMAP.md](KNOWN_ISSUES_AND_ROADMAP.md)**
   Problemas detectados en pruebas reales (resultado *shaky*, respiración de perspectiva 3D, cortes/flashes), soluciones ya aplicadas y hoja de ruta recomendada para futuras versiones (especialmente calibración de **JD Next Glow**).

## Lectura rápida para agentes (Antigravity)

- **Punto de entrada:** `main.py` → `ui/main_window.py` (`MainWindow`).
- **Idioma principal de la UI y del After Effects del usuario:** Español (`Adobe After Effects 9.0 Keyframe Data`, efecto `Posicionar bordes`).
- **Dependencias base:** `PySide6`, `opencv-python`, `numpy`, `scipy`.
- **Dependencias opcionales (NVIDIA):** `torch` + `torchvision` (CUDA) para aceleración 2D/IA, `ultralytics` (`yolov8n-pose.pt`) para estabilización sin RAW, y `ffmpeg` en el PATH para NVENC (`h264_nvenc`), VP9, ProRes y canal alfa nativo de `.mov`.
- **Ejecución:** `py main.py`
