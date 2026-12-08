# Context Documentation — Coach Stabilizer Suite (v1.2)

This folder contains the full technical context, development history, After Effects specifications, video formats, and real-world findings gathered while building **Coach Stabilizer Suite**. It is organized so that any developer or agent in **Antigravity** can pick up the project without losing context.

## Document Index

1. **[PROJECT_CONTEXT.md](PROJECT_CONTEXT.md)**
   Project goals, real-world user workflow (Just Dance / JD Next), hardware/software environment, and full change timeline (v1.0 → v1.1 → v1.2).
2. **[ARCHITECTURE.md](ARCHITECTURE.md)**
   File map, module responsibilities (`core/` and `ui/`), data structures (`JobConfig`, `TrackResult`), and details of the 5 analysis engines.
3. **[AFTER_EFFECTS_SPEC.md](AFTER_EFFECTS_SPEC.md)**
   Exact After Effects clipboard format specification for **Spanish (version 9.0)** vs **English (version 8.0)**, why initial pasting failed, how negative X scale works, and language-independent `.jsx` script generation.
4. **[VIDEO_FORMATS_AND_MASKS.md](VIDEO_FORMATS_AND_MASKS.md)**
   Details on `.mp4`, `.mov`, and `.webm` files, the packed Just Dance format (`640x540` 2/3 cyan RGB + 1/3 Alpha), horizontally mirrored RAW recordings, Topaz Video considerations, and frame-exact seeking in VP8/VP9.
5. **[KNOWN_ISSUES_AND_ROADMAP.md](KNOWN_ISSUES_AND_ROADMAP.md)**
   Issues identified in real-world testing (*shaky* output, 3D perspective breathing, cuts/flashes), fixes already applied, and a recommended roadmap for future versions (especially **JD Next Glow** calibration).

## Quick Read for Agents (Antigravity)

- **Entry point:** `main.py` → `ui/main_window.py` (`MainWindow`).
- **Default UI & After Effects export language:** English (`language="en"`, `Adobe After Effects 8.0 Keyframe Data`, `Corner Pin` effect). Spanish (`language="es"`, `Adobe After Effects 9.0 Keyframe Data`, `Posicionar bordes` effect) is fully supported via the GUI dropdown or `--lang es` (historically the language of the original user's AE installation).
- **Core dependencies:** `PySide6`, `opencv-python`, `numpy`, `scipy`.
- **Optional dependencies (NVIDIA):** `torch` + `torchvision` (CUDA) for 2D/AI acceleration, `ultralytics` (`yolov8n-pose.pt`) for RAW-less stabilization, and `ffmpeg` in `PATH` for NVENC (`h264_nvenc`), VP9, ProRes, and native `.mov` alpha channels.
- **Run command:** `py main.py`
