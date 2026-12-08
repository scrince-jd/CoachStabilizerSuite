# Project Context and Development History

## 1. Primary Purpose

**Coach Stabilizer Suite** is a Python desktop application (PySide6 + OpenCV) designed to automate tracking, motion copying, and stabilization of dancer (*coach*) videos, primarily for **Just Dance** and **Just Dance Next (JD Next)** editing workflows in **Adobe After Effects** (defaulting to English `language="en"` AE 8.0 export, with full Spanish `language="es"` AE 9.0 support via the GUI dropdown or `--lang es`), Vegas Pro, and Topaz Video.

The workflow addresses four concrete needs:

1. **Copy Motion (RAW on top of Final):**
   The user has a *Final* video (1080p, typically 25 fps, with stage background and 2D camera position/scale moves) and a static *RAW* video of the coach (often recorded **horizontally mirrored** over a black or chroma background). The goal is to overlay the RAW directly on top of the final video by matching its position and scale frame by frame.
2. **3D Stabilization with Reference (Perspective / Corner Pin / `Posicionar bordes`):**
   The coach is a 2D layer moving inside a 3D stage (changing position, scale, rotation, and skew/perspective). The user has the 1080p *Final* video and a lower-resolution *Reference* video (e.g., `640x540` packed WebM from thumbnails/extracts, or upscaled with Topaz Video) where the coach is stationary and already edited with similar colors. The goal is to stabilize the 1080p video by inverting the 3D homography.
3. **2D / Affine Stabilization with Reference:**
   More rigid variants when full 3D perspective is unnecessary (or when 3D perspective makes the corners "breathe").
4. **Stabilization Without RAW (JD Next / AI Pose + Glow Width):**
   When neither a RAW nor a static thumbnail exists (common for **JD Next** maps), cancel zoom and translation using skeleton detection (AI Pose) and/or the radial width of the luminous glow/outline around the coach.

---

## 2. Original User Environment

- **Operating system:** Windows 10/11 (PowerShell / CMD, executed with `py`).
- **Hardware:** PC with a **16-thread CPU** and an **NVIDIA** GPU (FFmpeg with **NVENC OK** detected; PyTorch CUDA and Ultralytics optional depending on installation).
- **Editing software:**
  - **Adobe After Effects** in **Spanish** (originally tested on AE 2027, clipboard format `9.0`, `Posicionar bordes` effect under `Distorsionar`). Note: the suite now defaults to English AE 8.0 (`language="en"`), while retaining full Spanish AE 9.0 support (`language="es"`) via the GUI dropdown or `--lang es`.
  - Typical compositions: `1920x1080`, `25 fps`.
  - **Topaz Video** for upscaling low-resolution references (360p → 1080p).
- **Requested UX preferences:**
  - Dark **mini-editor** style UI in `PySide6` (integrated viewer, scrubbable timeline, confidence graph, `[In]`/`[Out]` markers, playback).
  - Native support for `.mp4`, `.webm` (standard and packed), and `.mov`.
  - One-click button to **copy keyframes to the clipboard** for After Effects, in addition to exporting `.txt`, `.jsx`, and rendered video.
  - **Task queue** for batch-processing multiple videos or segments unattended.
  - Saveable **presets**, adjustable smoothing (Median / Savitzky-Golay), and a **CLAHE** toggle to compensate for harsh shadows.

---

## 3. Evolution Timeline (Summary of Previous Sessions)

### Phase 0 — Initial Standalone Scripts
- **2D alignment (`alinear_coach_escala.py`):** Masked template matching (`TM_CCORR_NORMED`) over Sobel edge maps in two passes (coarse + subpixel fine) to copy position and scale from RAW → Final.
- **3D stabilization (`estabilizar_3d.py`):** Per-frame 3D homography via `cv2.findTransformECC(MOTION_HOMOGRAPHY)` + global recovery with `SIFT` + `RANSAC`, automatically unpacking `640x540` `.webm` files (2/3 cyan RGB on top + 1/3 black-and-white Alpha on bottom).
- **Visual offset detector (`buscar_desfase.py`):** Matches 5 anchor poses from the reference using `SIFT` + homography over a search window in the final video, invariant to 3D camera moves and requiring no audio.
  - *Real-world test case:* A `03:35` final video (`1920x1080`, VP80, `25 fps`) vs. a `03:32` packed reference (`640x540`, VP80). The detector found an exact offset of **`+3.4400s`** (**86 frames**, timecode `0:00:03:11`, 93 inliers) in ~21 seconds. Running the full video (5312 frames) sustained **`0.99–1.00`** correlation (~6.4 fps on CPU).
- **Critical Spanish After Effects finding:**
  - Pasting the initial `.txt` (`Adobe After Effects 8.0 Keyframe Data` with `Corner Pin #1 / Upper Left #2`) into Spanish After Effects **did nothing**.
  - Inspecting keyframes copied directly from the user's Spanish AE confirmed the exact required header and tokens (`Adobe After Effects 9.0 Keyframe Data`, `Layer` tag, `Posicionar bordes #1`, `Borde superior izquierdo #2`, etc.).
  - **`.jsx`** script generation (ExtendScript using internal matchNames `ADBE Corner Pin` and `ADBE Transform Group`) was also added as a completely language-independent export option.

### Version 1.0 — `CoachStabilizerSuite.zip`
- Unified all workflows into a single modular desktop app with a mini-editor GUI (`PySide6`).
- Included:
  - 4 modes: `copy_2d`, `stabilize_3d`, `stabilize_2d_ref`, `stabilize_2d_noraw`.
  - Built-in automatic synchronizer with Magenta/Green overlay view and `±1F` fine nudging.
  - Interactive confidence graph, jump-to-bad-frame navigation, auto-repair, `[In-Out]` segment interpolation, and partial re-tracking without reprocessing the entire video.
  - Importer for existing AE `.txt` files (8.0/9.0, ES/EN) to clean/smooth keyframes without re-tracking.
  - NVIDIA acceleration (PyTorch CUDA for `match_template_masked`, YOLOv8-Pose CUDA, FFmpeg `h264_nvenc`).
  - Background task queue and preset manager.

### Version 1.1 — `CoachStabilizerSuite_v1.1.zip`
- **User-reported issue:** Many Just Dance RAW videos are recorded **horizontally mirrored** relative to the final video, making silhouette matching impossible without flipping them first. In addition, the left UI panel slightly clipped the `Step`, `Radius`, and queue button fields.
- **Changes applied:**
  - Added **`Flip RAW horizontally (Mirror)`** and **`Flip vertically`** checkboxes in section 1 (wired to preview, synchronizer, 2D/3D engines, and rendering).
  - Added **`Negative X scale in AE`** checkbox in the export panel: lets users paste `-X%, +Y%` scale keyframes directly onto an unflipped RAW layer in After Effects (supported in clipboard/`.txt` and `.jsx`).
  - Added the mirrored-RAW preset (`Just Dance: RAW Invertido (Espejo H) -> Terminado`, later localized to English).
  - Widened the left panel min/max width (`425–560 px`) and compacted the spinboxes.

### Version 1.2 — `CoachStabilizerSuite_v1.2.zip` (historical baseline of this doc)
- **Issues / feature requests driving this release:**
  1. The user noticed 3D stabilization output looked slightly ***shaky*** (caused by using `Median: 3` alone without `Savitzky-Golay`, the corner leverage effect of 3D homography, and ~181 unrepaired low-confidence frames contaminating smoothing).
  2. A friend of the user (Sofie) suggested supporting RAW-less **JD Next** stabilization by tracking the **size of the glow** around the coach (smaller glow = coach further away; larger glow = coach closer).
- **Changes applied:**
  - **New `core/glow.py` module:** Measures the radial width of the coach's glow/outline using **full width at half maximum (FWHM)** across up to 64 profiles perpendicular to the body edge (inside a skeleton-guided body band when AI Pose is available). Because FWHM is relative to the local peak, it resists brightness pulses synced to the beat.
  - **RAW-less scale modes (JD Next):** `Scale without RAW` selector with `Hybrid: Bones + Glow`, `Glow / Outline Only`, and `Bones Only`.
  - **New `Stabilize Affine (Anti-shaky, no 3D perspective)` mode:** Uses `MOTION_AFFINE` (`ECC` + `estimateAffine2D` with RANSAC) and still exports to Corner Pin (`Posicionar bordes` in Spanish AE 9.0), eliminating perspective corner "breathing".
  - **`Anti-cuts` smoothing (`detect_cut_indices` in `core/filters.py`):** Detects abrupt camera cuts via MAD (median absolute deviation) and smooths each shot independently to prevent overshoot/ringing across cuts.
  - **New presets** for JD Next (Hybrid / Glow Only) and Affine Stabilization.
