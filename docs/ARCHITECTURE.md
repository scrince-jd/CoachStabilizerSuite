# Application Architecture

## Folder Structure

```text
CoachStabilizerSuite/
├── main.py                        # PySide6 entry point (launches MainWindow)
├── requirements.txt               # Core dependencies and optional CUDA/YOLO notes
├── install_dependencies.bat       # Interactive Windows installer
├── CHANGELOG.md                   # Changelog and quick user guide
├── presets/                       # User-saved presets (user_presets.json)
├── docs/                          # Context documentation (this folder)
├── core/                          # Pure logic (no Qt/GUI dependencies)
│   ├── __init__.py
│   ├── hardware.py                # CPU/CUDA/NVENC/YOLO detection + GPU matchTemplate
│   ├── video_io.py                # Exact reading/seeking, masks, CLAHE, FFmpegAlphaReader, VideoExporter
│   ├── sync.py                    # Automatic visual offset detector (SIFT + RANSAC)
│   ├── glow.py                    # Radial FWHM glow width measurement for JD Next
│   ├── filters.py                 # Median, Savitzky-Golay, cut detection, and interpolation
│   ├── ae_export.py               # TrackResult, TXT export/parse (EN 8.0 default / ES 9.0), and JSX generator
│   ├── engines.py                 # JobConfig, 5 tracking/stabilization engines, and renderer
│   └── presets.py                 # Default presets and JSON persistence
└── ui/                            # PySide6 graphical layer
    ├── __init__.py
    ├── theme.py                   # Dark stylesheet (DARK_QSS)
    ├── preview_widget.py          # HUD viewer + proportionally scaled QLabel
    ├── timeline_widget.py         # Interactive timeline with confidence graph and [In..Out] range
    ├── workers.py                 # QThreads: SyncWorker, TrackWorker, RenderWorker, QueueWorker
    └── main_window.py             # Mini-editor style main window (controls, viewer, tabs)
```

---

## Core Data Models

### `JobConfig` (`core/engines.py`)
Defines all parameters for a job (used for both immediate execution and `QueueItem`):
- `mode`: `"copy_2d" | "stabilize_3d" | "stabilize_affine" | "stabilize_2d_ref" | "stabilize_2d_noraw"`
- Inputs: `video_target`, `video_ref`, `video_ext_mask`, `mask_mode`, `flip_ref_h`, `flip_ref_v`
- Synchronization and trimming: `start_target_sec`, `start_ref_sec`, `frame_start`, `frame_end`
- 2D tracking: `scale_min`, `scale_max`, `scale_step`, `search_margin`, `fine_res`, `fine_radius`, `black_threshold`
- Without RAW (JD Next): `noraw_anchor` (`"floor" | "hip"`), `noraw_scale_mode` (`"hybrid" | "glow" | "bones"`)
- Post-processing: `conf_threshold`, `use_clahe`, `use_gpu`, `median_win`, `savgol_win`, `respect_cuts`, `auto_repair_bad`
- Export (queue): `ae_lang`, `out_txt_path`, `out_jsx_path`, `out_video_path`, `use_nvenc`

### `TrackResult` (`core/ae_export.py`)
Unified result consumed by the mini-editor, live filters, AE exporter, and renderer:
- `kind`: `"transform_2d"` (shape `(N, 3)` → `[pos_x, pos_y, scale_pct]`) or `"corner_pin_3d"` (shape `(N, 4, 2)` → `[UL, UR, LL, LR]`).
- `raw_data`: immutable copy of the computed data (allows restoring the original values at any time).
- `data`: active copy modified by smoothing/interpolation.
- `confidences`: `(N,)` array in `[0.0, 1.0]` powering the timeline graph and auto-repair.
- Sync and flip metadata: `fps`, `width`, `height`, `start_frame_ae`, `flip_ref_h`, `flip_ref_v`, `flip_x_scale`, `flip_y_scale`.

---

## Engine Details (`core/engines.py`)

1. **`copy_2d` / `stabilize_2d_ref` (`_run_2d_with_reference`):**
   - Extracts the silhouette/mask from the RAW and computes Sobel edge maps (`compute_edges`, with optional CLAHE).
   - **Local coarse pass:** evaluates 5 scales around `last_s` at 25% resolution using `match_template_masked` (OpenCV CPU or `torch.nn.functional.conv2d` on CUDA).
   - **Global recovery:** on frame 0 or when correlation drops, sweeps the entire `[scale_min .. scale_max]` range at 20% resolution.
   - **Subpixel fine pass:** refines position and scale at `fine_res` (default 50%) within a radius of `fine_radius`, using parabolic interpolation in X, Y, and scale.
   - In `stabilize_2d_ref` mode, inverts the transform (`inv_s = 1 / sc`, inverted translation relative to center).

2. **`stabilize_3d` and `stabilize_affine` (`_run_3d_homography`):**
   - Runs at `fine_res` (default 50% = `960x540` for 1080p) for speed and to filter out micro-artifacts from compression or Topaz Video.
   - Stage 1: continuous tracking from `H_prev` via `cv2.findTransformECC` (`MOTION_HOMOGRAPHY` for 3D or `MOTION_AFFINE` for Affine), strictly constrained to `inputMask` (eroded coach mask).
   - Stage 2 (fallback if `cc < 0.72`): global `SIFT` detection + `BFMatcher` (Lowe ratio `0.75`) + `findHomography`/`estimateAffine2D` with `RANSAC`, followed by `ECC` refinement.
   - Stage 3 (fallback if `cc < conf_threshold`): attempts `ECC` from identity; if it still fails, preserves `H_prev` and records low confidence for later repair.
   - Scales `H` back to full resolution and projects the 4 corners in AE order (`UL, UR, LL, LR`).

3. **`stabilize_2d_noraw` (`_run_2d_no_raw_pose` + `core/glow.py`):**
   - Uses `YOLOv8n-Pose` (if `ultralytics` is installed; on CUDA when available) or falls back to OpenCV's `cv2.HOGDescriptor`.
   - Extracts the anchor point (`floor`: hip X + lowest ankle Y; `hip`: hip center) and anatomical height (`shoulder-hip distance * 3.1`).
   - In `glow` and `hybrid` modes, calls `measure_coach_glow_width` (`core/glow.py`), which:
     - Builds an annular band around the skeleton to ignore distant stage neons.
     - Samples up to 64 profiles normal to the luminous contour gradient.
     - Computes the **FWHM** (full width at half maximum relative to the local peak and baseline) of each profile, discards the bottom 20% and top 20%, and returns the median along with a consistency-based confidence score (MAD).
   - Fuses glow-based scale (`ref_glow / glow_smooth`) and bone-based scale (`ref_h / heights_smooth`), dynamically weighting each signal by its per-frame confidence.

---

## Concurrency and Performance (`ui/workers.py`)

All heavy operations run in dedicated `QThread` instances to keep the UI responsive:
- `SyncWorker`: executes `detect_video_offset`.
- `TrackWorker`: executes `run_job`, emitting progress every 10 frames and a preview every 5 frames.
- `RenderWorker`: executes `render_result_video` using `VideoExporter` (FFmpeg pipe or OpenCV fallback).
- `QueueWorker`: iterates through the `QueueItem` list sequentially and writes `.txt`, `.jsx`, and optionally `.mp4`.
