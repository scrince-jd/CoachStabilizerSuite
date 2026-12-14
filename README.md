# Coach Stabilizer Suite (`v1.22`)

A Python desktop application (**PySide6 + OpenCV + SciPy**) and CLI tool for **pixel-perfect 2D/3D/AI-Pose stabilization, tracking, and motion copying** of dancers (*coaches*) in **Just Dance / JD Next** editing workflows, with direct keyframe export for **Adobe After Effects** (English 8.0, Spanish 9.0, and language-independent `.jsx` ExtendScript) and video rendering via **FFmpeg / NVIDIA NVENC**.

---

## Key Features

- **Smart Auto-Stabilization (`stabilize_auto`):** automatically picks the simplest geometric model needed (`Pure 2D`, `Similarity`, `Affine`, or `Full 3D / Homography`) by validating real Edge-ZNCC gain on cached peak frames, with automatic camera-cut detection, adaptive confidence thresholding, and noise-calibrated smoothing.
- **Automatic Visual Sync:** finds the exact frame offset between a finished HD video and its reference (no audio required), with `±1 F` fine-tuning and a live Magenta/Green overlay view.
- **Smart Hybrid & Tight Localized Native-Alpha / Cutout Edge Mitigation (`v1.21–v1.22`, `--alpha-edge`):** strictly for native-alpha (`.mov` ProRes 4444 / alpha `.webm`) and cutout coach targets (e.g. black-background `CoAlpha` `.mp4`), scans the strict `1 px` outer border at `640×360` with solid-core alpha gating (`α > 215` — completely immune to translucent outer glow halos!), letting you choose live (without re-tracking!) between:
  - **Smart Hybrid (`hybrid` — Recommended):** uses **Auto-Zoom Cover** *only* on genuine side entries/exits (`Left`/`Right` full-body contact capped at `<= 42% W` so extreme corner fly-ins stay aligned) and sustained half-body/leg zooms (`Bottom`, measured physically against the stabilized floor line via `cut_above_floor >= 8%` of full-body height so 1-pixel shoe grazes, flared hems, and raised hands never trigger abrupt zooms!), while applying tight, seam-free, laterally-localized **Dynamic Edge Feather** (`14–42 px`, `0%` alpha dead-zone at the cut border, masking only the touched lateral segment so neighboring limbs stay crisp) to minor brushes and residual clipped edges.
  - **Option 1 — Dynamic Edge Feather (`feather`):** softens all exposed cut borders via keyframed language-independent `ADBE Linear Wipe` effects inserted before `Corner Pin` / `Transform` in `.jsx` and matching tight localized alpha/BGR ramps in video rendering (preserving native ProRes 4444 `yuva444p10le` alpha when rendering `.mov`).
  - **Option 2 — Full Auto-Zoom Cover (`cover`):** reframes every clipped border flush off-canvas via an isotropic cut-respecting post-transform (`H_out = C @ H`, works natively in `.txt`, `.jsx`, and render).
- **Mid-Song Sync-Slip Recovery, Silhouette Intros & Narrow-Coach 3D Stability (`v1.22`):** automatically detects and backfills mid-song editorial frame slips (e.g. `±1–6 F` cadence shifts mid-video) via a rolling reference buffer, locks heavily defocused/silhouette intros (`_try_silhouette_intro_hd`) and tiny distant inverted intros/outros (`min_area_ratio=0.004`, height-based `similarity` lock), prioritizes Global SIFT before partial-occlusion fallbacks on hard cuts, and suppresses narrow-coach projective lever-arm jitter (`g_step_reg` + `g_direct` on high-`σ_g` maps).
- **Automatic Precision Mode & Edge-ZNCC Verification (`v1.19`):** automatically detects abrupt zooms, jumps, color shifts, shadows, or confidence dips in real time and engages a multi-seed full-DOF precision pass in both `Y` and `RGB` arbitrated by full-mask Color-Gradient Edge-ZNCC (blocking `dark_halo` / `partial_occ` / IRLS hijacks and preserving sharp zoom knees during smoothing).
- **Zero-Preset Full-Auto Workflow (`v1.18`):** drop **2 videos** (Target + Reference — packed thumbnail, RAW, black/chroma, or `.mov` alpha + static `.webm`) for pixel-perfect auto-calibrated 2D/3D, or drop **1 video** alone for automatic No-RAW (AI Pose + Glow + Native Alpha). One **Reset Auto** button restores full automatic defaults at any time.
- **Automatic Reference Mask, Inverted Alpha & Live Preview (`v1.17`):** automatically detects packed `2/3+1/3`, native `.mov` alpha, chroma green/cyan, or black-background references (plus automatic **inverted-mask stabilization** when stabilizing an alpha `.mov` cutout onto a static full-scene `.webm`), reports NVIDIA NVENC vs. PyTorch CUDA status clearly, and supports switching all 6 preview modes and Reference Opacity **live during processing**.
- **Robust Against Heavy VFX & Hard Transitions:**
  - **Glitch & chromatic-aberration-proof auto-classification (`v1.16`):** excludes transient RGB-split/horizontal-scanline glitches and IRLS dips from `stabilize_auto` camera-model selection so pure 2D maps are never promoted to fake Affine/3D shear.
  - **Opaque partial occlusions (`v1.15`):** anchored GN-IC aligner using masked local patch ZNCC (`O(HW)` box filter) to lock through opening/closing curtains, doors, irises, wipes, and pop-ins.
  - **Extreme intros & outros (`v1.14`):** handles ultra-low edge visibility (down to a few dozen coach pixels) and very dark coaches wrapped in additive smoke/halo bloom.
  - **Foreground VFX & shadows (`v1.11`):** Tukey biweight IRLS refinement and native-DOF sequential re-refinement to reject flames, neon ribbons, dust, and partial shadows.
  - **Short 3D/rotation segments & distant fly-ins (`v1.13`):** detects brief sustained rolls/3D motion (`<1%` of runtime), partial border entries/exits, and extreme zoom fly-ins (`<=16x`).
- **No-RAW Stabilization (`stabilize_2d_noraw`, `v1.12`):** combines **YOLOv8-Pose** multi-coach tracking and radial *glow* FWHM thickness measurement with native alpha reading (`ProRes 4444`, `VP9 yuva420p`, `RGBA/BGRA`), floor/hip anchoring, silhouette cut reconciliation, and FPS resampling (`--fps 25`).
- **Desktop Mini-Editor (`PySide6`):** dark-themed preview canvas with 6 live view modes, scrubbable timeline, interactive confidence graph, `[In-Out]` range repair/interpolation, AE `.txt` importer/cleaner, one-click `Reset Auto`, and batch task queue.
- **Ready for After Effects & Video Rendering:**
  - Clipboard / `.txt` export: **English (`AE 8.0 — Corner Pin`)** by default and **Spanish (`AE 9.0 — Posicionar bordes`)** selectable via GUI or `--lang es`, plus negative X scale support for mirrored RAW footage.
  - `.jsx` ExtendScript export using internal `matchNames` (100% language-independent in After Effects).
  - Video rendering to `.mp4` (`h264_nvenc` / CPU), `.webm` (VP9 / `yuva420p` alpha), and `.mov` (ProRes / ProRes 4444 `yuva444p10le` native alpha) via FFmpeg.

---

## Requirements & Installation (Windows)

- **Python 3.10+** (launched with `py` on Windows).
- **Core dependencies:** `PySide6`, `opencv-python`, `numpy`, `scipy`.

### Quick Install

Double-click `install_dependencies.bat` or run manually from PowerShell / CMD:

```powershell
py -m pip install -r requirements.txt
```

### Optional Dependencies (Recommended)

- **NVIDIA GPU (CUDA) + No-RAW Mode (AI Pose):**
  ```powershell
  py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
  py -m pip install ultralytics
  ```
  > *Note:* `yolov8n-pose.pt` is not bundled in this repository; `ultralytics` downloads it automatically the first time `stabilize_2d_noraw` is used.
- **FFmpeg on `PATH`:** required for hardware-accelerated **NVENC** rendering (`.mp4`), `.webm` VP9, `.mov` ProRes, native `.mov` alpha-channel decoding, and recovery of WebM containers with damaged headers.

---

## Usage

### Graphical Interface (GUI)

```powershell
py main.py
```

Drag and drop 1 video (Auto No-RAW) or 2 videos (Target + Reference), then click **Stabilize / Process** — everything is detected and calibrated automatically.

### Command-Line Interface (CLI)

**Auto-stabilize with reference and render via NVENC:**

```powershell
py main.py --target "video.hd.webm" --ref "video.thumbnail.webm" --render --name MyMap_stabilized
```

**No-RAW stabilization (automatic when `--ref` is omitted; deduplicating 30 fps to 25 fps):**

```powershell
py main.py --target "coach_alpha.mov" --fps 25 --render
```

**Export keyframes for Spanish After Effects (9.0):**

```powershell
py main.py --target "video.hd.webm" --ref "video.thumbnail.webm" --lang es
```

**Main CLI Options:**

| Flag | Description | Values / Default |
| :--- | :--- | :--- |
| `--target` | Finished HD target video (`.webm`, `.mp4`, `.mov`) | Required |
| `--ref` | Packed thumbnail or RAW reference video | Required except `stabilize_2d_noraw` |
| `--mode` | Tracking / stabilization engine | `stabilize_auto` *(default)*, `stabilize_3d`, `stabilize_affine`, `stabilize_2d_ref`, `copy_2d`, `stabilize_2d_noraw` |
| `--mask` | Reference mask format | `auto`, `packed_2_3`, `auto_black`, `chroma_green`, `chroma_cyan`, `external_alpha`, `mov_alpha` |
| `--smooth` | Smoothing preset | `auto` *(default)*, `off`, `soft`, `balanced`, `strong`, `ultra` |
| `--alpha-edge` | Clipped-border fix for alpha/cutout targets | `off` *(default)*, `hybrid` *(Smart Cover + Feather)*, `feather` *(Option 1)*, `cover` *(Option 2)* |
| `--offset-frames` | Manual frame offset (`+` = target ahead) | Auto-sync when omitted |
| `--conf` | Manual confidence threshold | Auto-calibrated when omitted |
| `--fps` | Output FPS (`0` = native; e.g. `25` to deduplicate 30 fps `.mov`) | `0` |
| `--noraw-anchor` | Anchor mode for no-RAW stabilization | `floor` *(default)*, `hip` |
| `--noraw-scale` | Scale estimation for no-RAW mode | `hybrid` *(default)*, `bones`, `glow` |
| `--lang` | After Effects `.txt` export language | `en` *(default)*, `es` |
| `--render` | Also render the output video | Off |
| `--ext` | Output video container | `mp4` *(default)*, `webm`, `mov` |
| `--out-dir` / `--name` | Output directory and base filename | `./output` |

Run `py main.py --help` to see all options (`--flip-h`, `--flip-v`, `--clahe`, `--gray`, `--no-repair`, `--no-cuts`, `--no-nvenc`, `--render-mode`, etc.).

---

## Project Structure

```text
CoachStabilizerSuite/
├── main.py                      # GUI and CLI entry point
├── requirements.txt             # Python dependencies
├── install_dependencies.bat     # Quick Windows installer
├── CHANGELOG.md                 # Quick guide and full version history
├── core/
│   ├── ae_export.py             # After Effects export (.txt EN 8.0 / ES 9.0 and .jsx)
│   ├── alpha_edges.py           # Native-alpha .mov clipped-border mitigation (Feather / Cover)
│   ├── auto_tune.py             # Auto-calibration for camera model, threshold & smoothing
│   ├── engines.py               # Mode orchestration and FFmpeg/NVENC rendering
│   ├── filters.py               # Adaptive smoothing, cut detection & post-processing
│   ├── glow.py                  # Radial FWHM glow measurement (JD Next)
│   ├── hardware.py              # CPU, CUDA, and NVENC detection
│   ├── noraw.py                 # No-RAW engine (YOLOv8-Pose, native alpha, cut align)
│   ├── precise.py               # GN-IC aligners (IRLS, dark/halo, low-vis, partial occ)
│   ├── sync.py                  # Automatic visual sync engine
│   └── video_io.py              # Video I/O, masks, and packed WebM decoding
├── ui/
│   ├── main_window.py           # PySide6 main window
│   ├── preview_widget.py        # Preview widget with blend / diff modes
│   ├── timeline_widget.py       # Timeline scrubber and confidence graph
│   ├── theme.py                 # Dark stylesheet theme
│   └── workers.py               # Background worker threads and task queue
└── docs/                        # Technical architecture and format specs
```

---

## Version History & Documentation

- **Full Changelog (`v1.2` → `v1.21`):** see [`CHANGELOG.md`](CHANGELOG.md).
- **Technical Documentation (`docs/`):**
  - [`docs/README.md`](docs/README.md) — Documentation index
  - [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Module architecture and data flow
  - [`docs/AFTER_EFFECTS_SPEC.md`](docs/AFTER_EFFECTS_SPEC.md) — After Effects EN 8.0 / ES 9.0 & `.jsx` specs
  - [`docs/VIDEO_FORMATS_AND_MASKS.md`](docs/VIDEO_FORMATS_AND_MASKS.md) — Packed `640x540` `.webm`, `.mov` alpha & masks
  - [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md) — Project background and workflow context
  - [`docs/KNOWN_ISSUES_AND_ROADMAP.md`](docs/KNOWN_ISSUES_AND_ROADMAP.md) — Known issues and roadmap
