# Changelog — Coach Stabilizer Suite

Complete release history for **Coach Stabilizer Suite** (mini-editor 2D / 3D / AI Pose). For installation and CLI/GUI usage, see [`README.md`](README.md).

---

## v1.17 — Automatic Mask Detection, Inverted Alpha `.mov` Stabilization & Live Preview Modes
- **Automatic Reference Mask Detection (`core/video_io.py`, `core/presets.py`, `core/engines.py`, `ui/main_window.py`, `main.py`):** added `auto` (`Auto-detect (Recommended)`) as the default mask mode across the GUI, CLI, and presets. `detect_reference_mask_mode` inspects packed `2/3+1/3` geometry, native alpha streams (`ProRes 4444` / `VP9 yuva`), and sampled border pixels (`chroma_green`, `chroma_cyan`, `auto_black`), resetting stale mismatched manual selections when loading a new reference and fixing 2-file drag-and-drop assignment via `looks_like_reference_video`.
- **Automatic Inverted-Mask Stabilization (`core/engines.py`, `core/sync.py`, `core/precise.py`):** when the Target video is a cutout/alpha coach (e.g. `ProRes 4444` `COACH_ALPHA.mov`) and the Reference is a static full-scene video (e.g. `.webm`), `run_job` and `detect_video_offset` automatically track using the Target's native alpha mask (premultiplied cleanly over black with work-resolution scaling in `FFmpegAlphaReader`) and invert the resulting 2D/3D transform (`_invert_track_result_to_target`, exact across mixed resolutions such as `720p -> 1080p`) back onto the Target timeline.
- **Honest Hardware & GPU/NVENC Status (`core/hardware.py`, `ui/main_window.py`):** displays the detected NVIDIA GPU model even when PyTorch is CPU-only (`NVENC active on GPU` vs. `PyTorch CUDA unavailable`), with explanatory tooltips clarifying that GN-IC tracking runs on multi-threaded CPU while video export uses NVENC hardware encoding.
- **Interactive Live View Modes During Processing (`core/precise.py`, `core/engines.py`, `ui/main_window.py`):** `preview_cb` now emits a structured frame payload (`estab`, `raw_t`, `ref`, `mask`) so all 6 preview modes (*Stabilized Result*, *Blend with Reference / RAW*, *Difference ×2*, *Alignment check Magenta/Green*, *Raw sync*, *Mask check*) and the *Ref Opacity* slider remain live and switchable immediately while tracking is running.
- **Sync & Recolored-RAW Hardening (`core/sync.py`, `core/precise.py`):** improved anchor collection (minimum mask area `>= 0.6%` of frame, `>= 1s` spacing, automatic mid-song retry, richest-keypoint probing, Phase-2 Edge-SIFT re-scoring, and unimodal `±2F` fast-path peak check for empty intros and previs references); guarded `_try_partial_occ_hd` and `_try_dark_halo_hd` (`len(good_ccs) >= 15` and baseline `>= 0.78`) to prevent scale blow-ups on heavily recolored/ungraded RAW references (e.g. *Talk ALT*).

## v1.16 — Glitch & Chromatic-Aberration-Proof Auto Model Classification
- Prioritized clean frames in `PeakProbeCollector` (`core/auto_tune.py`, `core/precise.py`): skips specialized fallback aligners (`occ_locked`, `dh_locked`, `lv_locked`) and ranks clean frames ahead of IRLS-rescued confidence dips (`best_cc < run_med_cc - max(0.015, 8 * σ)`) so isolated VFX/glitch spikes with large fake shear/perspective never displace genuine clean camera peaks.
- Added warp-, tint-, and `R↔B`-swap-invariant chromatic-aberration / RGB-split rejection (`_is_chromatic_split`) and minimum edge-integrity guard (`max(ez_color, ez_y) >= 0.48`) inside `verify_motion_model_probes` (`core/auto_tune.py`): drops horizontal RGB-split and severe non-rigid scanline-slice glitches while keeping dark scenes, single-channel spotlights, and recolored thumbnails intact. When all candidate peak probes are rejected as glitches (`all_glitch=True`), `classify_and_simplify_result` applies strict Stage-1 fallback SNR gates (`45 / 45 / 35`) and logs the skipped count in `core/engines.py`.
- Tightened Stage-1 classification mask (`hi_cls`) in `classify_and_simplify_result` (`core/filters.py`) on ultra-clean maps (`median conf >= 0.95` when `>= 90%` of valid frames stay within `max(0.015, 10 * σ)` of the median), preventing ~1% glitch bursts (e.g. *Radical ALT* intro/bridge/outro VHS splits) from skewing `p99` into false `Affine` / `3D` classification while preserving real `Affine` (*FriendInMe*), short `Similarity` (*ChasmonauteKids*, *BadAssPrincessKids*, *Bailar*), and all `3D` maps unchanged.

## v1.15 — Opaque Partial Occlusions (Curtains, Doors, Irises, Wipes & Pop-ins)
- Added anchored GN-IC aligner for in-frame partial occlusions (`gn_ic_align_partial_occ` and `_try_partial_occ_hd`): discovers spatially coherent visible components (`>= 35 px`) using masked local patch ZNCC (`_masked_local_zncc`, `O(HW)` with `cv2.boxFilter`, invariant to occluder color/brightness and lighting tints), then refines in 2 fixed-mask rounds with channel-weighted affine normalization (`wcc_c²`), Tukey biweight IRLS, and Levenberg-Marquardt damping.
- Automatic DOF switching: `3-DOF (dx, dy, ds)` when visible fraction `occ >= 16%` with sufficient spatial leverage, and `2-DOF (dx, dy)` in narrow slits (`2%..16%`), extrapolating a pure isotropic step (`_extrapolate_iso_step`) to preserve 3D perspective/skew/rotation without drift.
- Strict anti-hallucination validation (`med_lc`, `std_hd >= 6.0`, `wcc >= 0.78..0.86`, max deviation `14/20 px`): locks from the very first frame of an opening curtain (e.g. *AlwaysLookOn* `f=0..5002` at 100%, even with 94% occluded at `f=0`) while rejecting closed curtains, noise, and empty backgrounds. Integrated into `run_gn_homography` (backward for openings, forward from clean anchor `>= 0.84` for closings/pillars) and `refine_sequence_with_motion`.

## v1.14 — Pixel-Perfect Intros & Outros (Ultra-Low Edge Visibility & Dark Coaches with Halo/Smoke)
- Added ultra-low-visibility GN-IC aligner (`gn_ic_align_low_vis`, `vis < 0.55`, down to ~30 reference pixels): locks border entries and exits from the first solid pixels (e.g. *BoyWithLuv* `f=55` at 0.33% visible / 68 px of hats, adaptive 3-DOF scaling when `nv >= 500`, clean release once the coach exits). Uses a `raw_cc` threshold relative to the nearby plateau in `smooth_homography_local` and `fixed_back` for ungraded thumbnails without affecting clean maps.
- Added dark/halo GN-IC aligner (`gn_ic_align_dark_halo`): eroded distance-weighted core mask, iter-0 rejection of saturated additive bloom/smoke (`max(B,G,R)`), channel-weighted affine normalization (`wcc_c²`, down to ~1.5% 8-bit contrast), and Tukey biweight IRLS with quantile-bounded scale and heavy-smoke tier (`inl >= 0.44`, `min_spread >= 0.60`). Integrated into `run_gn_homography` (forward & backward), `refine_sequence_with_motion`, and `refine_borderline_with_motion`.
- Protected dark/halo spans (`dim_kept_2d`, `>= 6 F` continuous and smooth) and partial border spans in `apply_postprocess` for `transform_2d` (avoids freezing valid dark shots such as the intro and outro of *NaughtyGirl*).

## v1.13 — Short 3D/Rotation Spans (`<1%`), Partial Borders, Distant Fly-Ins (`<=16x`) & Outro SIFT Control
- Detection of short sustained segments (`<1%` of song length, e.g. a 27 F outro rotation of `-3.5°` to `-4.9°` in *ChasmonauteKids* above `p99`): `PeakProbeCollector` uses fixed bins `frame_idx // min_gap` (`min_gap=12`, 3 rotation peaks, preventing caterpillar drift on monotonic ramps); `interior_probes` distinguishes clean border exits from occlusions (`raw_cc >= thr` within `±5 F`, `vis >= 0.70` within `±2 F`); `classify_and_simplify_result` checks sustained maxima across `>= 6` contiguous frames validated by real Edge-ZNCC (`d_sim_pos_2nd >= 0.004`).
- Recovery of clean partial border entries/exits (`0.22 <= vis < 0.55`): removes the double penalty `conf = cc * (vis/0.55)` in `smooth_homography_local` (step measured in reference space `dp_hd * min(1, sc)`) and backward chaining in `run_gn_homography` when visible ZNCC `>= 0.95` (e.g. *BubblesKids* `f=0..10`: `0.095 -> 0.977`, *ChasmonauteKids* `f=3064`: `0.288 -> 0.987`, *BossWitch* `f=65..66`), plus velocity-extrapolated seeding in `refine_borderline_with_motion` (*ChasmonauteKids* `f=3063`: `6.23 -> 0.16 px`).
- Backward recovery of extreme distant entries (`sc = 2.4x..16x`, coach `>= 34 px`, e.g. space fly-in in *ChasmonauteKids* `f=306..322` previously capped at area ratio `20x = 4.47x`): linearly extrapolates `1/s` and HD center in `pos_scale` with `max_area_ratio=260` and fine `sigma`.
- Isolated 1-frame impulse despike on perspective vector `g` before `_savgol_adaptive_1d` (removes single-frame spikes like *BubblesKids* `f=25` `19.9 px` while keeping real 12.5 Hz camera shakes).
- SIFT throttling in empty intros/outros with moving lights or lasers (`sift_fail_streak >= 6`): prevents `bright_changed` from triggering SIFT every 1–2 frames, keeping an 8 F cadence (~2.3x faster on animated empty outros; backward pass recovers re-entries).

## v1.12 — No-RAW Native Alpha, Multi-Coach Pose, FPS Deduplication & Silhouette Cuts
- Added `core/noraw.py` and improved native alpha support in `core/video_io.py`:
  - Automatic real alpha-channel detection via `ffprobe` (`has_alpha_channel`: ProRes 4444 12-bit `yuva444p12le`, VP9 `yuva420p`, RGBA/BGRA) and `FFmpegAlphaReader` with analysis downscaling (`960x540`), optional cadence resampling (`--fps 25` to deduplicate mis-rendered 30 fps `.mov` files with 5:6 pulldown), threaded reading, and automatic empty-tail trimming (stops after `>= 3 s` of continuous empty alpha).
  - Clean alpha premultiplication (`composite_alpha_bgr`) over neutral/black backgrounds in both AI Pose and `render_result_video`, eliminating RGB garbage inside transparent straight-alpha pixels.
  - Multi-coach pose tracking (`max_det=6`) using tight alpha bounding-box crops (`+24%` margin) for sharp limb detection even in very distant shots (e.g. `234 px` tall at 1080p).
  - Foreshortening-resistant multi-bone calibration (12 COCO-17 segments, 3 passes, weighted upper quantile `q=0.72` with outlier rejection) and extended scale range `30%..420%`.
  - Automatic JD Next glow validation vs. bones (`validate_glow_vs_bones`): drops glow in hybrid mode when constant, inverted, noisy, or sub-linear (`corr < 0.82` or `slope < 0.75`).
  - Hard-cut detection via alpha `sqrt(area)` jumps (`|dlog| > 0.12`), 2D silhouette alignment across adjacent cut frames (`align_cut_silhouette_2d`), and local C1 cosine-taper reconciliation (~0% jump with zero global drift) + complementary `bones + sqrt(area)` filtering.
  - Exact floor anchoring from planted foot soles (`max` of 99.4th percentile per connected component), 1D morphological closing to bridge brief simultaneous jumps, and knee/hip floor prediction when the bottom edge is cropped.

## v1.11 — Robust Tukey IRLS Against VFX/Shadows & Native-DOF Re-Refinement
- Integrated robust IRLS polishing (`gn_ic_align_robust` with Tukey biweight and weighted affine normalization) in `core/precise.py` whenever `0.38 <= cc < 0.985` (zero cost on clean `>= 0.985` and fully occluded `< 0.38` frames): rejects foreground effects (flames, neon ribbons, dust, smoke, light rings), partial shadows, and thumbnail edge halos that bias L2 regression. Includes minimum contrast guards, inlier fraction (`>= 48%`), weighted spatial spread for `>= 6 DOF` (`std_w >= 0.58 * std` to avoid extrapolating perspective under unilateral opaque waves/curtains), and `H_alt` seed comparison against the previous clean prediction.
- Fast sequential re-refinement in native DOF (`refine_sequence_with_motion`): when `stabilize_auto` simplifies `homography` down to `pos_scale`, `similarity`, or `affine` and discarded DOFs accumulated `>= 8 px` of corner distortion (e.g. smooth capes or shadows in *NaughtyGirl*), re-solves the sequence in the compact model with IRLS and stable channel selection instead of inheriting algebraic projection error. On clean maps with few IRLS-rescued frames (`< 180 F`, e.g. vinyl/iris outro in *Georgia*), `refine_borderline_with_motion` refits them in memory (`< 0.5 s`) propagating from clean edges.

## v1.10 — Anti-Projective Drift on Smooth Solos & Real Verification vs. 2D
- Added cumulative projective-drift protection in `core/precise.py`: when `cc` falls below `run_med_cc - 0.02` with high perspective (`|g| > 2e-4`) or an area jump (`> 8%`), disables `steady_high` to allow a `pos_scale` reset, and pauses velocity extrapolation when `|Δg| > 0.8e-4` while ZNCC drops (eliminates false scale blow-ups such as `94% -> 194%` on smooth glossy capes, e.g. *NaughtyGirl* `f=387/645/4231`).
- Added Edge-ZNCC verification directly against `pos_scale` in `core/filters.py` and `core/auto_tune.py`: `homography` must also beat `pos_scale` (`d_hom_pos_2nd >= 0.0015`, and `affine` `d_aff_pos_2nd >= 0.0012`), preventing fake perspective+skew cancellations from misclassifying pure 2D maps as 3D.

## v1.9 — Damaged WebM Containers, Fast Empty Intros & Robust 2D/Similarity Classifier
- Automatic recovery for WebM/MKV files with damaged duration headers or broken Cues indices (`frame_count <= 0` or overflow, e.g. *BoyWithLuv*): `probe_video` counts actual packets via `ffprobe` (cached) and `_VideoCaptureCache` advances sequentially without calling `cap.set` when seeking is broken (fixes fast sync and GUI scrubbing).
- Smart pre-lock SIFT cadence (`H_prev is None`): on long empty stage/curtain intros (*Bailar*, *BoyWithLuv*, *Buttons*, *AlwaysLookOn*), spaces SIFT every 8 F and reserves 1920 px / Edge-SIFT 1280 px / template fallback for deep passes, with a 450 F rolling cache so backward recovery fills in entry frames.
- `PeakProbeCollector` with dynamic threshold (`run_med_cc - 0.08`) and stale-fade purging, plus `±5 F` border exclusion in `classify_and_simplify_result` and `p95` single-peak check: prevents one semi-occluded curtain frame (*Buttons* `f=422`) from classifying a pure 2D map as 3D while ensuring `Similarity` maps (*Bailar* `±1.01°`) measure true `Δrot` gain on real peaks.
- Skips 3-stage `pos_scale` reset relative to `run_med_cc` on steady ungraded thumbnails (`cc ~ 0.85–0.90`, e.g. *BoyWithLuv* `12.9 -> 18.4 fps`, *AlwaysLookOn* `9.3 -> 18.1 fps`).

## v1.8 — Corrupt/Static Thumbnail Alpha, Safe Pivots & Fast UV Paths
- Critical fix in `_prepare_smooth_pivots` (`core/filters.py`): interpolates pivots across invalid/low-confidence frames before decomposing and smoothing, preventing `>100–190 px` jumps and false cuts when a thumbnail alpha glitch shifts the coach centroid (e.g. *TillTheWorldEnds* `f=2551..2558` and `f=3600..3608`).
- Automatic salt-and-pepper noise cleanup on `packed_2_3` alpha (`medianBlur` only when `15 <= median(alpha) <= 215`, zero cost on clean frames) and instant discard of corrupt full-white alpha flashes (`> 85%` of frame), keeping the last valid pivot.
- ~26–32% full-tracking speedup (*LeanOn* `7.2 -> 9.1 fps`, *TillTheWorldEnds* `34.9 -> 46.2 fps`): `skip_coarse` on RGB fast path (with coarse fallback on drop), skipping 3-stage `pos_scale` resets during stable segments (`cc >= 0.92`), fast `Y` threshold `0.985`, and spotlight check before `Sobel`/Jacobians.
- `[recolored ref->Y]` tag evaluated on historical median `Y - RGB` and only when `med_c < 0.95` (avoids false notices on dark fades/dissolves).

## v1.7 — Individual Spotlights & Moving Translucent Shadows
- Per-coach / per-connected-component normalized GN-IC (`gn_ic_align_per_component`): automatically engages when `cc < 0.90` and `>= 2` dancers have uneven brightness (e.g. a single-coach spotlight while others stay in shadow in *10000Lucht*), preserving full 3D lever arm and sub-pixel precision (`~0.01–0.05 px`).
- Protection for long (`>= 12 F`) well-tracked translucent shadow spans: keeps real pan/zoom (with extra corner smoothing) when steady and smoothly joined to lit shots instead of freezing them, while still repairing blackouts, flashes, and lost silhouettes.
- SIFT change checks restricted to the projected coach ROI (rather than the entire moving background), speeding up dark intros with bright animated backgrounds ~3x.
- Faster sync with per-coach ZNCC, outer neighbor verification at `diff_f ± 1`, and SIFT inlier dominance (~15x faster on spotlight intros).

## v1.6 — Ungraded / Recolored Thumbnails & Distant Zoom
- 640 px sync tolerant to recoloring and `R<->B` channel swaps: scores with `max(Y, RGB)`, uses Edge-SIFT fallback (color gradient magnitude), and multi-scale edge search at 240 px when SIFT lacks matches.
- Bidirectional `Y` vs. `RGB` selection with hysteresis: picks `Y` on clean maps (`>= 0.990`) and recolored thumbnails where `Y` clearly outperforms `RGB` (e.g. *Malibu* JD2022), and `RGB` on color-tinted lighting maps (e.g. *Don't Start Now*).
- Adaptive SIFT threshold/cache driven by rolling median ZNCC, Edge-SIFT fallback, multi-scale first-frame lock, and chainable backward recovery for distant intros.
- Scale-adaptive Gaussian pre-filter `blur_sigma` (avoids over-blurring distant dancers at ~40% size).

## v1.5 — Full Auto-Calibration
- Everything auto-calibrates per map (`core/auto_tune.py`):
  - Camera model (`Pure 2D Pos+Scale` / `Similarity` / `Affine` / `3D`) immune to lever-arm noise on small coaches: filters parameters per shot, measures real SNR, and directly verifies Edge-ZNCC gain on up to 10 peak frames cached in RAM (no video re-read).
  - Pivot-centered orthogonal projection when simplifying to 2D (~2x lower scale variance on small solos) + fine transition/fade re-fit.
  - Adaptive confidence threshold (`auto_conf`, enabled by default): flags dark/neon silhouettes, fade-outs, and empty frames without false positives on tinted maps.
  - `auto` smoothing (default): derives per-channel Savitzky-Golay windows from true white noise (3rd-derivative MAD at fixed pivot, FPS-scaled) and activates adaptive mode on ultra-clean 3D maps to preserve fast 12.5 Hz camera shakes.
  - Faster and more resilient: coarse `pos_scale` restart on sharp zoom jumps (`-15%/frame`), coarse `Y` retry before falling back to `RGB`, smart SIFT pause on black frames, and 2-phase fast sync with automatic retry on dark intros.

## v1.4 (and v1.3 / v1.2)
- Default `stabilize_auto` mode: tracks with GN-IC and classifies into Pure 2D (4-decimal Position + Scale), Similarity (with rotation), Affine, or Full 3D (Corner Pin).
- Adaptive `Y` / `RGB` channel selection (`YUV 4:2:0`): uses full-resolution luminance `Y` when `ZNCC >= 0.990` (avoids 4:2:0 chroma bias, ~3x faster) and switches to per-channel RGB ZNCC under tinted lighting or color-matrix shifts.
- Gradient-stratified sampling, `float32` Jacobians, and adaptive coarse-pass skipping: ~4–6x faster on quartets/large masks at sub-0.01 px accuracy.
- Noise-adaptive Savitzky-Golay smoothing in local coach-centered polar parameters: removes jitter while keeping crisp ease-in-out transitions, cuts, and off-frame exits intact.
- Fast ZNCC-verified auto-sync (~1.6–4.5 s fast path), 1-click workflow, drag-and-drop, `Save All`, threaded video rendering, video scrubbing cache, and `Space`, `←/→`, `I/O` shortcuts.
- JD Next No-RAW mode via radial Glow FWHM thickness and Hybrid (`Bones + Glow`).
- Mirrored RAW flip (`H`/`V`) + automatic negative X scale for After Effects.

---

## Developer Documentation
See the [`docs/`](docs/README.md) directory (starting with [`docs/README.md`](docs/README.md) and [`docs/PROJECT_CONTEXT.md`](docs/PROJECT_CONTEXT.md)) for architecture details, After Effects English 8.0 / Spanish 9.0 clipboard specifications, video/mask formats, and roadmap notes.
