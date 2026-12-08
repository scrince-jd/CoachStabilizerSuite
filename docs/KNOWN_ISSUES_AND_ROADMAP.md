# Real-World Test Findings, Limitations, and Roadmap

## 1. Confirmed Findings from Real-World Testing

### A. Why 3D Output Felt *Shaky*
In testing on a 5312-frame map (`Corr: 0.99–1.00`), the visual output looked jittery due to three combined factors:
1. **`Median: 3` without `Savitzky-Golay`:** a 3-frame median tends to repeat identical values for 2–3 consecutive frames, creating noticeable micro-steps at 25 fps.
   - *Fix applied:* recommend `Median: Off` + `Savitzky-Golay: 7–11` with `Anti-cuts` enabled.
2. **Corner leverage in 3D Corner Pin (`Posicionar bordes`):** when estimating an 8-DOF homography over the coach's central silhouette, a ~0.5 px tilt variation gets amplified at the 4 corners of `1920x1080`, causing the frame to "breathe".
   - *Fix applied in v1.2:* added the **`Stabilize Affine (Anti-shaky)`** mode (6 degrees of freedom, no projective perspective).
3. **Low-confidence frames during flashes / intro / outro:** the tested map had isolated spans with sharp jumps (e.g., frames `2553–2558`, `3603–3608`, and the final exit `5196+`). Smoothing before repairing those spans causes spikes to bleed into neighboring frames.
   - *Recommended workflow:* `Restore` → `Repair bad frames` (or `Interpolate [In-Out]`) → `Apply smoothing` (with `Anti-cuts`).

### B. RAW-less Stabilization in JD Next (Glow / Outline)
- **Core advantage of glow:** when the glow is baked onto the coach layer prior to camera movement, its radial thickness scales proportionally with zoom and **does not change when the coach crouches**, unlike body height.
- **Inherent limitations:**
  - Glow only provides **scale (zoom)** information; it cannot distinguish between the coach walking sideways and the camera panning, nor can it estimate 3D skew. Therefore, X/Y position relies on the skeleton (floor or hip anchor).
  - If the glow pulses to the beat (varying brightness), a fixed threshold fails; `core/glow.py` addresses this with **FWHM** (full width at half maximum relative to the local peak), validated against 40% brightness drops with `< 0.25 px` variance in synthetic tests.
  - On extreme zoom-outs, video compression can shrink the glow to a blurry 1–3 px; **Hybrid (Bones + Glow)** mode mitigates this via confidence weighting.
  - **Pending calibration on real JD Next footage:** `core/glow.py` was validated on synthetic test videos (no real JD Next clip was on hand when v1.2 was built). It should be tested on real JD Next maps to tune `min_contrast`, `max_r`, or the energy map (`val`/`sat`/glow color) based on real results.

---

## 2. Recommended Ideas and Improvements for Future Versions (v1.3+)

1. **Visual JD Next Glow Calibration:**
   - Add a `"glow_debug"` preview mode in `ui/main_window.py` that overlays the body band and accepted FWHM rays/samples on the coach so the user can see exactly what the glow detector is measuring.
   - Allow picking a **target glow color** (eyedropper or HSV selector) to isolate a specific glow hue against bright backgrounds.
2. **True 3D / Affine Acceleration and Preview Performance:**
   - `ECC` and `SIFT` currently run on CPU (~6 fps on 1080p at 50% scale). This can be parallelized across chunks/shots with `ProcessPoolExecutor`, or the `ECC` stage can be accelerated with PyTorch CUDA (Gauss-Newton/Adam optimizer over `grid_sample` on GPU) to exceed 30–60 fps on NVIDIA GPUs.
   - Keep an open `cv2.VideoCapture` cache for mini-editor scrubbing instead of opening and closing the file on every `read_frame_at` call, making playback and timeline dragging near-instant even on `.webm`.
3. **Direct Alpha-Channel Video Export (`.mov` ProRes 4444 / WebM VP9 Alpha):**
   - `VideoExporter` currently renders in `bgr24` without alpha. Adding `bgra` support + `prores_ks -profile:v 4444 -pix_fmt yuva444p10le` would allow exporting the tracked/stabilized RAW with native transparency directly for Vegas Pro or AE.
4. **Background / Floor Tracking for RAW-less Maps (Mocha-Lite Style):**
   - In RAW-less maps where the stage shares the camera with the coach, masking out the coach using YOLO-Seg/Pose and running optical flow / homography on the **background (floor)** would cancel pans, zooms, and even 3D perspective while preserving 100% of the dancer's real choreography movement.
5. **Keyboard Shortcuts and Fine Keyframe Editing in the Mini-Editor:**
   - NLE-style shortcuts: `Space` (Play/Pause), `←`/`→` (±1 frame), `I`/`O` (Mark In/Out), `Ctrl+Z` (Undo keyframe edit), plus a compact numeric inspector to edit or delete individual keyframes on the graph.
6. **Automatic Environment Check / Setup Helper:**
   - Detect in `main.py` whether an NVIDIA GPU is present via `nvidia-smi` without PyTorch CUDA installed, and show a quick-help dialog in the UI with the exact command to enable CUDA.
