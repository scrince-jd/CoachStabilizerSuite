# Video Formats, Masks, and Decoding Details

## 1. Just Dance Packed WebM (`packed_2_3`)

A very common format for reference videos (*thumbnails* / static extracts) is a `.webm` (VP80) file with **`640x540`** resolution (aspect ratio ~`1.185`):
- **Top 2/3 (`640x360`):** RGB image of the already-edited coach over a **solid cyan** background.
- **Bottom 1/3 (`640x180`):** Black-and-white alpha mask vertically compressed to half height.

### Handling in the Suite (`core/video_io.py` and `ui/main_window.py`)
- When loading a reference `.webm` whose aspect ratio satisfies `1.15 <= width/height <= 1.22`, the UI automatically selects the `Packed WebM (2/3 RGB + 1/3 Alpha)` mode.
- `extract_rgb_and_mask` splits by exact ratio (`round(h * 2 / 3)`), so it also works if the packed video was previously upscaled (for example, with Topaz Video).
- Applies a high threshold (`200`) and optional erosion (`erode_px=2` in 3D/sync) to strip any cyan fringe along the edge before running `ECC`/`SIFT`.

---

## 2. Topaz Video Upscaled References

When upscaling a `360p` coach with **Topaz Video**, the AI often introduces artificial micro-textures, sharpening halos, and subtle temporal flicker that do not exist in the real 1080p final video.

**Implemented mitigations:**
- Both `compute_gray` and `compute_edges` apply a `GaussianBlur(3, 3)` pre-pass.
- The 3D and Affine engines compute the transform at 50% resolution (`fine_res = 0.50`, i.e., `960x540`) by default.
- *Practical tip:* If the original `640x540` `.webm` with its packed alpha channel is available, it often stabilizes even more steadily than the Topaz version for computing the homography (and the resulting transform is still applied losslessly to the original 1080p final video).

---

## 3. Flipped RAW (Horizontal Mirror)

Many capture-session RAW recordings are mirrored horizontally relative to the final video.
- `extract_rgb_and_mask(..., flip_h=True, flip_v=False)` flips both the RGB frame and the mask immediately after extraction.
- Applied consistently across:
  - Mini-editor preview.
  - Automatic synchronizer (`core/sync.py`).
  - `copy_2d`, `stabilize_2d_ref`, `stabilize_3d`, and `stabilize_affine` engines.
  - Final video rendering (`render_result_video`).

---

## 4. Frame-Exact Seeking in VP8/VP9 (`.webm`)

In `.webm` (VP8/VP9) files, `cv2.VideoCapture.set(cv2.CAP_PROP_POS_FRAMES, n)` frequently jumps to the nearest *keyframe*, causing offsets of several frames.
- For this reason, `exact_seek_capture` in `core/video_io.py` resets to frame `0` and steps frame-by-frame using `cap.grab()` (fast, without decoding to BGR until reaching the target frame) to guarantee frame-accurate synchronization during tracking and rendering.
- In the interactive preview (`read_frame_at`), it uses `exact_seek_capture` for `frame_idx < 400` on `.webm` files and `CAP_PROP_POS_FRAMES` for longer jumps to stay responsive. *Note for Antigravity:* if fine scrubbing on `.webm` beyond frame 400 shows preview inaccuracy, consider keeping a persistent `VideoCapture` instance open or decoding forward from the preceding keyframe.

---

## 5. Other Mask Types and Video Export

- **Supported masks (`MASK_MODES`):**
  - `auto_black`: threshold on `max(B, G, R)` + morphological opening/closing.
  - `packed_2_3`: 2/3 RGB on top + 1/3 Alpha on bottom.
  - `chroma_green` / `chroma_cyan`: HSV segmentation.
  - `external_alpha`: separate black-and-white mask video file.
  - `mov_alpha`: native alpha channel reading (`bgra`) via an `FFmpegAlphaReader` subprocess.
- **Export (`VideoExporter`):**
  - Uses piped `ffmpeg` (`rawvideo bgr24`) when available: `.mp4` with `h264_nvenc` (if `use_nvenc=True`) or `libx264`, `.webm` with `libvpx-vp9`, `.mov` with `prores_ks`.
  - Automatically falls back to `cv2.VideoWriter` if `ffmpeg` is unavailable.
