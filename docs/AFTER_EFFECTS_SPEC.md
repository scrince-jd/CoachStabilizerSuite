# After Effects Integration Specification

The suite defaults to the **English** After Effects 8.0 clipboard format (`language="en"`, using `Corner Pin #1` / `Upper Left #2`), while **Spanish** After Effects 9.0 (`language="es"`) is fully supported via the GUI dropdown or `--lang es`.

This document captures the exact clipboard protocol details verified against the original user's **Spanish** Adobe After Effects installation (AE 2027 / Keyframe Data 9.0), alongside the English 8.0 equivalents and language-independent `.jsx` export.

## 1. Spanish Clipboard Format (AE 9.0) — Corner Pin (`Posicionar bordes`)

During real-world testing, pasting the standard English format (`Adobe After Effects 8.0 Keyframe Data` + `Corner Pin #1` + `Upper Left #2`) **was silently ignored** by Spanish After Effects.

The exact format accepted by Spanish After Effects when pasted directly onto the **layer name** is:

```text
Adobe After Effects 9.0 Keyframe Data

	Units Per Second	25
	Source Width	1920
	Source Height	1080
	Source Pixel Aspect Ratio	1
	Comp Pixel Aspect Ratio	1

Layer
Effects	Posicionar bordes #1	Borde superior izquierdo #2
	Frame	X pixels	Y pixels	
	0	0.000	0.000	
	...

Effects	Posicionar bordes #1	Borde superior derecho #3
	Frame	X pixels	Y pixels	
	0	1920.000	0.000	
	...

Effects	Posicionar bordes #1	Borde inferior izquierdo #4
	Frame	X pixels	Y pixels	
	0	0.000	1080.000	
	...

Effects	Posicionar bordes #1	Borde inferior derecho #5
	Frame	X pixels	Y pixels	
	0	1920.000	1080.000	
	...

End of Keyframe Data
```

### Critical Format Details
- **Line endings:** CRLF (`\r\n`) and real tab characters (`\t`) between columns.
- **`Layer` tag:** Must appear immediately before the first `Effects\tPosicionar bordes #1` block in Spanish AE 9.0.
- **Exact effect menu path in Spanish AE:** `Efecto > Distorsionar > Posicionar bordes` (not `"Posición de esquina"`). In English AE (`language="en"`, version `8.0`), it maps to `Effect > Distort > Corner Pin` (`Corner Pin #1`).
- **Corner order:**
  1. `Borde superior izquierdo #2` (`Upper Left #2`) → index `0` (`[0, 0]`)
  2. `Borde superior derecho #3` (`Upper Right #3`) → index `1` (`[W, 0]`)
  3. `Borde inferior izquierdo #4` (`Lower Left #4`) → index `2` (`[0, H]`)
  4. `Borde inferior derecho #5` (`Lower Right #5`) → index `3` (`[W, H]`)

---

## 2. Transform 2D Format (Position & Scale) and Negative X Scale

For `copy_2d`, `stabilize_2d_ref`, and `stabilize_2d_noraw` modes, `Transform\tScale` and `Transform\tPosition` are exported:
- Keyframe indices are generated relative to `0` (`use_relative_frames=True`) so the user only needs to position the playhead at the start frame shown by the app (e.g., frame `86` / `0:00:03:11` at `25 fps`) and press `Ctrl+V` on the layer name.
- **Horizontally mirrored RAW (`Negative X scale in AE`):**
  - When the RAW video is horizontally flipped and processed with `flip_ref_h=True`, exporting with `flip_x_scale=True` writes **`-sc`** in `X percent` and **`+sc`** in `Y percent` (e.g., `-92.000\t92.000\t100`).
  - This allows pasting directly onto the original unflipped RAW layer in AE without precomposing or adding an extra mirror effect.
  - If the user already flipped the RAW layer inside AE, they can simply uncheck `Negative X scale in AE`.

---

## 3. `.jsx` Export (Language-Independent ExtendScript)

As a language-proof alternative free of clipboard quirks, `core/ae_export.py` (`generate_ae_jsx`) generates a `.jsx` script runnable from `File > Scripts > Run Script File...` (`Archivo > Secuencias de comandos > Ejecutar archivo de secuencia de comandos...` in Spanish AE).

It uses **internal After Effects MatchNames** (independent of the UI language):
- 2D Transforms: `ADBE Transform Group` → `ADBE Anchor Point`, `ADBE Scale`, `ADBE Position`.
- 3D / Affine Corner Pin: `ADBE Effect Parade` → `ADBE Corner Pin` → `ADBE Corner Pin-0001` (UL), `0002` (UR), `0003` (LL), `0004` (LR).
- Applies all values at once via `setValuesAtTimes(times, values)` starting from `comp.time` (current playhead position) inside a single `app.beginUndoGroup(...)`.

---

## 4. `.txt` Importer (`parse_ae_txt`)

The app can reopen any previously exported `.txt` file (8.0 or 9.0, English or Spanish, 2D or Corner Pin), automatically detect negative scale, estimate a heuristic confidence curve from abrupt jumps, and allow smoothing, interpolating, and re-exporting without re-analyzing the video.
