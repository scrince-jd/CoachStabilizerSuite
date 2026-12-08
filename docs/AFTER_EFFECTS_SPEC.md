# Especificación de Integración con After Effects

Este documento recoge los detalles exactos verificados con la instalación en **español** de Adobe After Effects del usuario (AE 2027 / Keyframe Data 9.0).

## 1. Formato de portapapeles en Español (AE 9.0) — Corner Pin (`Posicionar bordes`)

Durante las pruebas reales, pegar el formato estándar en inglés (`Adobe After Effects 8.0 Keyframe Data` + `Corner Pin #1` + `Upper Left #2`) **era ignorado silenciosamente** por After Effects en español.

El formato exacto que After Effects en español acepta al pegar sobre el **nombre de la capa** es:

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

### Detalles críticos del formato
- **Saltos de línea:** CRLF (`\r\n`) y tabuladores reales (`\t`) entre columnas.
- **Etiqueta `Layer`:** Debe aparecer justo antes del primer bloque `Effects\tPosicionar bordes #1` en AE 9.0 en español.
- **Nombre real del efecto en menú de AE en español:** `Efecto > Distorsionar > Posicionar bordes` (no "Posición de esquina").
- **Orden de esquinas:**
  1. `Borde superior izquierdo #2` (`Upper Left #2`) → índice `0` (`[0, 0]`)
  2. `Borde superior derecho #3` (`Upper Right #3`) → índice `1` (`[W, 0]`)
  3. `Borde inferior izquierdo #4` (`Lower Left #4`) → índice `2` (`[0, H]`)
  4. `Borde inferior derecho #5` (`Lower Right #5`) → índice `3` (`[W, H]`)

---

## 2. Formato Transform 2D (Posición y Escala) y Escala X Negativa

Para los modos `copy_2d`, `stabilize_2d_ref` y `stabilize_2d_noraw`, se exportan `Transform\tScale` y `Transform\tPosition`:
- Los fotogramas se generan relativos a `0` (`use_relative_frames=True`) para que el usuario solo tenga que colocar el cabezal de tiempo en el frame inicial indicado por la app (ej. frame `86` / `0:00:03:11` a `25 fps`) y pulsar `Ctrl+V` sobre el nombre de la capa.
- **RAW en espejo horizontal (`Escala X negativa en AE`):**
  - Cuando el video RAW está invertido horizontalmente y se procesó con `flip_ref_h=True`, al exportar con `flip_x_scale=True` el archivo escribe **`-sc`** en `X percent` y **`+sc`** en `Y percent` (ej. `-92.000\t92.000\t100`).
  - Así el usuario pega directamente sobre su capa RAW original en AE sin tener que precomponer ni añadir un efecto de espejo adicional.
  - Si el usuario ya había volteado el RAW dentro de AE, simplemente desmarca la casilla `Escala X negativa en AE`.

---

## 3. Exportación `.jsx` (ExtendScript independiente del idioma)

Como alternativa a prueba de idioma y de problemas de portapapeles, `core/ae_export.py` (`generate_ae_jsx`) genera un script `.jsx` ejecutable desde `Archivo > Secuencias de comandos > Ejecutar archivo de secuencia de comandos...`.

Usa **MatchNames internos de After Effects** (no dependen del idioma):
- Transformaciones 2D: `ADBE Transform Group` → `ADBE Anchor Point`, `ADBE Scale`, `ADBE Position`.
- Corner Pin 3D / Afín: `ADBE Effect Parade` → `ADBE Corner Pin` → `ADBE Corner Pin-0001` (UL), `0002` (UR), `0003` (LL), `0004` (LR).
- Aplica todos los valores de golpe con `setValuesAtTimes(times, values)` partiendo de `comp.time` (posición actual del cabezal) dentro de un único `app.beginUndoGroup(...)`.

---

## 4. Importador de `.txt` (`parse_ae_txt`)

La app puede reabrir cualquier `.txt` previamente exportado (8.0 o 9.0, español o inglés, 2D o Corner Pin), detectar automáticamente si trae escala negativa, estimar una curva heurística de confianza por saltos bruscos y permitir suavizar/interpolar/re-exportar sin volver a analizar el video.
