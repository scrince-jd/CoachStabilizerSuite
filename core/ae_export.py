import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


@dataclass
class TrackResult:
    """Contenedor unificado de resultados para 2D (Posición/Escala) o 3D (Corner Pin)."""
    kind: str                       # "transform_2d" o "corner_pin_3d"
    fps: float
    width: int
    height: int
    start_frame_ae: int = 0         # Fotograma de referencia donde debe pegarse en AE
    # Para transform_2d: shape (N, 3) -> [px, py, scale_pct]
    # Para corner_pin_3d: shape (N, 4, 2) -> [UL, UR, LL, LR] (x, y)
    raw_data: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    data: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    confidences: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    mode_name: str = ""
    video_target_path: str = ""
    video_ref_path: str = ""
    start_target_sec: float = 0.0
    start_ref_sec: float = 0.0
    flip_ref_h: bool = False
    flip_ref_v: bool = False
    flip_x_scale: bool = False
    flip_y_scale: bool = False
    pivots: Optional[np.ndarray] = None        # (N, 2) centroide del coach en espacio ref/salida
    visibilities: Optional[np.ndarray] = None  # (N,) fracción visible del coach dentro del encuadre [0..1]
    sync_score: int = 0
    auto_info: Dict[str, object] = field(default_factory=dict)  # Resumen de auto-calibración (v1.5)

    @property
    def num_frames(self) -> int:
        return int(self.data.shape[0]) if self.data is not None else 0

    def reset_edits(self):
        self.data = self.raw_data.copy()


def format_ae_keyframes(
    result: TrackResult,
    language: str = "es",
    use_relative_frames: bool = True,
    flip_x_scale: bool = None,
    flip_y_scale: bool = None,
) -> str:
    """
    Genera texto exacto del portapapeles de After Effects.
    - language="es": formato AE 9.0 en español (Layer + Posicionar bordes #1).
    - language="en": formato AE 8.0 en inglés (Corner Pin #1 / Transform).
    """
    fps_str = f"{round(result.fps, 3):g}"
    offset = 0 if use_relative_frames else int(result.start_frame_ae)
    lines: List[str] = []

    if language == "es":
        lines.append("Adobe After Effects 9.0 Keyframe Data")
    else:
        lines.append("Adobe After Effects 8.0 Keyframe Data")

    lines.append("")
    lines.append(f"\tUnits Per Second\t{fps_str}")
    lines.append(f"\tSource Width\t{result.width}")
    lines.append(f"\tSource Height\t{result.height}")
    lines.append("\tSource Pixel Aspect Ratio\t1")
    lines.append("\tComp Pixel Aspect Ratio\t1")
    lines.append("")

    if result.kind == "transform_2d":
        inv_x = result.flip_x_scale if flip_x_scale is None else bool(flip_x_scale)
        inv_y = result.flip_y_scale if flip_y_scale is None else bool(flip_y_scale)
        lines.append("Transform\tScale")
        lines.append("\tFrame\tX percent\tY percent\tZ percent")
        for idx in range(result.num_frames):
            sc = abs(float(result.data[idx, 2]))
            sx = -sc if inv_x else sc
            sy = -sc if inv_y else sc
            lines.append(f"\t{idx + offset}\t{sx:.4f}\t{sy:.4f}\t100")

        lines.append("")
        lines.append("Transform\tPosition")
        lines.append("\tFrame\tX pixels\tY pixels\tZ pixels")
        for idx in range(result.num_frames):
            px = float(result.data[idx, 0])
            py = float(result.data[idx, 1])
            lines.append(f"\t{idx + offset}\t{px:.3f}\t{py:.3f}\t0")
        lines.append("")
    else:
        if language == "es":
            lines.append("Layer")
            headers = [
                ("Effects\tPosicionar bordes #1\tBorde superior izquierdo #2", 0),
                ("Effects\tPosicionar bordes #1\tBorde superior derecho #3", 1),
                ("Effects\tPosicionar bordes #1\tBorde inferior izquierdo #4", 2),
                ("Effects\tPosicionar bordes #1\tBorde inferior derecho #5", 3),
            ]
        else:
            headers = [
                ("Effects\tCorner Pin #1\tUpper Left #2", 0),
                ("Effects\tCorner Pin #1\tUpper Right #3", 1),
                ("Effects\tCorner Pin #1\tLower Left #4", 2),
                ("Effects\tCorner Pin #1\tLower Right #5", 3),
            ]

        for hdr, corner_i in headers:
            lines.append(hdr)
            lines.append("\tFrame\tX pixels\tY pixels\t")
            for idx in range(result.num_frames):
                x = float(result.data[idx, corner_i, 0])
                y = float(result.data[idx, corner_i, 1])
                lines.append(f"\t{idx + offset}\t{x:.3f}\t{y:.3f}\t")
            lines.append("")

    lines.append("End of Keyframe Data")
    lines.append("")
    return "\r\n".join(lines)


def save_ae_txt(
    path: str,
    result: TrackResult,
    language: str = "es",
    use_relative_frames: bool = True,
    flip_x_scale: bool = None,
    flip_y_scale: bool = None,
):
    text = format_ae_keyframes(
        result,
        language=language,
        use_relative_frames=use_relative_frames,
        flip_x_scale=flip_x_scale,
        flip_y_scale=flip_y_scale,
    )
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def generate_ae_jsx(result: TrackResult, flip_x_scale: bool = None, flip_y_scale: bool = None) -> str:
    """
    Genera script ExtendScript (.jsx) independiente del idioma de After Effects.
    Aplica los keyframes a partir de la posición actual del cabezal (comp.time).
    """
    n = result.num_frames
    frames = list(range(n))

    if result.kind == "transform_2d":
        positions = [[round(float(result.data[i, 0]), 3), round(float(result.data[i, 1]), 3)] for i in range(n)]
        inv_x = result.flip_x_scale if flip_x_scale is None else bool(flip_x_scale)
        inv_y = result.flip_y_scale if flip_y_scale is None else bool(flip_y_scale)
        scales = [
            [
                round(-abs(float(result.data[i, 2])) if inv_x else abs(float(result.data[i, 2])), 4),
                round(-abs(float(result.data[i, 2])) if inv_y else abs(float(result.data[i, 2])), 4),
            ]
            for i in range(n)
        ]
        return f"""(function () {{
    var comp = app.project.activeItem;
    if (!comp || !(comp instanceof CompItem)) {{
        alert("Abre primero tu composicion en After Effects.");
        return;
    }}
    if (comp.selectedLayers.length === 0) {{
        alert("Selecciona primero la capa de video en la linea de tiempo.");
        return;
    }}
    var layer = comp.selectedLayers[0];
    var t0 = comp.time;
    var fps = {result.fps};
    var frames = {json.dumps(frames)};
    var positions = {json.dumps(positions)};
    var scales = {json.dumps(scales)};

    var times = [];
    for (var i = 0; i < frames.length; i++) {{
        times.push(t0 + frames[i] / fps);
    }}

    app.beginUndoGroup("Coach Stabilizer Suite - Posicion y Escala");
    try {{
        var tf = layer.property("ADBE Transform Group");
        tf.property("ADBE Anchor Point").setValue([{result.width / 2.0}, {result.height / 2.0}]);
        tf.property("ADBE Scale").setValuesAtTimes(times, scales);
        tf.property("ADBE Position").setValuesAtTimes(times, positions);
        alert("Listo: se aplicaron " + times.length + " fotogramas clave (Posicion + Escala).");
    }} catch (e) {{
        alert("Error al aplicar keyframes: " + e.toString());
    }}
    app.endUndoGroup();
}})();
"""
    else:
        ul = [[round(float(result.data[i, 0, 0]), 3), round(float(result.data[i, 0, 1]), 3)] for i in range(n)]
        ur = [[round(float(result.data[i, 1, 0]), 3), round(float(result.data[i, 1, 1]), 3)] for i in range(n)]
        ll = [[round(float(result.data[i, 2, 0]), 3), round(float(result.data[i, 2, 1]), 3)] for i in range(n)]
        lr = [[round(float(result.data[i, 3, 0]), 3), round(float(result.data[i, 3, 1]), 3)] for i in range(n)]
        return f"""(function () {{
    var comp = app.project.activeItem;
    if (!comp || !(comp instanceof CompItem)) {{
        alert("Abre primero tu composicion en After Effects.");
        return;
    }}
    if (comp.selectedLayers.length === 0) {{
        alert("Selecciona primero la capa de video en la linea de tiempo.");
        return;
    }}
    var layer = comp.selectedLayers[0];
    var t0 = comp.time;
    var fps = {result.fps};
    var frames = {json.dumps(frames)};
    var ul = {json.dumps(ul)};
    var ur = {json.dumps(ur)};
    var ll = {json.dumps(ll)};
    var lr = {json.dumps(lr)};

    var times = [];
    for (var i = 0; i < frames.length; i++) {{
        times.push(t0 + frames[i] / fps);
    }}

    app.beginUndoGroup("Coach Stabilizer Suite - Posicionar bordes (Corner Pin)");
    try {{
        var fx = layer.property("ADBE Effect Parade").addProperty("ADBE Corner Pin");
        fx.property("ADBE Corner Pin-0001").setValuesAtTimes(times, ul);
        fx.property("ADBE Corner Pin-0002").setValuesAtTimes(times, ur);
        fx.property("ADBE Corner Pin-0003").setValuesAtTimes(times, ll);
        fx.property("ADBE Corner Pin-0004").setValuesAtTimes(times, lr);
        alert("Listo: se aplicaron " + times.length + " fotogramas clave en Posicionar bordes.");
    }} catch (e) {{
        alert("Error al aplicar keyframes: " + e.toString());
    }}
    app.endUndoGroup();
}})();
"""


def save_ae_jsx(path: str, result: TrackResult, flip_x_scale: bool = None, flip_y_scale: bool = None):
    code = generate_ae_jsx(result, flip_x_scale=flip_x_scale, flip_y_scale=flip_y_scale)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(code)


def parse_ae_txt(path: str) -> TrackResult:
    """
    Importa un archivo .txt existente de After Effects (8.0 o 9.0, ES o EN,
    Transform o Corner Pin) para limpiarlo, suavizarlo o repararlo en la GUI.
    """
    fps = 25.0
    width = 1920
    height = 1080
    section = None
    first_frame = 0
    first_frame_set = False

    buckets: Dict[str, List[Tuple[int, float, float]]] = {
        "scale": [],
        "position": [],
        "ul": [],
        "ur": [],
        "ll": [],
        "lr": [],
    }

    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith("Units Per Second"):
                fps = float(line.split()[-1])
            elif line.startswith("Source Width"):
                width = int(float(line.split()[-1]))
            elif line.startswith("Source Height"):
                height = int(float(line.split()[-1]))
            elif "Transform\tScale" in raw_line or ("Transform" in line and "Scale" in line):
                section = "scale"
            elif "Transform\tPosition" in raw_line or ("Transform" in line and "Position" in line):
                section = "position"
            elif "Upper Left" in line or "Borde superior izquierdo" in line:
                section = "ul"
            elif "Upper Right" in line or "Borde superior derecho" in line:
                section = "ur"
            elif "Lower Left" in line or "Borde inferior izquierdo" in line:
                section = "ll"
            elif "Lower Right" in line or "Borde inferior derecho" in line:
                section = "lr"
            elif line.startswith("End of Keyframe Data") or "Effect Opacity" in line:
                section = None
            elif section is not None:
                parts = line.split()
                if len(parts) >= 3:
                    try:
                        fr = int(float(parts[0]))
                        v1 = float(parts[1])
                        v2 = float(parts[2])
                    except ValueError:
                        continue
                    if not first_frame_set:
                        first_frame = fr
                        first_frame_set = True
                    buckets[section].append((fr, v1, v2))

    if buckets["ul"] and buckets["ur"] and buckets["ll"] and buckets["lr"]:
        n = min(len(buckets["ul"]), len(buckets["ur"]), len(buckets["ll"]), len(buckets["lr"]))
        arr = np.zeros((n, 4, 2), dtype=np.float64)
        for i in range(n):
            arr[i, 0] = buckets["ul"][i][1:3]
            arr[i, 1] = buckets["ur"][i][1:3]
            arr[i, 2] = buckets["ll"][i][1:3]
            arr[i, 3] = buckets["lr"][i][1:3]
        diffs = np.zeros(n, dtype=np.float64)
        if n > 1:
            step = np.linalg.norm(arr[1:] - arr[:-1], axis=2).mean(axis=1)
            diffs[1:] = step
        conf = np.clip(1.0 - diffs / 180.0, 0.1, 1.0)
        return TrackResult(
            kind="corner_pin_3d",
            fps=fps,
            width=width,
            height=height,
            start_frame_ae=first_frame,
            raw_data=arr.copy(),
            data=arr.copy(),
            confidences=conf,
            mode_name="Importado (.txt Corner Pin)",
        )
    elif buckets["position"]:
        n = len(buckets["position"])
        arr = np.zeros((n, 3), dtype=np.float64)
        neg_x = False
        neg_y = False
        for i in range(n):
            arr[i, 0] = buckets["position"][i][1]
            arr[i, 1] = buckets["position"][i][2]
            if i < len(buckets["scale"]):
                sx_v, sy_v = buckets["scale"][i][1], buckets["scale"][i][2]
                if sx_v < 0:
                    neg_x = True
                if sy_v < 0:
                    neg_y = True
                arr[i, 2] = abs(sx_v)
            else:
                arr[i, 2] = 100.0
        diffs = np.zeros(n, dtype=np.float64)
        if n > 1:
            diffs[1:] = np.linalg.norm(arr[1:, :2] - arr[:-1, :2], axis=1)
        conf = np.clip(1.0 - diffs / 120.0, 0.1, 1.0)
        return TrackResult(
            kind="transform_2d",
            fps=fps,
            width=width,
            height=height,
            start_frame_ae=first_frame,
            raw_data=arr.copy(),
            data=arr.copy(),
            confidences=conf,
            mode_name="Importado (.txt 2D)",
            flip_x_scale=neg_x,
            flip_y_scale=neg_y,
        )
    else:
        raise ValueError("No se encontraron keyframes compatibles de Transform o Corner Pin en el archivo.")
