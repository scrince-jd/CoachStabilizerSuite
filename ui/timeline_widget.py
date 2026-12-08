from typing import Optional
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QBrush, QFont
from PySide6.QtWidgets import QWidget


class ConfidenceTimeline(QWidget):
    """
    Línea de tiempo interactiva con gráfica de confianza en vivo,
    marcadores de tramo [In .. Out] y playhead arrastrable.
    """
    frame_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(92)
        self.setMaximumHeight(115)
        self.setMouseTracking(True)

        self.total_frames: int = 1
        self.current_frame: int = 0
        self.confidences: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.threshold: float = 0.45
        self.sel_in: int = -1
        self.sel_out: int = -1
        self._dragging: bool = False

    def set_data(self, total_frames: int, confidences: Optional[np.ndarray] = None, threshold: float = 0.45):
        self.total_frames = max(1, int(total_frames))
        self.confidences = np.asarray(confidences, dtype=np.float64) if confidences is not None else np.zeros((0,))
        self.threshold = float(threshold)
        self.current_frame = min(self.current_frame, self.total_frames - 1)
        self.update()

    def set_current_frame(self, frame_idx: int, emit: bool = False):
        f = max(0, min(self.total_frames - 1, int(frame_idx)))
        if f != self.current_frame:
            self.current_frame = f
            self.update()
            if emit:
                self.frame_changed.emit(f)

    def set_threshold(self, thr: float):
        self.threshold = float(thr)
        self.update()

    def set_selection(self, sel_in: int, sel_out: int):
        self.sel_in = sel_in
        self.sel_out = sel_out
        self.update()

    def _x_to_frame(self, x: float) -> int:
        pad = 10.0
        usable = max(1.0, self.width() - 2.0 * pad)
        ratio = max(0.0, min(1.0, (x - pad) / usable))
        return int(round(ratio * max(0, self.total_frames - 1)))

    def _frame_to_x(self, frame_idx: int) -> float:
        pad = 10.0
        usable = max(1.0, self.width() - 2.0 * pad)
        if self.total_frames <= 1:
            return pad
        return pad + (frame_idx / float(self.total_frames - 1)) * usable

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = True
            self.set_current_frame(self._x_to_frame(event.position().x()), emit=True)

    def mouseMoveEvent(self, event):
        if self._dragging:
            self.set_current_frame(self._x_to_frame(event.position().x()), emit=True)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._dragging = False

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)

        w, h = self.width(), self.height()
        pad_x = 10
        top_y = 20
        bot_y = h - 10
        graph_h = max(10, bot_y - top_y)

        # Fondo
        p.fillRect(0, 0, w, h, QColor("#0f1116"))
        p.setPen(QPen(QColor("#282d38"), 1))
        p.drawRect(0, 0, w - 1, h - 1)

        # Regla superior
        p.fillRect(1, 1, w - 2, top_y - 1, QColor("#181c24"))
        p.setPen(QColor("#8c96a8"))
        p.setFont(QFont("Consolas", 8))

        n_ticks = 8
        for t in range(n_ticks + 1):
            fr = int(round(t * (self.total_frames - 1) / n_ticks)) if self.total_frames > 1 else 0
            x = int(self._frame_to_x(fr))
            p.drawLine(x, top_y - 5, x, top_y)
            p.drawText(x + 2, 13, f"{fr}")

        # Rango seleccionado [In .. Out]
        if self.sel_in >= 0 and self.sel_out >= self.sel_in:
            x1 = int(self._frame_to_x(min(self.sel_in, self.total_frames - 1)))
            x2 = int(self._frame_to_x(min(self.sel_out, self.total_frames - 1)))
            p.fillRect(x1, top_y, max(2, x2 - x1), graph_h, QColor(31, 111, 235, 65))
            p.setPen(QPen(QColor("#388bfd"), 1))
            p.drawLine(x1, top_y, x1, bot_y)
            p.drawLine(x2, top_y, x2, bot_y)

        # Gráfica de confianza
        n_conf = len(self.confidences)
        if n_conf > 0:
            usable_w = max(1, w - 2 * pad_x)
            for px_i in range(usable_w):
                idx0 = int((px_i / usable_w) * n_conf)
                idx1 = max(idx0 + 1, int(((px_i + 1) / usable_w) * n_conf))
                idx1 = min(n_conf, idx1)
                val = float(np.min(self.confidences[idx0:idx1]))
                val_c = max(0.0, min(1.0, val))
                bar_h = int(val_c * graph_h)
                if val_c < self.threshold:
                    col = QColor("#e05252")
                elif val_c < max(0.65, self.threshold + 0.15):
                    col = QColor("#e0a83e")
                else:
                    col = QColor("#2eb872")
                x = pad_x + px_i
                p.setPen(col)
                p.drawLine(x, bot_y, x, bot_y - bar_h)

            # Línea de umbral
            thr_y = int(bot_y - max(0.0, min(1.0, self.threshold)) * graph_h)
            pen_thr = QPen(QColor("#ff6b6b"), 1, Qt.DashLine)
            p.setPen(pen_thr)
            p.drawLine(pad_x, thr_y, w - pad_x, thr_y)
        else:
            p.setPen(QColor("#596273"))
            p.setFont(QFont("Segoe UI", 9))
            p.drawText(
                pad_x, top_y, w - 2 * pad_x, graph_h,
                Qt.AlignCenter,
                "Gráfica de confianza (procesa un video o importa un .txt para inspeccionar keyframes)",
            )

        # Playhead actual
        px_cur = int(self._frame_to_x(self.current_frame))
        p.setPen(QPen(QColor("#ffffff"), 2))
        p.drawLine(px_cur, 1, px_cur, h - 1)
        p.setBrush(QBrush(QColor("#388bfd")))
        p.setPen(Qt.NoPen)
        p.drawRect(px_cur - 4, 1, 9, 8)
        p.end()
