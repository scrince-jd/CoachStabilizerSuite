from typing import Optional
import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


class VideoPreviewWidget(QWidget):
    """Visor de video integrado con escalado limpio y barra de información HUD."""

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.hud_label = QLabel("Carga un video terminado y opcionalmente un RAW/Referencia para empezar.")
        self.hud_label.setStyleSheet(
            "background-color: #101216; color: #7ee787; padding: 5px 8px; "
            "border: 1px solid #2b2f3a; border-radius: 4px; font-family: Consolas, monospace;"
        )
        layout.addWidget(self.hud_label)

        self.canvas = QLabel("Vista previa de video")
        self.canvas.setAlignment(Qt.AlignCenter)
        self.canvas.setMinimumSize(480, 270)
        self.canvas.setStyleSheet(
            "background-color: #090a0d; border: 1px solid #2b2f3a; border-radius: 5px; color: #5c6577;"
        )
        layout.addWidget(self.canvas, stretch=1)
        self._last_pixmap: Optional[QPixmap] = None

    def set_hud(self, text: str):
        self.hud_label.setText(text)

    def show_bgr_frame(self, frame_bgr: Optional[np.ndarray], hud_text: Optional[str] = None):
        if hud_text is not None:
            self.hud_label.setText(hud_text)
        if frame_bgr is None:
            return
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format_RGB888).copy()
        self._last_pixmap = QPixmap.fromImage(qimg)
        self._refresh_scaled()

    def _refresh_scaled(self):
        if self._last_pixmap is None:
            return
        scaled = self._last_pixmap.scaled(
            self.canvas.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation,
        )
        self.canvas.setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._refresh_scaled()
