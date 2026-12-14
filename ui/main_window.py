import os
from typing import List, Optional
import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from core.ae_export import (
    TrackResult,
    format_ae_keyframes,
    parse_ae_txt,
    save_ae_jsx,
    save_ae_txt,
)
from core.alpha_edges import (
    ALPHA_EDGE_MODES,
    apply_alpha_edge_mitigation,
    apply_directional_bgr_feather,
    target_supports_edge_mitigation,
)
from core.auto_tune import compute_auto_conf_threshold, format_auto_summary
from core.engines import (
    JobConfig,
    apply_transform_2d_frame,
)
from core.filters import (
    SMOOTH_PRESETS,
    apply_postprocess,
    corners_to_homography,
    interpolate_low_confidence,
    interpolate_range,
)
from core.hardware import detect_hardware
from core.video_io import (
    MASK_MODES,
    VideoMeta,
    clear_frame_cache,
    detect_reference_mask_mode,
    extract_rgb_and_mask,
    has_alpha_channel,
    is_packed_thumbnail,
    looks_like_reference_video,
    probe_video,
    read_frame_at,
)
from ui.preview_widget import VideoPreviewWidget
from ui.theme import DARK_QSS
from ui.timeline_widget import ConfidenceTimeline
from ui.workers import QueueItem, QueueWorker, RenderWorker, SyncWorker, TrackWorker


VIDEO_FILTER = "Videos (*.mp4 *.webm *.mov *.mkv *.avi);;All Files (*.*)"
VIDEO_EXTS = (".mp4", ".webm", ".mov", ".mkv", ".avi")

MODE_ITEMS = [
    ("stabilize_auto", "Auto (Recommended — 2D / 3D / Alpha / No-RAW)"),
    ("stabilize_3d", "Stabilize 3D (Force Corner Pin)"),
    ("stabilize_affine", "Stabilize Affine (No 3D perspective)"),
    ("stabilize_2d_ref", "Stabilize 2D (Force Position + Scale)"),
    ("copy_2d", "Copy 2D motion (RAW over Target)"),
    ("stabilize_2d_noraw", "Stabilize without RAW (Force AI Pose / Glow)"),
]

VIEW_MODES = [
    ("stabilized", "Stabilized Result"),
    ("overlay", "Blend with Reference / RAW"),
    ("diff", "Difference ×2 vs Reference"),
    ("aligned_mg", "Alignment check (Magenta / Green)"),
    ("sync_overlay", "Raw sync (Magenta / Green)"),
    ("mask_check", "Mask check"),
]


class MainWindow(QMainWindow):
    def __init__(self, app_dir: str):
        super().__init__()
        self.app_dir = app_dir
        self.setWindowTitle("Coach Stabilizer Suite v1.22 — Auto-Calibrated 2D / 3D / JD Next Stabilizer")
        self.resize(1420, 860)
        self.setStyleSheet(DARK_QSS)
        self.setAcceptDrops(True)

        self.hw = detect_hardware()

        self.meta_target: Optional[VideoMeta] = None
        self.meta_ref: Optional[VideoMeta] = None
        self.current_result: Optional[TrackResult] = None
        self.queue_items: List[QueueItem] = []

        self.active_worker = None
        self._reprocess_slice: Optional[tuple] = None
        self._sel_in: int = -1
        self._sel_out: int = -1
        self._updating_sync_programmatically: bool = False
        self._detected_ref_mask: str = "auto_black"
        self._detected_ref_mask_desc: str = ""
        self._target_has_alpha: bool = False
        self._last_live_preview: Optional[tuple] = None

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_tick)

        self._build_ui()
        self._setup_shortcuts()
        self._update_mode_ui()
        self._update_smooth_ui()
        self._log(f"Detected hardware: {self.hw.summary()}")
        self._log("Tip: drag and drop 1 video (Auto No-RAW) or 2 videos (Target + Ref) and click 'Stabilize / Process'.")

    # -------------------- Drag & Drop --------------------

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            if any(p.lower().endswith(VIDEO_EXTS) for p in paths):
                event.acceptProposedAction()
                return
        event.ignore()

    def dropEvent(self, event):
        paths = [
            u.toLocalFile()
            for u in event.mimeData().urls()
            if u.isLocalFile() and u.toLocalFile().lower().endswith(VIDEO_EXTS)
        ]
        if not paths:
            return
        if len(paths) >= 2:
            p0, p1 = paths[0], paths[1]
            def _is_ref_hint(path: str) -> bool:
                nl = os.path.basename(path).lower()
                return ("thumb" in nl) or ("raw" in nl) or looks_like_reference_video(path)
            r0, r1 = _is_ref_hint(p0), _is_ref_hint(p1)
            if r0 and not r1:
                self._load_target_path(p1)
                self._load_ref_path(p0)
            else:
                self._load_target_path(p0)
                self._load_ref_path(p1)
        else:
            p = paths[0]
            nl = os.path.basename(p).lower()
            is_thumb = is_packed_thumbnail(p) or ("thumb" in nl) or ("raw" in nl)
            if not self.ed_target.text().strip():
                if is_thumb:
                    self._load_ref_path(p)
                else:
                    self._load_target_path(p)
            else:
                self._load_ref_path(p)
        event.acceptProposedAction()

    # -------------------- Atajos de teclado --------------------

    def _setup_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self._toggle_play)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=lambda: self._step_frame(-1))
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=lambda: self._step_frame(1))
        QShortcut(QKeySequence(Qt.SHIFT | Qt.Key_Left), self, activated=lambda: self._step_frame(-10))
        QShortcut(QKeySequence(Qt.SHIFT | Qt.Key_Right), self, activated=lambda: self._step_frame(10))
        QShortcut(QKeySequence(Qt.Key_I), self, activated=self._mark_in)
        QShortcut(QKeySequence(Qt.Key_O), self, activated=self._mark_out)

    # -------------------- Construcción de interfaz --------------------

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(6)

        # Barra superior
        top_bar = QHBoxLayout()
        self.hw_badge = QLabel(f"  {self.hw.summary()}  ")
        self.hw_badge.setStyleSheet(
            "background-color: #1c2432; color: #79c0ff; border: 1px solid #2e405e; "
            "border-radius: 4px; padding: 4px 8px; font-weight: bold;"
        )
        top_bar.addWidget(self.hw_badge)
        top_bar.addStretch(1)

        btn_reset_auto = QPushButton("Reset Auto")
        btn_reset_auto.setToolTip("Restore all settings to full automatic mode.")
        btn_reset_auto.clicked.connect(self._reset_to_auto)
        top_bar.addWidget(btn_reset_auto)

        btn_import_txt = QPushButton("Import .TXT")
        btn_import_txt.clicked.connect(self._import_ae_txt)
        top_bar.addWidget(btn_import_txt)

        main_layout.addLayout(top_bar)

        # Splitter principal
        splitter = QSplitter(Qt.Horizontal)
        main_layout.addWidget(splitter, stretch=1)

        # ---- Panel Izquierdo (flujo simple en 3 pasos + Ajustes avanzados) ----
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setMinimumWidth(410)
        left_scroll.setMaximumWidth(540)
        left_container = QWidget()
        left_layout = QVBoxLayout(left_container)
        left_layout.setSpacing(8)
        left_scroll.setWidget(left_container)

        # Paso 1: Videos
        grp_files = QGroupBox("1. Videos (drag & drop supported)")
        f_files = QVBoxLayout(grp_files)
        f_files.setSpacing(6)

        self.ed_target = QLineEdit()
        self.ed_target.setPlaceholderText("Target Video (HD) (.webm / .mp4 / .mov)")
        f_files.addLayout(self._file_row("Target:", self.ed_target, self._browse_target))

        self.ed_ref = QLineEdit()
        self.ed_ref.setPlaceholderText("Reference Video (Optional — Thumbnail / RAW / Static .webm)")
        self.ed_ref.textChanged.connect(self._on_ref_text_changed)
        f_files.addLayout(self._file_row("Thumb / Ref:", self.ed_ref, self._browse_ref))

        self.lbl_auto_info = QLabel("Everything is automatic: drop 1 video (No-RAW) or 2 videos (Target + Ref).")
        self.lbl_auto_info.setWordWrap(True)
        self.lbl_auto_info.setStyleSheet("color: #8c96a8; font-size: 11px;")
        f_files.addWidget(self.lbl_auto_info)

        left_layout.addWidget(grp_files)

        # Paso 2: Modo, suavizado y sincronización
        grp_mode = QGroupBox("2. Mode & Sync")
        f_mode = QFormLayout(grp_mode)
        f_mode.setSpacing(6)

        self.cmb_mode = QComboBox()
        self.cmb_mode.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_mode.setMinimumContentsLength(22)
        for k, label in MODE_ITEMS:
            self.cmb_mode.addItem(label, k)
        self.cmb_mode.currentIndexChanged.connect(self._update_mode_ui)
        f_mode.addRow("Mode:", self.cmb_mode)

        self.cmb_smooth_quick = QComboBox()
        self.cmb_smooth_quick.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_smooth_quick.setMinimumContentsLength(20)
        for k, (lbl, _) in SMOOTH_PRESETS.items():
            self.cmb_smooth_quick.addItem(lbl, k)
        self.cmb_smooth_quick.setCurrentIndex(self.cmb_smooth_quick.findData("auto"))
        self.cmb_smooth_quick.currentIndexChanged.connect(self._on_quick_smooth_changed)
        f_mode.addRow("Smoothing:", self.cmb_smooth_quick)

        self.cmb_alpha_edge = QComboBox()
        self.cmb_alpha_edge.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_alpha_edge.setMinimumContentsLength(20)
        for k, lbl in ALPHA_EDGE_MODES.items():
            self.cmb_alpha_edge.addItem(lbl, k)
        self.cmb_alpha_edge.setCurrentIndex(self.cmb_alpha_edge.findData("off"))
        self.cmb_alpha_edge.setToolTip(
            "Only applies to native-alpha (.mov ProRes 4444) or cutout coach targets.\n"
            "• Off: keeps 1:1 reference framing.\n"
            "• Smart Hybrid (Recommended): uses Auto-Zoom Cover ONLY for side entries & half-body zooms, "
            "and soft Edge Feather for minor shoe/hand grazes (no abrupt zooms!).\n"
            "• Option 1 (Feather): softens all clipped borders via dynamic AE Linear Wipe (.jsx) & render.\n"
            "• Option 2 (Cover): zooms in to push every clipped border off-canvas (.txt, .jsx & render)."
        )
        self.cmb_alpha_edge.currentIndexChanged.connect(self._on_alpha_edge_changed)
        self.lbl_alpha_edge = QLabel("Alpha .mov edge:")
        f_mode.addRow(self.lbl_alpha_edge, self.cmb_alpha_edge)

        self.chk_auto_sync = QCheckBox("Auto-Sync offset when processing")
        self.chk_auto_sync.setChecked(True)
        self.chk_auto_sync.setToolTip("Detects the exact starting frame before stabilizing (~2-3 s fast path).")
        f_mode.addRow("", self.chk_auto_sync)

        # Fila compacta de sincronización rápida
        r_sync = QHBoxLayout()
        self.dsp_start_target = QDoubleSpinBox()
        self.dsp_start_target.setDecimals(4)
        self.dsp_start_target.setRange(0.0, 36000.0)
        self.dsp_start_target.setSingleStep(0.04)
        self.dsp_start_target.setSuffix(" s")
        self.dsp_start_target.valueChanged.connect(self._on_sync_changed)
        r_sync.addWidget(self.dsp_start_target, stretch=1)

        btn_m1 = QPushButton("-1F")
        btn_m1.setFixedWidth(38)
        btn_m1.clicked.connect(lambda: self._nudge_sync(-1))
        btn_p1 = QPushButton("+1F")
        btn_p1.setFixedWidth(38)
        btn_p1.clicked.connect(lambda: self._nudge_sync(1))
        self.btn_detect_sync = QPushButton("Detect")
        self.btn_detect_sync.clicked.connect(self._start_sync_detection)
        r_sync.addWidget(btn_m1)
        r_sync.addWidget(btn_p1)
        r_sync.addWidget(self.btn_detect_sync)
        self.w_sync_row = QWidget()
        r_sync.setContentsMargins(0, 0, 0, 0)
        self.w_sync_row.setLayout(r_sync)
        f_mode.addRow("HD Start:", self.w_sync_row)

        # Controles exclusivos de Sin RAW (solo visibles en ese modo)
        self.cmb_noraw = QComboBox()
        self.cmb_noraw.addItem("Floor-anchored (preserves jumps)", "floor")
        self.cmb_noraw.addItem("Hip locked to center", "hip")
        self.lbl_noraw = QLabel("No-RAW anchor:")
        f_mode.addRow(self.lbl_noraw, self.cmb_noraw)

        self.cmb_noraw_scale = QComboBox()
        self.cmb_noraw_scale.addItem("Hybrid: Bones + Glow (JD Next)", "hybrid")
        self.cmb_noraw_scale.addItem("Glow / Outline only (JD Next)", "glow")
        self.cmb_noraw_scale.addItem("Bones only (AI Pose)", "bones")
        self.lbl_noraw_scale = QLabel("No-RAW scale:")
        f_mode.addRow(self.lbl_noraw_scale, self.cmb_noraw_scale)

        # Espejo horizontal rápido (visible en copy_2d o desde avanzados)
        self.chk_flip_h = QCheckBox("Flip RAW horizontally (Mirror)")
        self.chk_flip_h.setToolTip("Enable if the RAW was recorded mirrored relative to the target video.")
        self.chk_flip_h.stateChanged.connect(self._on_flip_changed)
        f_mode.addRow("", self.chk_flip_h)

        left_layout.addWidget(grp_mode)

        # Paso 3: Procesar
        grp_run = QGroupBox("3. Run")
        f_run = QVBoxLayout(grp_run)
        f_run.setSpacing(6)

        self.btn_run = QPushButton("▶ Stabilize / Process")
        self.btn_run.setObjectName("PrimaryBtn")
        self.btn_run.setMinimumHeight(38)
        self.btn_run.clicked.connect(self._start_processing)
        f_run.addWidget(self.btn_run)

        row_r2 = QHBoxLayout()
        self.btn_reprocess = QPushButton("Reprocess [In-Out]")
        self.btn_reprocess.clicked.connect(self._reprocess_selected_slice)
        row_r2.addWidget(self.btn_reprocess)

        self.btn_add_queue = QPushButton("+ Add to Queue")
        self.btn_add_queue.clicked.connect(self._add_to_queue)
        row_r2.addWidget(self.btn_add_queue)
        f_run.addLayout(row_r2)

        self.btn_stop = QPushButton("⏹ Stop current task")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self._stop_active_worker)
        f_run.addWidget(self.btn_stop)

        left_layout.addWidget(grp_run)

        # Panel colapsable: Ajustes avanzados
        self.btn_toggle_adv = QToolButton()
        self.btn_toggle_adv.setText("Advanced settings (mask, 2D, range)")
        self.btn_toggle_adv.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_toggle_adv.setCheckable(True)
        self.btn_toggle_adv.setChecked(False)
        self.btn_toggle_adv.setArrowType(Qt.RightArrow)
        self.btn_toggle_adv.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.btn_toggle_adv.setStyleSheet(
            "QToolButton { border: 1px solid #2b2f3a; border-radius: 5px; padding: 6px 8px; "
            "background-color: #1c2029; color: #9fb2cc; font-weight: bold; text-align: left; }"
            "QToolButton:hover { background-color: #252b38; }"
        )
        self.btn_toggle_adv.toggled.connect(self._toggle_advanced)
        left_layout.addWidget(self.btn_toggle_adv)

        self.adv_panel = QGroupBox()
        self.adv_panel.setVisible(False)
        f_adv = QFormLayout(self.adv_panel)
        f_adv.setSpacing(6)

        self.cmb_mask = QComboBox()
        self.cmb_mask.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.cmb_mask.setMinimumContentsLength(18)
        for k, label in MASK_MODES.items():
            self.cmb_mask.addItem(label, k)
        self.cmb_mask.setCurrentIndex(self.cmb_mask.findData("auto"))
        self.cmb_mask.currentIndexChanged.connect(self._on_mask_mode_changed)
        f_adv.addRow("Mask type:", self.cmb_mask)

        self.ed_ext_mask = QLineEdit()
        self.ed_ext_mask.setPlaceholderText("Only with external mask mode")
        w_ext = QWidget()
        l_ext = self._file_row("", self.ed_ext_mask, self._browse_ext_mask, label_w=0)
        l_ext.setContentsMargins(0, 0, 0, 0)
        w_ext.setLayout(l_ext)
        f_adv.addRow("Ext. mask:", w_ext)

        self.spn_black = QSpinBox()
        self.spn_black.setRange(1, 100)
        self.spn_black.setValue(15)
        self.spn_black.valueChanged.connect(lambda _: self._refresh_preview_current_frame())
        f_adv.addRow("Black thresh.:", self.spn_black)

        self.chk_flip_v = QCheckBox("Flip reference vertically")
        self.chk_flip_v.stateChanged.connect(self._on_flip_changed)
        f_adv.addRow("", self.chk_flip_v)

        self.dsp_start_ref = QDoubleSpinBox()
        self.dsp_start_ref.setDecimals(4)
        self.dsp_start_ref.setRange(0.0, 36000.0)
        self.dsp_start_ref.setSingleStep(0.04)
        self.dsp_start_ref.setSuffix(" s")
        self.dsp_start_ref.valueChanged.connect(self._on_sync_changed)
        f_adv.addRow("Ref Start:", self.dsp_start_ref)

        r_s3 = QHBoxLayout()
        r_s3.setContentsMargins(0, 0, 0, 0)
        self.dsp_sync_anchor = QDoubleSpinBox()
        self.dsp_sync_anchor.setRange(1.0, 600.0)
        self.dsp_sync_anchor.setValue(20.0)
        self.dsp_sync_anchor.setMaximumWidth(74)
        self.dsp_sync_range = QDoubleSpinBox()
        self.dsp_sync_range.setRange(2.0, 120.0)
        self.dsp_sync_range.setValue(20.0)
        self.dsp_sync_range.setMaximumWidth(74)
        r_s3.addWidget(QLabel("Anchor"))
        r_s3.addWidget(self.dsp_sync_anchor)
        r_s3.addWidget(QLabel("Range ±s"))
        r_s3.addWidget(self.dsp_sync_range)
        w_s3 = QWidget()
        w_s3.setLayout(r_s3)
        f_adv.addRow("Manual sync:", w_s3)

        # Parámetros 2D (se ocultan en modos 3D/Afín/Sin RAW)
        row_sc = QHBoxLayout()
        row_sc.setContentsMargins(0, 0, 0, 0)
        self.dsp_smin = QDoubleSpinBox()
        self.dsp_smin.setRange(0.20, 2.00)
        self.dsp_smin.setSingleStep(0.02)
        self.dsp_smin.setValue(0.88)
        self.dsp_smin.setMaximumWidth(64)
        self.dsp_smax = QDoubleSpinBox()
        self.dsp_smax.setRange(0.30, 3.00)
        self.dsp_smax.setSingleStep(0.02)
        self.dsp_smax.setValue(1.02)
        self.dsp_smax.setMaximumWidth(64)
        self.dsp_sstep = QDoubleSpinBox()
        self.dsp_sstep.setRange(0.01, 0.20)
        self.dsp_sstep.setSingleStep(0.01)
        self.dsp_sstep.setValue(0.02)
        self.dsp_sstep.setMaximumWidth(60)
        row_sc.addWidget(QLabel("Min"))
        row_sc.addWidget(self.dsp_smin)
        row_sc.addWidget(QLabel("Max"))
        row_sc.addWidget(self.dsp_smax)
        row_sc.addWidget(QLabel("Step"))
        row_sc.addWidget(self.dsp_sstep)
        self.w_2d_sc = QWidget()
        self.w_2d_sc.setLayout(row_sc)
        self.lbl_2d_sc = QLabel("2D Scale:")
        f_adv.addRow(self.lbl_2d_sc, self.w_2d_sc)

        row_mrg = QHBoxLayout()
        row_mrg.setContentsMargins(0, 0, 0, 0)
        self.spn_margin = QSpinBox()
        self.spn_margin.setRange(100, 2000)
        self.spn_margin.setSingleStep(100)
        self.spn_margin.setValue(900)
        self.spn_margin.setMaximumWidth(78)
        self.spn_radius = QSpinBox()
        self.spn_radius.setRange(4, 40)
        self.spn_radius.setValue(10)
        self.spn_radius.setMaximumWidth(64)
        row_mrg.addWidget(QLabel("Margin"))
        row_mrg.addWidget(self.spn_margin)
        row_mrg.addWidget(QLabel("Radius"))
        row_mrg.addWidget(self.spn_radius)
        self.w_2d_mrg = QWidget()
        self.w_2d_mrg.setLayout(row_mrg)
        self.lbl_2d_mrg = QLabel("2D Search:")
        f_adv.addRow(self.lbl_2d_mrg, self.w_2d_mrg)

        self.dsp_fine_res = QDoubleSpinBox()
        self.dsp_fine_res.setRange(0.30, 1.00)
        self.dsp_fine_res.setSingleStep(0.05)
        self.dsp_fine_res.setValue(0.50)
        self.dsp_fine_res.setToolTip("Reference scale cap (640x360 thumbnails are always processed at native resolution).")
        f_adv.addRow("Ref cap:", self.dsp_fine_res)

        self.chk_color_zncc = QCheckBox("Adaptive Y / RGB channel (4:2:0 optimal)")
        self.chk_color_zncc.setChecked(True)
        self.chk_color_zncc.setToolTip("Uses pure luminance Y if match >=0.990 (no 4:2:0 bias and 3x faster), or per-channel RGB when lighting tints exist.")
        f_adv.addRow("", self.chk_color_zncc)

        self.chk_clahe = QCheckBox("Compensate harsh shadows (CLAHE)")
        self.chk_clahe.stateChanged.connect(lambda _: self._refresh_preview_current_frame())
        f_adv.addRow("", self.chk_clahe)

        if self.hw.cuda_available:
            gpu_lbl = f"Accelerate 2D/AI with NVIDIA CUDA ({self.hw.gpu_name})"
            gpu_tip = "Uses PyTorch CUDA for Copy 2D template matching and No-RAW AI Pose (GN-IC reference tracking always uses fast multi-core CPU SIMD)."
        elif self.hw.gpu_name and self.hw.nvenc_available:
            gpu_lbl = "PyTorch CUDA unavailable (NVENC active on GPU)"
            gpu_tip = (
                f"{self.hw.gpu_name} is already active via FFmpeg NVENC for MP4 rendering. "
                f"Reference tracking (GN-IC) runs on optimized multi-core CPU ({self.hw.cpu_cores} threads). "
                "PyTorch CUDA is optional (only for Copy 2D & No-RAW AI Pose)."
            )
        elif self.hw.gpu_name:
            gpu_lbl = f"PyTorch CUDA unavailable ({self.hw.gpu_name} — CPU PyTorch)"
            gpu_tip = "Install a CUDA-enabled PyTorch wheel to accelerate Copy 2D and No-RAW AI Pose."
        else:
            gpu_lbl = "NVIDIA GPU (CUDA) not detected"
            gpu_tip = "No CUDA-capable NVIDIA GPU was detected."
        self.chk_gpu = QCheckBox(gpu_lbl)
        self.chk_gpu.setChecked(self.hw.cuda_available)
        self.chk_gpu.setEnabled(self.hw.cuda_available)
        self.chk_gpu.setToolTip(gpu_tip)
        f_adv.addRow("", self.chk_gpu)

        row_rng = QHBoxLayout()
        row_rng.setContentsMargins(0, 0, 0, 0)
        self.spn_fstart = QSpinBox()
        self.spn_fstart.setRange(0, 999999)
        self.spn_fstart.setValue(0)
        self.spn_fstart.setMaximumWidth(72)
        self.spn_fend = QSpinBox()
        self.spn_fend.setRange(-1, 999999)
        self.spn_fend.setValue(-1)
        self.spn_fend.setMaximumWidth(72)
        btn_use_sel = QPushButton("Use [In-Out]")
        btn_use_sel.clicked.connect(self._copy_selection_to_range)
        row_rng.addWidget(self.spn_fstart)
        row_rng.addWidget(QLabel("to"))
        row_rng.addWidget(self.spn_fend)
        row_rng.addWidget(btn_use_sel)
        w_rng = QWidget()
        w_rng.setLayout(row_rng)
        f_adv.addRow("Range (-1=end):", w_rng)

        left_layout.addWidget(self.adv_panel)
        left_layout.addStretch(1)

        splitter.addWidget(left_scroll)

        # ---- Panel Derecho (Mini-Editor + Tabs inferiores) ----
        right_widget = QWidget()
        right_layout = QVBoxLayout(right_widget)
        right_layout.setContentsMargins(4, 0, 0, 0)
        right_layout.setSpacing(6)

        # Controles de vista previa
        view_bar = QHBoxLayout()
        view_bar.addWidget(QLabel("View:"))
        self.cmb_view = QComboBox()
        for k, label in VIEW_MODES:
            self.cmb_view.addItem(label, k)
        self.cmb_view.currentIndexChanged.connect(lambda _: self._refresh_preview_current_frame())
        view_bar.addWidget(self.cmb_view)

        view_bar.addWidget(QLabel("Ref Opacity:"))
        self.sld_opacity = QSlider(Qt.Horizontal)
        self.sld_opacity.setRange(0, 100)
        self.sld_opacity.setValue(50)
        self.sld_opacity.setMaximumWidth(130)
        self.sld_opacity.valueChanged.connect(lambda _: self._refresh_preview_current_frame())
        view_bar.addWidget(self.sld_opacity)

        view_bar.addStretch(1)
        self.lbl_sel_range = QLabel("Range: none  |  Shortcuts: Space, ←/→, I/O")
        self.lbl_sel_range.setStyleSheet("color: #79c0ff; font-size: 11px;")
        view_bar.addWidget(self.lbl_sel_range)
        right_layout.addLayout(view_bar)

        # Visor
        self.preview = VideoPreviewWidget()
        right_layout.addWidget(self.preview, stretch=3)

        # Barra de transporte
        trans_bar = QHBoxLayout()
        self.btn_play = QPushButton("▶ Play")
        self.btn_play.setFixedWidth(76)
        self.btn_play.clicked.connect(self._toggle_play)
        trans_bar.addWidget(self.btn_play)

        btn_prev = QPushButton("◀ -1F")
        btn_prev.clicked.connect(lambda: self._step_frame(-1))
        btn_next = QPushButton("+1F ▶")
        btn_next.clicked.connect(lambda: self._step_frame(1))
        trans_bar.addWidget(btn_prev)
        trans_bar.addWidget(btn_next)

        self.spn_cur_frame = QSpinBox()
        self.spn_cur_frame.setRange(0, 999999)
        self.spn_cur_frame.setPrefix("Frame ")
        self.spn_cur_frame.valueChanged.connect(self._on_spin_frame_changed)
        trans_bar.addWidget(self.spn_cur_frame)

        btn_in = QPushButton("[ In")
        btn_in.clicked.connect(self._mark_in)
        btn_out = QPushButton("Out ]")
        btn_out.clicked.connect(self._mark_out)
        btn_clr_sel = QPushButton("Clear")
        btn_clr_sel.clicked.connect(self._clear_selection)
        btn_next_bad = QPushButton("⚠ Next low-conf")
        btn_next_bad.clicked.connect(self._jump_next_bad_frame)

        trans_bar.addWidget(btn_in)
        trans_bar.addWidget(btn_out)
        trans_bar.addWidget(btn_clr_sel)
        trans_bar.addWidget(btn_next_bad)
        trans_bar.addStretch(1)
        right_layout.addLayout(trans_bar)

        # Timeline + Gráfica de confianza
        self.timeline = ConfidenceTimeline()
        self.timeline.frame_changed.connect(self._on_timeline_scrub)
        right_layout.addWidget(self.timeline)

        # Barra de progreso
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        prog_row.addWidget(self.progress_bar, stretch=1)
        self.lbl_status = QLabel("Ready")
        self.lbl_status.setMinimumWidth(280)
        prog_row.addWidget(self.lbl_status)
        right_layout.addLayout(prog_row)

        # Pestañas inferiores
        tabs = QTabWidget()
        tabs.setMaximumHeight(235)
        right_layout.addWidget(tabs, stretch=1)

        # Tab 1: Limpieza y Exportación
        tab_exp = QWidget()
        exp_layout = QHBoxLayout(tab_exp)

        g_clean = QGroupBox("Smoothing & Repair (live, no reprocessing)")
        cl_lay = QVBoxLayout(g_clean)

        r_c0 = QHBoxLayout()
        r_c0.addWidget(QLabel("Profile:"))
        self.cmb_smooth = QComboBox()
        for k, (lbl, _) in SMOOTH_PRESETS.items():
            self.cmb_smooth.addItem(lbl, k)
        self.cmb_smooth.setCurrentIndex(self.cmb_smooth.findData("auto"))
        self.cmb_smooth.currentIndexChanged.connect(self._on_tab_smooth_changed)
        r_c0.addWidget(self.cmb_smooth, stretch=1)
        cl_lay.addLayout(r_c0)

        self.w_custom_smooth = QWidget()
        r_c1 = QHBoxLayout(self.w_custom_smooth)
        r_c1.setContentsMargins(0, 0, 0, 0)
        r_c1.addWidget(QLabel("Median:"))
        self.cmb_median = QComboBox()
        for val, txt in [(0, "Off"), (3, "3 frames"), (5, "5 frames"), (7, "7 frames")]:
            self.cmb_median.addItem(txt, val)
        r_c1.addWidget(self.cmb_median)
        r_c1.addWidget(QLabel("Savitzky-Golay:"))
        self.cmb_savgol = QComboBox()
        for val, txt in [(0, "Off"), (5, "5 (soft)"), (7, "7"), (9, "9 (medium)"), (11, "11"), (15, "15 (strong)")]:
            self.cmb_savgol.addItem(txt, val)
        self.cmb_savgol.setCurrentIndex(3)
        r_c1.addWidget(self.cmb_savgol)
        cl_lay.addWidget(self.w_custom_smooth)

        r_c2 = QHBoxLayout()
        r_c2.addWidget(QLabel("Threshold:"))
        self.chk_auto_conf = QCheckBox("Auto")
        self.chk_auto_conf.setChecked(True)
        self.chk_auto_conf.setToolTip("Automatically computes the confidence threshold from the map's median and ZNCC spread.")
        self.chk_auto_conf.toggled.connect(self._on_auto_conf_toggled)
        r_c2.addWidget(self.chk_auto_conf)
        self.dsp_conf = QDoubleSpinBox()
        self.dsp_conf.setRange(0.05, 0.95)
        self.dsp_conf.setSingleStep(0.05)
        self.dsp_conf.setValue(0.45)
        self.dsp_conf.setEnabled(False)
        self.dsp_conf.valueChanged.connect(lambda v: self.timeline.set_threshold(v))
        r_c2.addWidget(self.dsp_conf)

        self.chk_respect_cuts = QCheckBox("Respect cuts")
        self.chk_respect_cuts.setChecked(True)
        self.chk_respect_cuts.setToolTip("Detects camera cuts and smooths each shot separately.")
        r_c2.addWidget(self.chk_respect_cuts)

        self.chk_autorepair = QCheckBox("Auto-repair")
        self.chk_autorepair.setChecked(True)
        self.chk_autorepair.setToolTip("Repairs low-confidence frames or when the coach leaves the frame.")
        r_c2.addWidget(self.chk_autorepair)
        cl_lay.addLayout(r_c2)

        r_c3 = QHBoxLayout()
        btn_apply_sm = QPushButton("Apply smoothing")
        btn_apply_sm.setToolTip("Recalculates from raw data (does not accumulate double smoothing).")
        btn_apply_sm.clicked.connect(self._apply_smoothing_live)
        btn_auto_fix = QPushButton("Repair only")
        btn_auto_fix.clicked.connect(self._repair_bad_frames_live)
        btn_interp_sel = QPushButton("Interpolate [In-Out]")
        btn_interp_sel.clicked.connect(self._interpolate_selection_live)
        btn_reset_kf = QPushButton("Raw")
        btn_reset_kf.clicked.connect(self._reset_keyframes_live)
        r_c3.addWidget(btn_apply_sm)
        r_c3.addWidget(btn_auto_fix)
        r_c3.addWidget(btn_interp_sel)
        r_c3.addWidget(btn_reset_kf)
        cl_lay.addLayout(r_c3)

        exp_layout.addWidget(g_clean, stretch=1)

        # Sub-grupo Exportación AE y Video
        g_out = QGroupBox("Export to After Effects / Video")
        out_lay = QVBoxLayout(g_out)

        r_o1 = QHBoxLayout()
        r_o1.addWidget(QLabel("AE Format:"))
        self.cmb_ae_lang = QComboBox()
        self.cmb_ae_lang.addItem("English (AE 8.0 — Corner Pin)", "en")
        self.cmb_ae_lang.addItem("Spanish (AE 9.0 — Posicionar bordes)", "es")
        r_o1.addWidget(self.cmb_ae_lang, stretch=1)
        self.chk_nvenc = QCheckBox("NVENC")
        self.chk_nvenc.setChecked(self.hw.nvenc_available)
        if self.hw.nvenc_available:
            self.chk_nvenc.setToolTip(f"Hardware H.264 GPU encoding active ({self.hw.gpu_name or 'NVIDIA'} via FFmpeg h264_nvenc).")
        else:
            self.chk_nvenc.setToolTip("FFmpeg h264_nvenc not detected; will render using CPU libx264.")
        r_o1.addWidget(self.chk_nvenc)
        out_lay.addLayout(r_o1)

        self.chk_ae_neg_x = QCheckBox("Negative X Scale in AE (if your RAW in AE is unflipped)")
        self.chk_ae_neg_x.setToolTip("Exports negative X Scale (-%) to automatically flip the RAW when pasted.")
        out_lay.addWidget(self.chk_ae_neg_x)

        self.lbl_ae_hint = QLabel("No keyframes computed yet.")
        self.lbl_ae_hint.setStyleSheet("color: #f0c674;")
        out_lay.addWidget(self.lbl_ae_hint)

        r_o2 = QHBoxLayout()
        btn_clip = QPushButton("📋 Copy to Clipboard")
        btn_clip.setObjectName("SuccessBtn")
        btn_clip.clicked.connect(self._copy_ae_clipboard)
        btn_txt = QPushButton(".TXT")
        btn_txt.clicked.connect(self._export_ae_txt)
        btn_jsx = QPushButton(".JSX")
        btn_jsx.clicked.connect(self._export_ae_jsx)
        btn_vid = QPushButton("Video")
        btn_vid.clicked.connect(self._export_video_dialog)
        btn_all = QPushButton("Save All")
        btn_all.setObjectName("PrimaryBtn")
        btn_all.setToolTip("Saves .TXT + .JSX + .MP4 in a single step.")
        btn_all.clicked.connect(self._export_all_dialog)
        r_o2.addWidget(btn_clip)
        r_o2.addWidget(btn_txt)
        r_o2.addWidget(btn_jsx)
        r_o2.addWidget(btn_vid)
        r_o2.addWidget(btn_all)
        out_lay.addLayout(r_o2)

        exp_layout.addWidget(g_out, stretch=1)
        tabs.addTab(tab_exp, "Cleanup & AE Export")

        # Tab 2: Cola de Tareas
        tab_q = QWidget()
        q_lay = QVBoxLayout(tab_q)
        self.tbl_queue = QTableWidget(0, 4)
        self.tbl_queue.setHorizontalHeaderLabels(["Job", "Mode", "Auto Output", "Status"])
        self.tbl_queue.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.tbl_queue.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl_queue.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.tbl_queue.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        q_lay.addWidget(self.tbl_queue)

        q_btns = QHBoxLayout()
        self.btn_run_queue = QPushButton("▶ Run Queue")
        self.btn_run_queue.setObjectName("PrimaryBtn")
        self.btn_run_queue.clicked.connect(self._start_queue)
        btn_rem_q = QPushButton("Remove")
        btn_rem_q.clicked.connect(self._remove_queue_item)
        btn_clr_q = QPushButton("Clear completed")
        btn_clr_q.clicked.connect(self._clear_done_queue)
        btn_load_q = QPushButton("Load into editor")
        btn_load_q.clicked.connect(self._load_selected_queue_result)
        q_btns.addWidget(self.btn_run_queue)
        q_btns.addWidget(btn_load_q)
        q_btns.addWidget(btn_rem_q)
        q_btns.addWidget(btn_clr_q)
        q_btns.addStretch(1)
        q_lay.addLayout(q_btns)
        tabs.addTab(tab_q, "Task Queue (0)")
        self.tabs = tabs

        # Tab 3: Registro
        tab_log = QWidget()
        l_lay = QVBoxLayout(tab_log)
        self.txt_log = QTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setStyleSheet("font-family: Consolas, monospace; font-size: 11px;")
        l_lay.addWidget(self.txt_log)
        tabs.addTab(tab_log, "Log")

        splitter.addWidget(right_widget)
        splitter.setSizes([455, 965])
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)

    def _file_row(self, label: str, edit: QLineEdit, slot, label_w: int = 78):
        row = QHBoxLayout()
        if label_w > 0:
            lbl = QLabel(label)
            lbl.setFixedWidth(label_w)
            row.addWidget(lbl)
        row.addWidget(edit, stretch=1)
        btn = QPushButton("...")
        btn.setFixedWidth(32)
        btn.clicked.connect(slot)
        row.addWidget(btn)
        return row

    def _toggle_advanced(self, checked: bool):
        self.adv_panel.setVisible(checked)
        self.btn_toggle_adv.setArrowType(Qt.DownArrow if checked else Qt.RightArrow)

    # -------------------- Utilidades y estado --------------------

    def _log(self, msg: str):
        self.txt_log.append(msg)

    def _set_busy(self, busy: bool):
        self.btn_run.setEnabled(not busy)
        self.btn_reprocess.setEnabled(not busy)
        self.btn_detect_sync.setEnabled(not busy and self.cmb_mode.currentData() != "stabilize_2d_noraw")
        self.btn_run_queue.setEnabled(not busy)
        self.btn_stop.setEnabled(busy)

    def _on_quick_smooth_changed(self):
        key = self.cmb_smooth_quick.currentData()
        self.cmb_smooth.blockSignals(True)
        idx = self.cmb_smooth.findData(key)
        if idx >= 0:
            self.cmb_smooth.setCurrentIndex(idx)
        self.cmb_smooth.blockSignals(False)
        self._update_smooth_ui()

    def _on_tab_smooth_changed(self):
        key = self.cmb_smooth.currentData()
        self.cmb_smooth_quick.blockSignals(True)
        idx = self.cmb_smooth_quick.findData(key)
        if idx >= 0:
            self.cmb_smooth_quick.setCurrentIndex(idx)
        self.cmb_smooth_quick.blockSignals(False)
        self._update_smooth_ui()

    def _update_smooth_ui(self):
        is_custom = self.cmb_smooth.currentData() == "custom"
        self.w_custom_smooth.setVisible(is_custom)

    def _on_alpha_edge_changed(self):
        if self.current_result is None or self.active_worker is not None:
            return
        mode = self.cmb_alpha_edge.currentData()
        vpath = self.current_result.video_target_path
        supported, _ = target_supports_edge_mitigation(vpath) if vpath else (False, "")
        if mode != "off" and not supported:
            self._log("Alpha edge mode applies only to native-alpha or cutout coach targets (.mov / alpha .webm / cutout .mp4).")
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            if mode != "off" and self.current_result.alpha_edge_cache is None:
                self.lbl_status.setText("Scanning alpha borders...")
                QApplication.processEvents()
            apply_alpha_edge_mitigation(
                self.current_result,
                mode=mode,
                cuts=(None if self.chk_respect_cuts.isChecked() else []),
                log_cb=self._log,
            )
        finally:
            QApplication.restoreOverrideCursor()
        self._load_result_into_editor(self.current_result)

    def _on_auto_conf_toggled(self, checked: bool):
        self.dsp_conf.setEnabled(not checked)
        if checked and self.current_result is not None and len(self.current_result.confidences) > 0:
            eff = compute_auto_conf_threshold(
                self.current_result.confidences,
                self.current_result.visibilities,
                default=self.dsp_conf.value(),
            )
            self.dsp_conf.blockSignals(True)
            self.dsp_conf.setValue(eff)
            self.dsp_conf.blockSignals(False)
            self.timeline.set_threshold(eff)

    def _update_mode_ui(self):
        mode = self.cmb_mode.currentData()
        is_2d_sobel = mode == "copy_2d"
        is_gn = mode in ("stabilize_auto", "stabilize_3d", "stabilize_affine", "stabilize_2d_ref")
        is_noraw = mode == "stabilize_2d_noraw"

        self.w_2d_sc.setVisible(is_2d_sobel)
        self.lbl_2d_sc.setVisible(is_2d_sobel)
        self.w_2d_mrg.setVisible(is_2d_sobel)
        self.lbl_2d_mrg.setVisible(is_2d_sobel)
        self.chk_color_zncc.setVisible(is_gn)

        self.cmb_noraw.setVisible(is_noraw)
        self.lbl_noraw.setVisible(is_noraw)
        self.cmb_noraw_scale.setVisible(is_noraw)
        self.lbl_noraw_scale.setVisible(is_noraw)

        self.ed_ref.setEnabled(not is_noraw)
        self.chk_auto_sync.setVisible(not is_noraw)
        self.w_sync_row.setEnabled(not is_noraw)
        self.btn_detect_sync.setEnabled(not is_noraw and self.active_worker is None)
        self.chk_flip_h.setVisible(not is_noraw)

        if mode == "copy_2d":
            idx = self.cmb_view.findData("overlay")
            if idx >= 0:
                self.cmb_view.setCurrentIndex(idx)
        else:
            idx = self.cmb_view.findData("stabilized")
            if idx >= 0:
                self.cmb_view.setCurrentIndex(idx)

        self.chk_ae_neg_x.setVisible(mode == "copy_2d")
        self.chk_ae_neg_x.setChecked(self.chk_flip_h.isChecked() if mode == "copy_2d" else False)
        self._update_auto_info()
        self._refresh_preview_current_frame()

    def _on_flip_changed(self):
        if self.cmb_mode.currentData() == "copy_2d":
            self.chk_ae_neg_x.setChecked(self.chk_flip_h.isChecked())
        self._refresh_preview_current_frame()

    def _browse_target(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select Target Video (HD)", "", VIDEO_FILTER)
        if p:
            self._load_target_path(p)

    def _load_target_path(self, p: str):
        self.ed_target.setText(p)
        try:
            self.meta_target = probe_video(p)
            self._target_has_alpha = has_alpha_channel(p)
            self._reset_sync_for_new_pair()
            a_msg = ", native alpha" if self._target_has_alpha else ""
            self._log(
                f"Target loaded: {os.path.basename(p)} "
                f"({self.meta_target.width}x{self.meta_target.height} @ {self.meta_target.fps:.2f} fps, {self.meta_target.frame_count} frames{a_msg})"
            )
            self.timeline.set_data(max(1, self.meta_target.frame_count), None, self.dsp_conf.value())
            self.spn_cur_frame.setMaximum(max(0, self.meta_target.frame_count - 1))
            self._update_auto_info()
            self._refresh_preview_current_frame()
        except Exception as e:
            QMessageBox.warning(self, "Error opening video", str(e))

    def _browse_ref(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select Reference Video (Thumbnail / RAW)", "", VIDEO_FILTER)
        if p:
            self._load_ref_path(p)

    def _effective_mask_mode(self) -> str:
        sel = self.cmb_mask.currentData()
        if sel == "auto":
            return self._detected_ref_mask or "auto_black"
        return sel

    def _on_mask_mode_changed(self):
        self._update_auto_info()
        self._refresh_preview_current_frame()

    def _on_ref_text_changed(self, txt: str):
        if not txt.strip() and self.meta_ref is not None:
            self.meta_ref = None
            self._detected_ref_mask = "auto_black"
            self._detected_ref_mask_desc = ""
            self._update_auto_info()
            self._refresh_preview_current_frame()

    def _load_ref_path(self, p: str):
        self.ed_ref.setText(p)
        try:
            self.meta_ref = probe_video(p)
            self._reset_sync_for_new_pair()
            self._log(
                f"Reference loaded: {os.path.basename(p)} "
                f"({self.meta_ref.width}x{self.meta_ref.height} @ {self.meta_ref.fps:.2f} fps, {self.meta_ref.frame_count} frames)"
            )
            det_mode, det_desc = detect_reference_mask_mode(p, self.meta_ref)
            self._detected_ref_mask = det_mode
            self._detected_ref_mask_desc = det_desc
            cur_sel = self.cmb_mask.currentData()
            # Reset stale manual packed_2_3 / mismatched mask back to auto when loading a new reference
            if cur_sel != "external_alpha" and cur_sel != "auto" and cur_sel != det_mode:
                idx_a = self.cmb_mask.findData("auto")
                if idx_a >= 0:
                    self.cmb_mask.blockSignals(True)
                    self.cmb_mask.setCurrentIndex(idx_a)
                    self.cmb_mask.blockSignals(False)
            if det_mode == "packed_2_3":
                if self.cmb_mode.currentData() not in ("stabilize_auto", "stabilize_3d", "stabilize_affine", "stabilize_2d_ref"):
                    idx_md = self.cmb_mode.findData("stabilize_auto")
                    if idx_md >= 0:
                        self.cmb_mode.setCurrentIndex(idx_md)
            self._log(f"Reference mask auto-detected: {det_desc} ({det_mode}).")
            self._update_auto_info()
            self._refresh_preview_current_frame()
        except Exception as e:
            QMessageBox.warning(self, "Error opening reference", str(e))

    def _reset_sync_for_new_pair(self):
        self._updating_sync_programmatically = True
        self.dsp_start_target.setValue(0.0)
        self.dsp_start_ref.setValue(0.0)
        self._updating_sync_programmatically = False
        self.chk_auto_sync.setChecked(True)

    def _update_auto_info(self):
        parts = []
        if self.meta_target:
            a_tag = ", native alpha" if self._target_has_alpha else ""
            parts.append(f"HD: {self.meta_target.width}×{self.meta_target.height} ({self.meta_target.frame_count}F{a_tag})")
        if self.meta_ref:
            short_lbl = {
                "packed_2_3": "2/3+1/3",
                "auto_black": "black bg",
                "chroma_green": "green chroma",
                "chroma_cyan": "cyan chroma",
                "mov_alpha": "native alpha",
                "external_alpha": "ext alpha",
            }
            eff = self._effective_mask_mode()
            tag = short_lbl.get(eff, eff)
            vt = self.ed_target.text().strip()
            vr = self.ed_ref.text().strip()
            if (
                self.cmb_mask.currentData() == "auto"
                and vt and vr and os.path.exists(vt) and os.path.exists(vr)
                and (not looks_like_reference_video(vr, self.meta_ref))
                and looks_like_reference_video(vt, self.meta_target)
            ):
                t_m, _ = detect_reference_mask_mode(vt, self.meta_target)
                mask_tag = f"Auto→Target {short_lbl.get(t_m, t_m)} (inv)"
            else:
                mask_tag = f"Auto→{tag}" if self.cmb_mask.currentData() == "auto" else tag
            parts.append(f"Ref: {self.meta_ref.width}×{self.meta_ref.height} ({self.meta_ref.frame_count}F, {mask_tag})")
        if self.meta_target and not self.meta_ref:
            if self.cmb_mode.currentData() == "stabilize_auto":
                parts.append("Auto → No-RAW (add Ref for pixel-perfect 2D/3D)")
        if self.meta_target and self.meta_ref and abs(self.meta_target.fps - self.meta_ref.fps) < 0.1:
            df = self.meta_target.frame_count - self.meta_ref.frame_count
            parts.append(f"Δ={df:+d}F")
        if parts:
            self.lbl_auto_info.setText("  |  ".join(parts))
            self.lbl_auto_info.setStyleSheet("color: #7ee787; font-size: 11px;")
        else:
            self.lbl_auto_info.setText("Everything is automatic: drop 1 video (No-RAW) or 2 videos (Target + Ref).")
            self.lbl_auto_info.setStyleSheet("color: #8c96a8; font-size: 11px;")

    def _browse_ext_mask(self):
        p, _ = QFileDialog.getOpenFileName(self, "Select Mask Video", "", VIDEO_FILTER)
        if p:
            self.ed_ext_mask.setText(p)
            idx = self.cmb_mask.findData("external_alpha")
            if idx >= 0:
                self.cmb_mask.setCurrentIndex(idx)
            self._refresh_preview_current_frame()

    # -------------------- Reset Auto --------------------

    def _reset_to_auto(self):
        for cmb, val in [
            (self.cmb_mode, "stabilize_auto"),
            (self.cmb_mask, "auto"),
            (self.cmb_smooth_quick, "auto"),
            (self.cmb_smooth, "auto"),
            (self.cmb_alpha_edge, "off"),
            (self.cmb_median, 0),
            (self.cmb_savgol, 0),
            (self.cmb_noraw, "floor"),
            (self.cmb_noraw_scale, "hybrid"),
        ]:
            idx = cmb.findData(val)
            if idx >= 0:
                cmb.setCurrentIndex(idx)
        self.chk_auto_sync.setChecked(True)
        self.chk_auto_conf.setChecked(True)
        self.chk_color_zncc.setChecked(True)
        self.chk_clahe.setChecked(False)
        self.chk_flip_h.setChecked(False)
        self.chk_flip_v.setChecked(False)
        self.chk_autorepair.setChecked(True)
        self.chk_respect_cuts.setChecked(True)
        self.dsp_fine_res.setValue(0.50)
        self.dsp_conf.setValue(0.45)
        self.spn_black.setValue(15)
        self.dsp_sync_anchor.setValue(20.0)
        self.dsp_sync_range.setValue(20.0)
        self.dsp_smin.setValue(0.88)
        self.dsp_smax.setValue(1.02)
        self.dsp_sstep.setValue(0.02)
        self.spn_margin.setValue(900)
        self.spn_radius.setValue(10)
        self._update_mode_ui()
        self._update_smooth_ui()
        self._update_auto_info()
        self._refresh_preview_current_frame()
        self._log("Settings restored to full Auto mode.")

    # -------------------- Construcción de JobConfig --------------------

    def _build_job_config(self, frame_start: Optional[int] = None, frame_end: Optional[int] = None, allow_auto_sync: bool = True) -> JobConfig:
        fs = self.spn_fstart.value() if frame_start is None else frame_start
        vr = self.ed_ref.text().strip()
        sel_mask = self.cmb_mask.currentData()
        return JobConfig(
            mode=self.cmb_mode.currentData(),
            video_target=self.ed_target.text().strip(),
            video_ref=vr,
            video_ext_mask=self.ed_ext_mask.text().strip(),
            mask_mode=("auto" if sel_mask == "auto" else sel_mask),
            flip_ref_h=self.chk_flip_h.isChecked(),
            flip_ref_v=self.chk_flip_v.isChecked(),
            auto_sync=(allow_auto_sync and self.chk_auto_sync.isChecked() and fs == 0 and bool(vr)),
            sync_anchor_sec=self.dsp_sync_anchor.value(),
            sync_range_sec=self.dsp_sync_range.value(),
            start_target_sec=self.dsp_start_target.value(),
            start_ref_sec=self.dsp_start_ref.value(),
            frame_start=fs,
            frame_end=self.spn_fend.value() if frame_end is None else frame_end,
            scale_min=self.dsp_smin.value(),
            scale_max=self.dsp_smax.value(),
            scale_step=self.dsp_sstep.value(),
            search_margin=self.spn_margin.value(),
            fine_res=self.dsp_fine_res.value(),
            fine_radius=self.spn_radius.value(),
            black_threshold=self.spn_black.value(),
            conf_threshold=self.dsp_conf.value(),
            auto_conf=self.chk_auto_conf.isChecked(),
            use_clahe=self.chk_clahe.isChecked(),
            color_zncc=self.chk_color_zncc.isChecked(),
            use_gpu=self.chk_gpu.isChecked(),
            noraw_anchor=self.cmb_noraw.currentData(),
            noraw_scale_mode=self.cmb_noraw_scale.currentData(),
            smooth_preset=self.cmb_smooth.currentData(),
            median_win=self.cmb_median.currentData(),
            savgol_win=self.cmb_savgol.currentData(),
            respect_cuts=self.chk_respect_cuts.isChecked(),
            auto_repair_bad=self.chk_autorepair.isChecked(),
            alpha_edge_mode=self.cmb_alpha_edge.currentData(),
            ae_lang=self.cmb_ae_lang.currentData(),
            use_nvenc=self.chk_nvenc.isChecked(),
        )

    def _validate_inputs(self, cfg: JobConfig) -> bool:
        if not cfg.video_target or not os.path.exists(cfg.video_target):
            QMessageBox.warning(self, "Missing file", "Please select a Target Video (HD) first.")
            return False
        if cfg.video_ref and not os.path.exists(cfg.video_ref):
            QMessageBox.warning(self, "Missing file", "The selected Reference Video does not exist.")
            return False
        if cfg.mode not in ("stabilize_auto", "stabilize_2d_noraw") and not cfg.video_ref:
            QMessageBox.warning(self, "Missing file", "This mode requires a reference Thumbnail or RAW video.")
            return False
        return True

    # -------------------- Sincronización --------------------

    def _nudge_sync(self, delta_frames: int):
        fps = self.meta_target.fps if self.meta_target else 25.0
        new_val = max(0.0, self.dsp_start_target.value() + delta_frames / fps)
        self.dsp_start_target.setValue(new_val)

    def _on_sync_changed(self):
        if not self._updating_sync_programmatically:
            # Si el usuario ajustó el desfase a mano, no sobrescribirlo al procesar
            self.chk_auto_sync.setChecked(False)
        self._refresh_preview_current_frame()

    def _start_sync_detection(self):
        vt = self.ed_target.text().strip()
        vr = self.ed_ref.text().strip()
        if not vt or not vr or not os.path.exists(vt) or not os.path.exists(vr):
            QMessageBox.warning(self, "Missing videos", "Please load both the target and reference videos first.")
            return
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.lbl_status.setText("Detecting offset...")
        sel_m = self.cmb_mask.currentData()
        w = SyncWorker(
            vt, vr, ("auto" if sel_m == "auto" else sel_m),
            self.dsp_sync_anchor.value(), self.dsp_sync_range.value(),
            self.chk_clahe.isChecked(),
            flip_ref_h=self.chk_flip_h.isChecked(),
            flip_ref_v=self.chk_flip_v.isChecked(),
        )
        w.progress.connect(lambda c, t: self.progress_bar.setValue(int(100 * c / max(t, 1))))
        w.log_msg.connect(self._log)
        w.finished_sync.connect(self._on_sync_finished)
        w.failed.connect(self._on_worker_failed)
        self.active_worker = w
        w.start()

    def _on_sync_finished(self, ini_t: float, ini_r: float, score: int):
        self._set_busy(False)
        self.active_worker = None
        self._updating_sync_programmatically = True
        self.dsp_start_target.setValue(ini_t)
        self.dsp_start_ref.setValue(ini_r)
        self._updating_sync_programmatically = False
        self.chk_auto_sync.setChecked(False)
        fps = self.meta_target.fps if self.meta_target else 25.0
        f_off = int(round((ini_t - ini_r) * fps))
        self.lbl_status.setText(f"Offset ready: {f_off:+d}F ({score} inliers)")
        idx = self.cmb_view.findData("sync_overlay")
        if idx >= 0:
            self.cmb_view.setCurrentIndex(idx)
        self._refresh_preview_current_frame()

    # -------------------- Procesamiento --------------------

    def _start_processing(self):
        cfg = self._build_job_config(allow_auto_sync=True)
        if not self._validate_inputs(cfg):
            return
        self._reprocess_slice = None
        self._launch_track_worker(cfg)

    def _reprocess_selected_slice(self):
        if self.current_result is None or self._sel_in < 0 or self._sel_out < self._sel_in:
            QMessageBox.information(self, "Range required", "Mark [In] and [Out] on the timeline first.")
            return
        cfg = self._build_job_config(frame_start=self._sel_in, frame_end=self._sel_out, allow_auto_sync=False)
        if cfg.mode == "stabilize_auto":
            cfg.mode = "stabilize_2d_ref" if self.current_result.kind == "transform_2d" else "stabilize_3d"
        if not self._validate_inputs(cfg):
            return
        self._reprocess_slice = (self._sel_in, self._sel_out)
        self._log(f"Reprocessing range [{self._sel_in} .. {self._sel_out}] only...")
        self._launch_track_worker(cfg)

    def _launch_track_worker(self, cfg: JobConfig):
        self._stop_play()
        self._last_live_preview = None
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self.lbl_status.setText("Starting...")
        w = TrackWorker(cfg)
        w.progress.connect(self._on_worker_progress)
        w.preview_frame.connect(self._on_live_preview)
        w.log_msg.connect(self._log)
        w.finished_result.connect(self._on_track_finished)
        w.failed.connect(self._on_worker_failed)
        self.active_worker = w
        w.start()

    def _on_worker_progress(self, cur: int, tot: int, msg: str):
        self.progress_bar.setValue(int(100 * cur / max(tot, 1)))
        self.lbl_status.setText(msg)

    def _render_live_preview_payload(self, payload, idx: int, conf: float):
        view_mode = self.cmb_view.currentData()
        view_label = self.cmb_view.currentText()
        if not isinstance(payload, dict):
            self.preview.show_bgr_frame(payload, f"Processing frame {idx} | ZNCC: {conf:.3f}")
            return
        estab = payload.get("estab")
        raw_t = payload.get("raw_t", estab)
        ref = payload.get("ref")
        mask = payload.get("mask")
        raw_ref = payload.get("raw_ref", ref)
        raw_mask = payload.get("raw_mask", mask)
        opacity = self.sld_opacity.value() / 100.0
        out = estab
        if view_mode == "mask_check" and raw_mask is not None:
            out = cv2.cvtColor(raw_mask, cv2.COLOR_GRAY2BGR)
        elif view_mode == "sync_overlay" and raw_t is not None and raw_ref is not None and raw_mask is not None:
            g_t = cv2.cvtColor(raw_t, cv2.COLOR_BGR2GRAY)
            g_r = cv2.bitwise_and(cv2.cvtColor(raw_ref, cv2.COLOR_BGR2GRAY), raw_mask)
            out = np.zeros_like(raw_t)
            out[:, :, 0] = g_r
            out[:, :, 2] = g_r
            out[:, :, 1] = g_t
        elif view_mode == "aligned_mg" and estab is not None and ref is not None and mask is not None:
            g_b = cv2.cvtColor(estab, cv2.COLOR_BGR2GRAY)
            g_r = cv2.bitwise_and(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), mask)
            out = np.zeros_like(estab)
            out[:, :, 0] = g_r
            out[:, :, 2] = g_r
            out[:, :, 1] = g_b
        elif view_mode == "diff" and estab is not None and ref is not None:
            out = np.clip(cv2.absdiff(estab, ref).astype(np.float32) * 2.0, 0, 255).astype(np.uint8)
        elif view_mode == "overlay" and estab is not None and ref is not None and mask is not None:
            alpha = (mask.astype(np.float32) / 255.0 * opacity)[:, :, None]
            out = np.clip(ref * alpha + estab * (1.0 - alpha), 0, 255).astype(np.uint8)
        elif view_mode == "stabilized" and estab is not None:
            out = estab
        if out is not None:
            self.preview.show_bgr_frame(out, f"Processing frame {idx} | ZNCC: {conf:.3f} | {view_label}")

    def _on_live_preview(self, img, idx: int, conf: float):
        self._last_live_preview = (img, idx, conf)
        self._render_live_preview_payload(img, idx, conf)

    def _on_track_finished(self, res: TrackResult):
        self._last_live_preview = None
        self._set_busy(False)
        self.active_worker = None
        if self._reprocess_slice is not None and self.current_result is not None and res.kind == self.current_result.kind:
            s, e = self._reprocess_slice
            n_copy = min(res.num_frames, self.current_result.num_frames - s)
            if n_copy > 0:
                self.current_result.raw_data[s : s + n_copy] = res.raw_data[:n_copy]
                self.current_result.data[s : s + n_copy] = res.data[:n_copy]
                self.current_result.pre_edge_data = None
                self.current_result.confidences[s : s + n_copy] = res.confidences[:n_copy]
                if self.current_result.pivots is not None and res.pivots is not None:
                    self.current_result.pivots[s : s + n_copy] = res.pivots[:n_copy]
                if self.current_result.visibilities is not None and res.visibilities is not None:
                    self.current_result.visibilities[s : s + n_copy] = res.visibilities[:n_copy]
                self._log(f"Range [{s}..{s + n_copy - 1}] merged into current keyframes.")
            self._reprocess_slice = None
            self._load_result_into_editor(self.current_result)
        else:
            # Reflejar el desfase auto-detectado en los spinboxes
            self._updating_sync_programmatically = True
            self.dsp_start_target.setValue(res.start_target_sec)
            self.dsp_start_ref.setValue(res.start_ref_sec)
            self._updating_sync_programmatically = False
            if res.sync_score > 0:
                self.chk_auto_sync.setChecked(False)
            self._load_result_into_editor(res)

    def _on_worker_failed(self, err: str):
        self._last_live_preview = None
        self._set_busy(False)
        self.active_worker = None
        self.lbl_status.setText("Error")
        self._log(f"ERROR: {err}")
        QMessageBox.critical(self, "Error", err)

    def _stop_active_worker(self):
        if self.active_worker is not None and hasattr(self.active_worker, "request_stop"):
            self.active_worker.request_stop()
            self.lbl_status.setText("Stopping...")

    def _load_result_into_editor(self, res: TrackResult):
        self.current_result = res
        self.chk_ae_neg_x.setChecked(bool(res.flip_x_scale))
        idx_ae = self.cmb_alpha_edge.findData(getattr(res, "alpha_edge_mode", "off"))
        if idx_ae >= 0 and self.cmb_alpha_edge.currentIndex() != idx_ae:
            self.cmb_alpha_edge.blockSignals(True)
            self.cmb_alpha_edge.setCurrentIndex(idx_ae)
            self.cmb_alpha_edge.blockSignals(False)
        eff_thr = self.dsp_conf.value()
        if res.auto_info and "conf_threshold" in res.auto_info:
            eff_thr = float(res.auto_info["conf_threshold"])
            if self.chk_auto_conf.isChecked():
                self.dsp_conf.blockSignals(True)
                self.dsp_conf.setValue(eff_thr)
                self.dsp_conf.blockSignals(False)
        elif self.chk_auto_conf.isChecked() and len(res.confidences) > 0:
            eff_thr = compute_auto_conf_threshold(res.confidences, res.visibilities, default=eff_thr)
            self.dsp_conf.blockSignals(True)
            self.dsp_conf.setValue(eff_thr)
            self.dsp_conf.blockSignals(False)
        self.timeline.set_data(max(1, res.num_frames), res.confidences, eff_thr)
        self.spn_cur_frame.setMaximum(max(0, res.num_frames - 1))
        self.progress_bar.setValue(100)

        tc = self._format_tc(res.start_frame_ae, res.fps)
        bad_count = int(np.sum(res.confidences < eff_thr)) if len(res.confidences) else 0
        summary = format_auto_summary(res.auto_info)
        edge_sum = str((res.auto_info or {}).get("alpha_edge_summary", "") or "")
        hint = (
            f"Paste in AE at frame {res.start_frame_ae} ({tc} @ {res.fps:.2f} fps) | "
            f"{res.num_frames} frames | {bad_count} low-conf (<{eff_thr:.2f})"
        )
        if edge_sum:
            hint += f" | {edge_sum}"
        self.lbl_ae_hint.setText(hint)
        tip_parts = []
        if summary:
            tip_parts.append(f"Auto-calibration: {summary}")
        if edge_sum:
            tip_parts.append(edge_sum)
        self.lbl_ae_hint.setToolTip("\n".join(tip_parts))
        self.lbl_status.setText(f"Ready: {res.num_frames} frames ({res.mode_name})")
        self._refresh_preview_current_frame()

    def _format_tc(self, frame: int, fps: float) -> str:
        f_int = max(1, int(round(fps)))
        ff = frame % f_int
        tot_s = frame // f_int
        ss = tot_s % 60
        mm = (tot_s // 60) % 60
        hh = tot_s // 3600
        return f"{hh}:{mm:02d}:{ss:02d}:{ff:02d}"

    # -------------------- Mini-Editor & Timeline --------------------

    def _on_timeline_scrub(self, frame_idx: int):
        self.spn_cur_frame.blockSignals(True)
        self.spn_cur_frame.setValue(frame_idx)
        self.spn_cur_frame.blockSignals(False)
        self._refresh_preview_current_frame()

    def _on_spin_frame_changed(self, frame_idx: int):
        self.timeline.set_current_frame(frame_idx, emit=False)
        self._refresh_preview_current_frame()

    def _step_frame(self, delta: int):
        self.spn_cur_frame.setValue(max(0, min(self.spn_cur_frame.maximum(), self.spn_cur_frame.value() + delta)))

    def _toggle_play(self):
        if self.play_timer.isActive():
            self._stop_play()
        else:
            fps = self.current_result.fps if self.current_result else (self.meta_target.fps if self.meta_target else 25.0)
            self.play_timer.start(max(20, int(1000.0 / min(fps, 30.0))))
            self.btn_play.setText("⏸ Pause")

    def _stop_play(self):
        self.play_timer.stop()
        self.btn_play.setText("▶ Play")

    def _on_play_tick(self):
        cur = self.spn_cur_frame.value()
        if cur >= self.spn_cur_frame.maximum():
            self._stop_play()
        else:
            self.spn_cur_frame.setValue(cur + 1)

    def _mark_in(self):
        self._sel_in = self.spn_cur_frame.value()
        if self._sel_out < self._sel_in:
            self._sel_out = self._sel_in
        self.timeline.set_selection(self._sel_in, self._sel_out)
        self.lbl_sel_range.setText(f"Range: [{self._sel_in} .. {self._sel_out}]")

    def _mark_out(self):
        self._sel_out = self.spn_cur_frame.value()
        if self._sel_in < 0 or self._sel_in > self._sel_out:
            self._sel_in = self._sel_out
        self.timeline.set_selection(self._sel_in, self._sel_out)
        self.lbl_sel_range.setText(f"Range: [{self._sel_in} .. {self._sel_out}]")

    def _clear_selection(self):
        self._sel_in, self._sel_out = -1, -1
        self.timeline.set_selection(-1, -1)
        self.lbl_sel_range.setText("Range: none  |  Shortcuts: Space, ←/→, I/O")

    def _copy_selection_to_range(self):
        if self._sel_in >= 0 and self._sel_out >= self._sel_in:
            self.spn_fstart.setValue(self._sel_in)
            self.spn_fend.setValue(self._sel_out)

    def _jump_next_bad_frame(self):
        if self.current_result is None or len(self.current_result.confidences) == 0:
            return
        thr = self.dsp_conf.value()
        cur = self.spn_cur_frame.value()
        bad = np.where(self.current_result.confidences < thr)[0]
        if len(bad) == 0:
            QMessageBox.information(self, "No low-confidence frames", f"All frames exceed the threshold {thr:.2f}.")
            return
        after = bad[bad > cur]
        target = int(after[0]) if len(after) > 0 else int(bad[0])
        self.spn_cur_frame.setValue(target)

    def _refresh_preview_current_frame(self):
        if self.active_worker is not None and self._last_live_preview is not None:
            self._render_live_preview_payload(*self._last_live_preview)
            return

        vt = self.ed_target.text().strip()
        vr = self.ed_ref.text().strip()
        if not vt or not os.path.exists(vt):
            return

        fps_t = self.meta_target.fps if self.meta_target else 25.0
        fps_r = self.meta_ref.fps if self.meta_ref else fps_t
        idx_rel = self.spn_cur_frame.value()

        def _same_p(a: str, b: str) -> bool:
            return bool(a and b and os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b)))

        res = self.current_result
        same_target = res is not None and _same_p(res.video_target_path, vt)
        base_t = res.start_frame_ae if same_target else int(round(self.dsp_start_target.value() * fps_t))
        base_r_sec = (
            res.start_ref_sec
            if (res is not None and _same_p(res.video_ref_path, vr))
            else self.dsp_start_ref.value()
        )

        f_t = read_frame_at(vt, base_t + idx_rel)
        if f_t is None:
            return
        h, w = f_t.shape[:2]

        view_mode = self.cmb_view.currentData()
        need_ref = view_mode != "stabilized"
        rgb_r, mask_r = None, None
        if need_ref and vr and os.path.exists(vr):
            fr_r_idx = int(round((base_r_sec + idx_rel / fps_t) * fps_r))
            f_r = read_frame_at(vr, fr_r_idx)
            if f_r is not None:
                rgb_r, mask_r = extract_rgb_and_mask(
                    f_r,
                    mask_mode=self._effective_mask_mode(),
                    target_size=(w, h),
                    black_threshold=self.spn_black.value(),
                    flip_h=self.chk_flip_h.isChecked(),
                    flip_v=self.chk_flip_v.isChecked(),
                )

        opacity = self.sld_opacity.value() / 100.0
        has_kf = res is not None and idx_rel < res.num_frames
        is_copy = self.cmb_mode.currentData() == "copy_2d"
        hud = f"Frame {idx_rel} (AE: {base_t + idx_rel} | {self._format_tc(base_t + idx_rel, fps_t)})"

        if has_kf:
            cf = float(res.confidences[idx_rel]) if idx_rel < len(res.confidences) else 1.0
            if res.kind == "transform_2d":
                px, py, sc = res.data[idx_rel]
                hud += f" | Pos: ({px:.1f}, {py:.1f}) | Scale: {sc:.1f}% | Conf: {cf:.3f}"
            else:
                vis_txt = ""
                if res.visibilities is not None and idx_rel < len(res.visibilities):
                    vis_txt = f" | Vis: {res.visibilities[idx_rel] * 100:.0f}%"
                hud += f" | Corner Pin 3D | ZNCC: {cf:.3f}{vis_txt}"
            a_mode = getattr(res, "alpha_edge_mode", "off")
            if a_mode == "hybrid":
                hud += " | Alpha: Smart Hybrid"
            elif a_mode == "feather":
                hud += " | Alpha: Feather"
            elif a_mode == "cover":
                hud += " | Alpha: Cover"

        def _warp_target_stabilized() -> np.ndarray:
            if not has_kf:
                return f_t
            src_img = f_t
            if getattr(res, "edge_feather", None) is not None and idx_rel < len(res.edge_feather):
                sp_arr = getattr(res, "edge_feather_spans", None)
                sp_i = sp_arr[idx_rel] if (sp_arr is not None and idx_rel < len(sp_arr)) else None
                src_img = apply_directional_bgr_feather(src_img, res.edge_feather[idx_rel], frame_spans=sp_i)
            if res.kind == "corner_pin_3d":
                H = corners_to_homography(res.data[idx_rel], w, h)
                return cv2.warpPerspective(src_img, H, (w, h), flags=cv2.INTER_LINEAR)
            px, py, sc = res.data[idx_rel]
            return apply_transform_2d_frame(src_img, px, py, sc)

        out = f_t
        if view_mode == "mask_check" and mask_r is not None:
            out = cv2.cvtColor(mask_r, cv2.COLOR_GRAY2BGR)
        elif view_mode == "sync_overlay" and rgb_r is not None and mask_r is not None:
            g_t = cv2.cvtColor(f_t, cv2.COLOR_BGR2GRAY)
            g_r = cv2.bitwise_and(cv2.cvtColor(rgb_r, cv2.COLOR_BGR2GRAY), mask_r)
            out = np.zeros_like(f_t)
            out[:, :, 0] = g_r
            out[:, :, 2] = g_r
            out[:, :, 1] = g_t
        elif view_mode == "aligned_mg" and rgb_r is not None and mask_r is not None:
            base_img = _warp_target_stabilized() if not is_copy else f_t
            ref_show = rgb_r
            mk_show = mask_r
            if has_kf and res.kind == "transform_2d" and is_copy:
                px, py, sc = res.data[idx_rel]
                ref_show = apply_transform_2d_frame(rgb_r, px, py, sc)
                mk_show = apply_transform_2d_frame(cv2.cvtColor(mask_r, cv2.COLOR_GRAY2BGR), px, py, sc)[:, :, 0]
            g_b = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
            g_r = cv2.bitwise_and(cv2.cvtColor(ref_show, cv2.COLOR_BGR2GRAY), mk_show)
            out = np.zeros_like(f_t)
            out[:, :, 0] = g_r
            out[:, :, 2] = g_r
            out[:, :, 1] = g_b
        elif view_mode == "stabilized" and has_kf:
            out = _warp_target_stabilized()
        elif view_mode in ("overlay", "diff") and rgb_r is not None and mask_r is not None:
            if has_kf and (res.kind == "corner_pin_3d" or not is_copy):
                base_img = _warp_target_stabilized()
                warped_r, warped_m = rgb_r, mask_r
            else:
                base_img = f_t
                warped_r, warped_m = rgb_r, mask_r
                if has_kf and res.kind == "transform_2d" and is_copy:
                    px, py, sc = res.data[idx_rel]
                    warped_r = apply_transform_2d_frame(rgb_r, px, py, sc)
                    warped_m = apply_transform_2d_frame(cv2.cvtColor(mask_r, cv2.COLOR_GRAY2BGR), px, py, sc)[:, :, 0]
            if view_mode == "diff":
                out = np.clip(cv2.absdiff(base_img, warped_r).astype(np.float32) * 2.0, 0, 255).astype(np.uint8)
            else:
                alpha = (warped_m.astype(np.float32) / 255.0 * opacity)[:, :, None]
                out = np.clip(warped_r * alpha + base_img * (1.0 - alpha), 0, 255).astype(np.uint8)

        self.preview.show_bgr_frame(out, hud)

    # -------------------- Suavizado y Reparación en vivo --------------------

    def _apply_smoothing_live(self):
        if self.current_result is None:
            return
        preset_key = self.cmb_smooth.currentData()
        use_auto_c = self.chk_auto_conf.isChecked()
        cuts, fixed = apply_postprocess(
            self.current_result,
            smooth_preset=preset_key,
            median_win=self.cmb_median.currentData(),
            savgol_win=self.cmb_savgol.currentData(),
            conf_threshold=self.dsp_conf.value(),
            repair_bad=self.chk_autorepair.isChecked(),
            respect_cuts=self.chk_respect_cuts.isChecked(),
            from_raw=True,
            auto_conf=use_auto_c,
        )
        eff_thr = float(self.current_result.auto_info.get("conf_threshold", self.dsp_conf.value()))
        if use_auto_c:
            self.dsp_conf.blockSignals(True)
            self.dsp_conf.setValue(eff_thr)
            self.dsp_conf.blockSignals(False)
            self.timeline.set_threshold(eff_thr)
        summary = format_auto_summary(self.current_result.auto_info)
        cut_txt = f" | {len(cuts)} cuts preserved" if (self.chk_respect_cuts.isChecked() and cuts) else ""
        fix_txt = f" | {fixed} repaired" if fixed > 0 else ""
        sum_txt = f" — {summary}" if summary else ""
        self._log(f"Smoothing '{preset_key}' recalculated from raw{fix_txt}{cut_txt}{sum_txt}.")
        a_mode = self.cmb_alpha_edge.currentData()
        if a_mode and a_mode != "off":
            apply_alpha_edge_mitigation(
                self.current_result,
                mode=a_mode,
                cuts=(None if self.chk_respect_cuts.isChecked() else []),
                log_cb=self._log,
            )
        self._load_result_into_editor(self.current_result)

    def _repair_bad_frames_live(self):
        if self.current_result is None:
            return
        thr = self.dsp_conf.value()
        repaired, cnt = interpolate_low_confidence(self.current_result.data, self.current_result.confidences, thr)
        self.current_result.data = repaired
        self._log(f"Repair: {cnt} frames below {thr:.2f} interpolated.")
        self._refresh_preview_current_frame()

    def _interpolate_selection_live(self):
        if self.current_result is None or self._sel_in < 0 or self._sel_out < self._sel_in:
            QMessageBox.information(self, "Range", "Mark [In] and [Out] on the timeline first.")
            return
        self.current_result.data = interpolate_range(self.current_result.data, self._sel_in, self._sel_out)
        self._log(f"Range [{self._sel_in} .. {self._sel_out}] interpolated.")
        self._refresh_preview_current_frame()

    def _reset_keyframes_live(self):
        if self.current_result is None:
            return
        self.current_result.reset_edits()
        self._log("Keyframes restored to raw unsmoothed values.")
        self._refresh_preview_current_frame()

    # -------------------- Importación y Exportación --------------------

    def _default_base_name(self) -> str:
        vt = self.current_result.video_target_path if self.current_result else self.ed_target.text().strip()
        if vt:
            stem = os.path.splitext(os.path.basename(vt))[0]
            return f"{stem}_stabilized"
        return "keyframes_ae"

    def _default_out_dir(self) -> str:
        out_dir = os.path.join(self.app_dir, "output")
        os.makedirs(out_dir, exist_ok=True)
        return out_dir

    def _import_ae_txt(self):
        p, _ = QFileDialog.getOpenFileName(self, "Import After Effects Keyframes", "", "Text (*.txt);;All Files (*.*)")
        if not p:
            return
        try:
            res = parse_ae_txt(p)
            res.video_target_path = self.ed_target.text().strip()
            res.video_ref_path = self.ed_ref.text().strip()
            self._load_result_into_editor(res)
            self._log(f"Imported .txt file: {os.path.basename(p)} ({res.num_frames} frames).")
        except Exception as e:
            QMessageBox.warning(self, "Error importing .txt", str(e))

    def _copy_ae_clipboard(self):
        if self.current_result is None or self.current_result.num_frames == 0:
            QMessageBox.information(self, "No data", "Process a video or import a .txt file first.")
            return
        lang = self.cmb_ae_lang.currentData()
        txt = format_ae_keyframes(
            self.current_result,
            language=lang,
            use_relative_frames=True,
            flip_x_scale=self.chk_ae_neg_x.isChecked(),
            flip_y_scale=self.chk_flip_v.isChecked() if self.cmb_mode.currentData() == "copy_2d" else False,
        )
        QApplication.clipboard().setText(txt)
        tc = self._format_tc(self.current_result.start_frame_ae, self.current_result.fps)
        self._log(f"Copied to clipboard (AE {'Spanish 9.0' if lang == 'es' else 'English 8.0'}).")
        QMessageBox.information(
            self,
            "Copied to clipboard",
            f"Ready to paste in After Effects.\n\n"
            f"1. Move the playhead to frame {self.current_result.start_frame_ae} ({tc}).\n"
            f"2. Click on your layer's NAME (not an individual property).\n"
            f"3. Press Ctrl+V.",
        )

    def _export_ae_txt(self):
        if self.current_result is None:
            return
        init_p = os.path.join(self._default_out_dir(), f"{self._default_base_name()}.txt")
        p, _ = QFileDialog.getSaveFileName(self, "Save Keyframes .TXT", init_p, "Text (*.txt)")
        if not p:
            return
        save_ae_txt(
            p,
            self.current_result,
            language=self.cmb_ae_lang.currentData(),
            flip_x_scale=self.chk_ae_neg_x.isChecked(),
            flip_y_scale=self.chk_flip_v.isChecked() if self.cmb_mode.currentData() == "copy_2d" else False,
        )
        self._log(f"Keyframes saved to: {p}")

    def _export_ae_jsx(self):
        if self.current_result is None:
            return
        init_p = os.path.join(self._default_out_dir(), f"{self._default_base_name()}.jsx")
        p, _ = QFileDialog.getSaveFileName(self, "Save After Effects .JSX Script", init_p, "ExtendScript (*.jsx)")
        if not p:
            return
        save_ae_jsx(
            p,
            self.current_result,
            flip_x_scale=self.chk_ae_neg_x.isChecked(),
            flip_y_scale=self.chk_flip_v.isChecked() if self.cmb_mode.currentData() == "copy_2d" else False,
        )
        self._log(f".JSX script saved to: {p}")

    def _export_video_dialog(self):
        if self.current_result is None or not self.current_result.video_target_path:
            QMessageBox.information(self, "No video", "Process a video first before rendering.")
            return
        init_p = os.path.join(self._default_out_dir(), f"{self._default_base_name()}.mp4")
        p, _ = QFileDialog.getSaveFileName(
            self,
            "Render Video",
            init_p,
            "MP4 H.264/NVENC (*.mp4);;WebM VP9 (*.webm);;MOV ProRes (*.mov)",
        )
        if not p:
            return
        self._launch_render(p)

    def _export_all_dialog(self):
        if self.current_result is None or not self.current_result.video_target_path:
            QMessageBox.information(self, "No data", "Process a video first before exporting.")
            return
        init_p = os.path.join(self._default_out_dir(), f"{self._default_base_name()}.mp4")
        p, _ = QFileDialog.getSaveFileName(
            self,
            "Save All (.TXT + .JSX + Video)",
            init_p,
            "MP4 H.264/NVENC (*.mp4);;WebM VP9 (*.webm);;MOV ProRes (*.mov)",
        )
        if not p:
            return
        stem = os.path.splitext(p)[0]
        flip_x = self.chk_ae_neg_x.isChecked()
        flip_y = self.chk_flip_v.isChecked() if self.cmb_mode.currentData() == "copy_2d" else False
        save_ae_txt(f"{stem}.txt", self.current_result, language=self.cmb_ae_lang.currentData(), flip_x_scale=flip_x, flip_y_scale=flip_y)
        save_ae_jsx(f"{stem}.jsx", self.current_result, flip_x_scale=flip_x, flip_y_scale=flip_y)
        self._log(f"Saved: {stem}.txt and {stem}.jsx. Starting render...")
        self._launch_render(p)

    def _launch_render(self, out_path: str):
        rmode = "raw_over_target" if self.cmb_mode.currentData() == "copy_2d" else "stabilized"
        self._set_busy(True)
        w = RenderWorker(
            self.current_result,
            out_path,
            render_mode=rmode,
            mask_mode=self._effective_mask_mode(),
            use_nvenc=self.chk_nvenc.isChecked(),
        )
        w.progress.connect(self._on_worker_progress)
        w.finished_render.connect(self._on_render_finished)
        w.failed.connect(self._on_worker_failed)
        self.active_worker = w
        w.start()

    def _on_render_finished(self, path: str):
        self._set_busy(False)
        self.active_worker = None
        self.progress_bar.setValue(100)
        self.lbl_status.setText("Render complete")
        self._log(f"Video exported successfully: {path}")
        QMessageBox.information(self, "Render complete", f"Video saved to:\n{path}")

    # -------------------- Cola de Tareas --------------------

    def _add_to_queue(self):
        cfg = self._build_job_config(allow_auto_sync=True)
        if not self._validate_inputs(cfg):
            return
        base_name = os.path.splitext(os.path.basename(cfg.video_target))[0]
        out_dir = self._default_out_dir()
        cfg.out_txt_path = os.path.join(out_dir, f"{base_name}_{cfg.mode}.txt")
        cfg.out_jsx_path = os.path.join(out_dir, f"{base_name}_{cfg.mode}.jsx")

        ans = QMessageBox.question(
            self,
            "Task Queue",
            f".txt and .jsx files will be saved automatically to:\n{out_dir}\n\nDo you also want to render the .mp4 video when this job finishes?",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if ans == QMessageBox.Yes:
            cfg.out_video_path = os.path.join(out_dir, f"{base_name}_{cfg.mode}.mp4")

        title = f"{base_name} [{cfg.frame_start}..{'end' if cfg.frame_end < 0 else cfg.frame_end}]"
        item = QueueItem(title=title, cfg=cfg)
        self.queue_items.append(item)
        self._refresh_queue_table()
        self._log(f"Added to queue: {title}")

    def _refresh_queue_table(self):
        self.tbl_queue.setRowCount(len(self.queue_items))
        mode_map = dict(MODE_ITEMS)
        for i, it in enumerate(self.queue_items):
            out_desc = os.path.basename(it.cfg.out_txt_path)
            if it.cfg.out_video_path:
                out_desc += " + .mp4"
            self.tbl_queue.setItem(i, 0, QTableWidgetItem(it.title))
            self.tbl_queue.setItem(i, 1, QTableWidgetItem(mode_map.get(it.cfg.mode, it.cfg.mode)))
            self.tbl_queue.setItem(i, 2, QTableWidgetItem(out_desc))
            self.tbl_queue.setItem(i, 3, QTableWidgetItem(it.status))
        self.tabs.setTabText(1, f"Task Queue ({len(self.queue_items)})")

    def _start_queue(self):
        if not self.queue_items:
            QMessageBox.information(self, "Empty queue", "Add at least one job using '+ Add to Queue'.")
            return
        self._stop_play()
        self._last_live_preview = None
        self._set_busy(True)
        w = QueueWorker(self.queue_items)
        w.item_status.connect(self._on_queue_item_status)
        w.progress.connect(self._on_worker_progress)
        w.preview_frame.connect(self._on_live_preview)
        w.log_msg.connect(self._log)
        w.item_finished.connect(lambda idx, res: self._load_result_into_editor(res))
        w.all_finished.connect(self._on_queue_all_finished)
        self.active_worker = w
        w.start()

    def _on_queue_item_status(self, idx: int, status: str):
        if 0 <= idx < len(self.queue_items):
            self.queue_items[idx].status = status
            self._refresh_queue_table()

    def _on_queue_all_finished(self):
        self._last_live_preview = None
        self._set_busy(False)
        self.active_worker = None
        self.lbl_status.setText("Queue finished")
        self._log("=== Task queue finished ===")

    def _remove_queue_item(self):
        row = self.tbl_queue.currentRow()
        if 0 <= row < len(self.queue_items):
            self.queue_items.pop(row)
            self._refresh_queue_table()

    def _clear_done_queue(self):
        self.queue_items = [it for it in self.queue_items if it.status != "Completed"]
        self._refresh_queue_table()

    def _load_selected_queue_result(self):
        row = self.tbl_queue.currentRow()
        if 0 <= row < len(self.queue_items) and self.queue_items[row].result is not None:
            self._load_result_into_editor(self.queue_items[row].result)

    def closeEvent(self, event):
        self._stop_play()
        if self.active_worker is not None and hasattr(self.active_worker, "request_stop"):
            self.active_worker.request_stop()
            self.active_worker.wait(2000)
        clear_frame_cache()
        super().closeEvent(event)
