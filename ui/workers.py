import os
from dataclasses import dataclass
from typing import List, Optional
import numpy as np
from PySide6.QtCore import QThread, Signal

from core.ae_export import TrackResult, save_ae_jsx, save_ae_txt
from core.engines import JobConfig, render_result_video, run_job
from core.sync import detect_video_offset


class SyncWorker(QThread):
    progress = Signal(int, int)
    log_msg = Signal(str)
    finished_sync = Signal(float, float, int)
    failed = Signal(str)

    def __init__(
        self,
        video_target: str,
        video_ref: str,
        mask_mode: str,
        anchor_sec: float,
        range_sec: float,
        use_clahe: bool,
        flip_ref_h: bool = False,
        flip_ref_v: bool = False,
    ):
        super().__init__()
        self.video_target = video_target
        self.video_ref = video_ref
        self.mask_mode = mask_mode
        self.anchor_sec = anchor_sec
        self.range_sec = range_sec
        self.use_clahe = use_clahe
        self.flip_ref_h = flip_ref_h
        self.flip_ref_v = flip_ref_v
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            ini_t, ini_r, score = detect_video_offset(
                self.video_target,
                self.video_ref,
                mask_mode=self.mask_mode,
                anchor_ref_sec=self.anchor_sec,
                search_range_sec=self.range_sec,
                use_clahe=self.use_clahe,
                flip_ref_h=self.flip_ref_h,
                flip_ref_v=self.flip_ref_v,
                log_cb=self.log_msg.emit,
                progress_cb=lambda c, t: self.progress.emit(c, t),
                stop_check=lambda: self._stop,
            )
            self.finished_sync.emit(ini_t, ini_r, score)
        except Exception as e:
            self.failed.emit(str(e))


class TrackWorker(QThread):
    progress = Signal(int, int, str)
    preview_frame = Signal(object, int, float)
    log_msg = Signal(str)
    finished_result = Signal(object)
    failed = Signal(str)

    def __init__(self, cfg: JobConfig):
        super().__init__()
        self.cfg = cfg
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            res = run_job(
                self.cfg,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                preview_cb=lambda img, idx, cf: self.preview_frame.emit(img, idx, cf),
                log_cb=self.log_msg.emit,
                stop_check=lambda: self._stop,
            )
            self.finished_result.emit(res)
        except Exception as e:
            self.failed.emit(str(e))


class RenderWorker(QThread):
    progress = Signal(int, int, str)
    finished_render = Signal(str)
    failed = Signal(str)

    def __init__(self, result: TrackResult, out_path: str, render_mode: str, mask_mode: str, use_nvenc: bool):
        super().__init__()
        self.result = result
        self.out_path = out_path
        self.render_mode = render_mode
        self.mask_mode = mask_mode
        self.use_nvenc = use_nvenc
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        try:
            render_result_video(
                self.result,
                self.out_path,
                render_mode=self.render_mode,
                mask_mode=self.mask_mode,
                use_nvenc=self.use_nvenc,
                progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                stop_check=lambda: self._stop,
            )
            self.finished_render.emit(self.out_path)
        except Exception as e:
            self.failed.emit(str(e))


@dataclass
class QueueItem:
    title: str
    cfg: JobConfig
    status: str = "Pendiente"
    result: Optional[TrackResult] = None


class QueueWorker(QThread):
    item_status = Signal(int, str)
    progress = Signal(int, int, str)
    preview_frame = Signal(object, int, float)
    log_msg = Signal(str)
    item_finished = Signal(int, object)
    all_finished = Signal()

    def __init__(self, items: List[QueueItem]):
        super().__init__()
        self.items = items
        self._stop = False

    def request_stop(self):
        self._stop = True

    def run(self):
        for idx, item in enumerate(self.items):
            if self._stop:
                break
            if item.status == "Completado":
                continue

            self.item_status.emit(idx, "Procesando...")
            self.log_msg.emit(f"=== Cola [{idx + 1}/{len(self.items)}]: {item.title} ===")
            try:
                res = run_job(
                    item.cfg,
                    progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                    preview_cb=lambda img, fi, cf: self.preview_frame.emit(img, fi, cf),
                    log_cb=self.log_msg.emit,
                    stop_check=lambda: self._stop,
                )
                if item.cfg.out_txt_path:
                    save_ae_txt(item.cfg.out_txt_path, res, language=item.cfg.ae_lang)
                    self.log_msg.emit(f"Guardado TXT: {item.cfg.out_txt_path}")
                if item.cfg.out_jsx_path:
                    save_ae_jsx(item.cfg.out_jsx_path, res)
                    self.log_msg.emit(f"Guardado JSX: {item.cfg.out_jsx_path}")
                if item.cfg.out_video_path and not self._stop:
                    rmode = "raw_over_target" if item.cfg.mode == "copy_2d" else "stabilized"
                    render_result_video(
                        res,
                        item.cfg.out_video_path,
                        render_mode=rmode,
                        mask_mode=item.cfg.mask_mode,
                        use_nvenc=item.cfg.use_nvenc,
                        progress_cb=lambda c, t, m: self.progress.emit(c, t, m),
                        stop_check=lambda: self._stop,
                    )
                    self.log_msg.emit(f"Video renderizado: {item.cfg.out_video_path}")

                item.result = res
                st = "Detenido (parcial)" if self._stop else "Completado"
                self.item_status.emit(idx, st)
                self.item_finished.emit(idx, res)
            except Exception as e:
                self.item_status.emit(idx, f"Error: {e}")
                self.log_msg.emit(f"Error en cola [{item.title}]: {e}")

        self.all_finished.emit()
