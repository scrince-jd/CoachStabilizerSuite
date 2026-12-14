import os
import queue
import threading
import time
from dataclasses import dataclass, replace
from typing import Callable, Optional, Tuple
import cv2
import numpy as np

from .ae_export import TrackResult
from .alpha_edges import (
    apply_alpha_edge_mitigation,
    apply_directional_alpha_feather,
    apply_directional_bgr_feather,
)
from .auto_tune import format_auto_summary
from .filters import (
    apply_postprocess,
    classify_and_simplify_result,
    corners_to_homography,
    interpolate_low_confidence,
    smooth_array,
)
from .glow import measure_coach_glow_width
from .hardware import CUDA_AVAILABLE, YOLO_AVAILABLE, match_template_masked
from .noraw import (
    N_BONES,
    align_cut_silhouette_2d,
    crop_for_pose,
    extract_alpha_metrics,
    extract_multicoach_pose,
    solve_noraw_trajectory,
)
from .precise import refine_borderline_with_motion, refine_sequence_with_motion, run_gn_homography
from .sync import detect_video_offset
from .video_io import (
    FFmpegAlphaReader,
    VideoExporter,
    composite_alpha_bgr,
    compute_edges,
    detect_reference_mask_mode,
    exact_seek_capture,
    extract_rgb_and_mask,
    has_alpha_channel,
    is_packed_thumbnail,
    looks_like_reference_video,
    probe_video,
    scale_matrix_centered,
)


@dataclass
class JobConfig:
    mode: str = "stabilize_auto"          # stabilize_auto | stabilize_3d | stabilize_affine | stabilize_2d_ref | copy_2d | stabilize_2d_noraw
    video_target: str = ""                # Video terminado (donde se mueve/escala el coach)
    video_ref: str = ""                   # Video RAW o Referencia / Thumbnail (vacío si mode == stabilize_2d_noraw)
    video_ext_mask: str = ""              # Máscara externa opcional
    mask_mode: str = "auto"               # auto | auto_black | packed_2_3 | chroma_green | chroma_cyan | external_alpha | mov_alpha
    flip_ref_h: bool = False              # Voltear RAW/Ref horizontalmente (espejo)
    flip_ref_v: bool = False              # Voltear RAW/Ref verticalmente
    auto_sync: bool = False               # Detectar desfase automáticamente antes de rastrear
    sync_anchor_sec: float = 20.0
    sync_range_sec: float = 20.0
    start_target_sec: float = 0.0
    start_ref_sec: float = 0.0
    frame_start: int = 0                  # Rango relativo de inicio (0 = inicio sincronizado)
    frame_end: int = -1                   # -1 = hasta el final

    # Parámetros 2D
    scale_min: float = 0.88
    scale_max: float = 1.02
    scale_step: float = 0.02
    search_margin: int = 900
    fine_res: float = 0.50
    fine_radius: int = 10
    black_threshold: int = 15

    # Parámetros generales / extras
    conf_threshold: float = 0.45
    auto_conf: bool = True                # Umbral de confianza adaptativo según distribución ZNCC del mapa
    use_clahe: bool = False
    color_zncc: bool = True               # ZNCC independiente por canal RGB (inmune a cambios de color/matriz)
    use_gpu: bool = True
    noraw_anchor: str = "floor"           # floor | hip
    noraw_scale_mode: str = "hybrid"      # hybrid | glow | bones
    output_fps: float = 0.0               # 0 = FPS nativo (ej. 25.0 para deduplicar .mov 30fps con pulldown 5:6)
    noraw_cache_path: str = ""            # Ruta .npz opcional para cachear mediciones crudas sin RAW

    # Post-procesado
    smooth_preset: str = "auto"           # auto | off | soft | balanced | strong | ultra | custom
    median_win: int = 0
    savgol_win: int = 0
    respect_cuts: bool = True
    auto_repair_bad: bool = True
    alpha_edge_mode: str = "off"          # off | hybrid | feather | cover (alpha/cutout targets only, v1.21)
    inverted_mask_track: bool = False     # internal: True when target is alpha/cutout tracked against full-scene ref

    # Exportación directa opcional (para cola de tareas)
    ae_lang: str = "en"
    out_txt_path: str = ""
    out_jsx_path: str = ""
    out_video_path: str = ""
    use_nvenc: bool = True


# ------------------ Utilidades geométricas ------------------

def _crop_padded(img: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    h, w = img.shape[:2]
    out = np.zeros((y2 - y1, x2 - x1), dtype=img.dtype)
    sx1, sy1 = max(0, x1), max(0, y1)
    sx2, sy2 = min(w, x2), min(h, y2)
    if sx1 < sx2 and sy1 < sy2:
        out[sy1 - y1 : sy2 - y1, sx1 - x1 : sx2 - x1] = img[sy1:sy2, sx1:sx2]
    return out


def _eval_coarse_2d(fin_pad, pad, templ_full, m_full, bw, bh, scale, factor_res, use_gpu):
    tw_c = max(6, int(round(bw * scale * factor_res)))
    th_c = max(6, int(round(bh * scale * factor_res)))
    if tw_c >= fin_pad.shape[1] or th_c >= fin_pad.shape[0]:
        return -1.0, 0.0, 0.0
    interp = cv2.INTER_AREA if tw_c < bw else cv2.INTER_LINEAR
    templ_c = cv2.resize(templ_full, (tw_c, th_c), interpolation=interp)
    m_c = cv2.resize(m_full, (tw_c, th_c), interpolation=cv2.INTER_NEAREST)
    if not np.any(m_c):
        return -1.0, 0.0, 0.0
    res = match_template_masked(fin_pad, templ_c, m_c, use_gpu=use_gpu)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    est_bcx = (max_loc[0] - pad + tw_c / 2.0) / factor_res
    est_bcy = (max_loc[1] - pad + th_c / 2.0) / factor_res
    return float(max_val), est_bcx, est_bcy


def _eval_fine_2d(edges_fin_f, templ_full, m_full, bw, bh, scale, est_bcx, est_bcy, radio_full, factor_res, use_gpu):
    tw = max(8, int(round(bw * scale * factor_res)))
    th = max(8, int(round(bh * scale * factor_res)))
    radio = max(4, int(round(radio_full * factor_res)))
    interp = cv2.INTER_AREA if (scale * factor_res) < 1.0 else cv2.INTER_LINEAR
    templ_s = cv2.resize(templ_full, (tw, th), interpolation=interp)
    m_s = cv2.resize(m_full, (tw, th), interpolation=cv2.INTER_NEAREST)
    if not np.any(m_s):
        return -1.0, est_bcx, est_bcy
    tx0 = int(round(est_bcx * factor_res - tw / 2.0))
    ty0 = int(round(est_bcy * factor_res - th / 2.0))
    roi = _crop_padded(edges_fin_f, tx0 - radio, ty0 - radio, tx0 + tw + radio, ty0 + th + radio)
    res = match_template_masked(roi, templ_s, m_s, use_gpu=use_gpu)
    _, max_val, _, (fx, fy) = cv2.minMaxLoc(res)
    sub_x, sub_y = 0.0, 0.0
    rh, rw = res.shape
    if 0 < fx < rw - 1:
        denom = res[fy, fx - 1] - 2.0 * res[fy, fx] + res[fy, fx + 1]
        if abs(denom) > 1e-6:
            sub_x = float(np.clip(0.5 * (res[fy, fx - 1] - res[fy, fx + 1]) / denom, -0.5, 0.5))
    if 0 < fy < rh - 1:
        denom = res[fy - 1, fx] - 2.0 * res[fy, fx] + res[fy + 1, fx]
        if abs(denom) > 1e-6:
            sub_y = float(np.clip(0.5 * (res[fy - 1, fx] - res[fy + 1, fx]) / denom, -0.5, 0.5))
    tx = tx0 + (fx - radio) + sub_x
    ty = ty0 + (fy - radio) + sub_y
    return float(max_val), (tx + tw / 2.0) / factor_res, (ty + th / 2.0) / factor_res


def apply_transform_2d_frame(frame: np.ndarray, px: float, py: float, scale_pct: float, interp: int = cv2.INTER_LINEAR) -> np.ndarray:
    h, w = frame.shape[:2]
    s = max(0.05, float(scale_pct) / 100.0)
    cx, cy = w / 2.0, h / 2.0
    M = np.array([[s, 0.0, px - s * cx], [0.0, s, py - s * cy]], dtype=np.float64)
    return cv2.warpAffine(frame, M, (w, h), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# ------------------ Motores principales ------------------

def _invert_track_result_to_target(
    res: TrackResult,
    orig_target: str,
    orig_ref: str,
    W_t: int,
    H_t: int,
    fps_t: float,
    start_t_sec: float,
    start_r_sec: float,
) -> None:
    """
    Inverts a TrackResult tracked as `H: orig_ref (W_r x H_r) -> orig_target (W_r x H_r)`
    into `H_inv: orig_target (W_t x H_t) -> orig_ref (W_t x H_t)` so keyframes/warps stabilize
    a cutout/alpha target (e.g. COACH_ALPHA.mov) onto a static full-scene reference (.webm).
    """
    W_r, Hh_r = int(res.width), int(res.height)
    n = res.num_frames
    if res.kind == "transform_2d":
        arr = np.asarray(res.raw_data, dtype=np.float64)
        out = np.zeros_like(arr)
        sx_res = W_t / float(max(W_r, 1))
        sy_res = H_t / float(max(Hh_r, 1))
        for i in range(n):
            px_r, py_r, sc_pct = float(arr[i, 0]), float(arr[i, 1]), float(arr[i, 2])
            s = max(0.05, sc_pct / 100.0)
            s_inv = 1.0 / s
            px_inv_r = W_r * 0.5 + s_inv * (W_r * 0.5 - px_r)
            py_inv_r = Hh_r * 0.5 + s_inv * (Hh_r * 0.5 - py_r)
            out[i] = (px_inv_r * sx_res, py_inv_r * sy_res, 100.0 * s_inv)
        res.raw_data = out.copy()
        res.data = out.copy()
        if res.pivots is not None and len(res.pivots) == n:
            piv_out = np.empty((n, 2), dtype=np.float64)
            for i in range(n):
                s = max(0.05, float(arr[i, 2]) / 100.0)
                s_inv = 1.0 / s
                px_r, py_r = float(arr[i, 0]), float(arr[i, 1])
                piv_out[i, 0] = (W_r * 0.5 + s_inv * (float(res.pivots[i, 0]) - px_r)) * sx_res
                piv_out[i, 1] = (Hh_r * 0.5 + s_inv * (float(res.pivots[i, 1]) - py_r)) * sy_res
            res.pivots = piv_out
    else:
        arr = np.asarray(res.raw_data, dtype=np.float64)
        S_t2r = scale_matrix_centered(W_t, H_t, W_r, Hh_r)
        S_r2t = np.linalg.inv(S_t2r)
        src_c = np.float32([[0, 0], [W_t, 0], [0, H_t], [W_t, H_t]]).reshape(-1, 1, 2)
        out = np.zeros((n, 4, 2), dtype=np.float64)
        piv_out = np.full((n, 2), [W_t * 0.5, H_t * 0.5], dtype=np.float64)
        has_piv = res.pivots is not None and len(res.pivots) == n
        for i in range(n):
            Hm_r = corners_to_homography(arr[i], W_r, Hh_r)
            try:
                H_inv_r = np.linalg.inv(Hm_r)
                H_inv_r /= float(H_inv_r[2, 2])
                H_out = S_r2t @ H_inv_r @ S_t2r
                H_out /= float(H_out[2, 2])
                c_out = cv2.perspectiveTransform(src_c, H_out).reshape(4, 2)
                if (not np.all(np.isfinite(c_out))) or float(np.max(np.abs(c_out))) > 12.0 * float(max(W_t, H_t)):
                    raise np.linalg.LinAlgError("singular corner blow-up")
                out[i] = c_out
                if has_piv:
                    pv = S_r2t @ (H_inv_r @ np.array([float(res.pivots[i, 0]), float(res.pivots[i, 1]), 1.0], dtype=np.float64))
                    if abs(pv[2]) > 1e-9:
                        piv_out[i, 0] = float(np.clip(pv[0] / pv[2], -0.5 * W_t, 1.5 * W_t))
                        piv_out[i, 1] = float(np.clip(pv[1] / pv[2], -0.5 * H_t, 1.5 * H_t))
            except np.linalg.LinAlgError:
                # Safe fallback: project around coach pivot to similarity before inverting
                try:
                    from .auto_tune import project_homography_local
                    pv_r = (float(res.pivots[i, 0]), float(res.pivots[i, 1])) if has_piv else (W_r * 0.5, Hh_r * 0.5)
                    H_sim_r = project_homography_local(Hm_r, pv_r, "similarity")
                    H_inv_s = np.linalg.inv(H_sim_r)
                    H_inv_s /= float(H_inv_s[2, 2])
                    H_out_s = S_r2t @ H_inv_s @ S_t2r
                    H_out_s /= float(H_out_s[2, 2])
                    out[i] = cv2.perspectiveTransform(src_c, H_out_s).reshape(4, 2)
                except Exception:
                    out[i] = src_c.reshape(4, 2)
        res.raw_data = out.copy()
        res.data = out.copy()
        if has_piv:
            res.pivots = piv_out

    res.width = W_t
    res.height = H_t
    # Keep the tracked reference cadence (res.fps) when target & ref FPS differ (e.g. 30fps pulldown
    # target vs 25fps reference), so timestamps t = i / res.fps stay 100% synced in AE, .jsx, and render.
    if abs(float(res.fps or fps_t) - float(fps_t)) <= 0.05:
        res.fps = fps_t
    res.video_target_path = orig_target
    res.video_ref_path = orig_ref
    res.start_target_sec = start_t_sec
    res.start_ref_sec = start_r_sec
    res.start_frame_ae = int(round(start_t_sec * float(res.fps)))


def run_job(
    cfg: JobConfig,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    preview_cb: Optional[Callable[[np.ndarray, int, float], None]] = None,
    log_cb: Optional[Callable[[str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> TrackResult:
    # Auto mode without a reference video automatically switches to No-RAW (AI Pose + Glow / Native Alpha)
    if cfg.mode == "stabilize_auto" and (not cfg.video_ref or not os.path.exists(cfg.video_ref)):
        cfg = replace(cfg, mode="stabilize_2d_noraw", auto_sync=False)
        if log_cb:
            log_cb("Auto mode: no reference video provided — automatically switching to No-RAW (AI Pose + Glow / Native Alpha).")

    # Detect inverted-mask stabilization: target is a cutout/alpha video (e.g. COACH_ALPHA.mov
    # or black-bg CoAlpha .mp4) while reference is a full-scene or burned-in-timecode video.
    # Clean pure-black references without burned-in overlays (e.g. HotToGoALT) stay in direct
    # mode so target outer glow rings do not clash against the reference's black background.
    orig_target = cfg.video_target
    orig_ref = cfg.video_ref
    inverted_mask_track = False
    meta_orig_target = None
    if (
        cfg.mode in ("stabilize_auto", "stabilize_3d", "stabilize_affine", "stabilize_2d_ref")
        and cfg.video_target
        and cfg.video_ref
        and cfg.mask_mode in ("auto", "auto_black", "packed_2_3", "mov_alpha")
        and (not looks_like_reference_video(cfg.video_ref))
        and looks_like_reference_video(cfg.video_target)
    ):
        det_t_m, det_t_desc = detect_reference_mask_mode(cfg.video_target)
        meta_orig_target = probe_video(cfg.video_target)
        meta_orig_ref = probe_video(orig_ref)
        inverted_mask_track = True
        cfg = replace(
            cfg,
            video_target=orig_ref,
            video_ref=orig_target,
            mask_mode=det_t_m,
            fine_res=min(cfg.fine_res, 640.0 / float(max(meta_orig_ref.width, 1))),
            start_target_sec=cfg.start_ref_sec,
            start_ref_sec=cfg.start_target_sec,
            inverted_mask_track=True,
        )
        if log_cb:
            log_cb(
                f"Inverted mask stabilization detected: target has {det_t_desc} ({det_t_m}) "
                f"while reference is a full scene — tracking via target mask and inverting transform."
            )

    # Automatic reference mask resolution (handles packed 2/3, native alpha, chroma, black bg)
    if (not inverted_mask_track) and cfg.mode != "stabilize_2d_noraw" and cfg.video_ref:
        if cfg.mask_mode == "auto":
            det_m, det_desc = detect_reference_mask_mode(cfg.video_ref)
            cfg.mask_mode = det_m
            if log_cb:
                log_cb(f"Reference mask auto-detected: {det_desc} ({det_m}).")
        elif cfg.mask_mode == "packed_2_3" and not is_packed_thumbnail(cfg.video_ref):
            det_m, det_desc = detect_reference_mask_mode(cfg.video_ref)
            cfg.mask_mode = det_m
            if log_cb:
                log_cb(f"Reference is not packed 2/3+1/3 — auto-switched mask to {det_desc} ({det_m}).")
        elif cfg.mask_mode == "auto_black" and is_packed_thumbnail(cfg.video_ref):
            cfg.mask_mode = "packed_2_3"
            if log_cb:
                log_cb("Packed 2/3 RGB + 1/3 Alpha mask automatically detected.")

    sync_score = 0
    if cfg.auto_sync and cfg.mode != "stabilize_2d_noraw" and cfg.frame_start == 0:
        if progress_cb:
            progress_cb(0, 100, "Automatically syncing offset...")
        ini_t, ini_r, sync_score = detect_video_offset(
            cfg.video_target,
            cfg.video_ref,
            mask_mode=cfg.mask_mode,
            anchor_ref_sec=cfg.sync_anchor_sec,
            search_range_sec=cfg.sync_range_sec,
            use_clahe=cfg.use_clahe,
            flip_ref_h=cfg.flip_ref_h,
            flip_ref_v=cfg.flip_ref_v,
            log_cb=log_cb,
            stop_check=stop_check,
        )
        cfg.start_target_sec = ini_t
        cfg.start_ref_sec = ini_r

    if cfg.mode == "copy_2d":
        res = _run_2d_with_reference(cfg, progress_cb, preview_cb, log_cb, stop_check)
    elif cfg.mode == "stabilize_2d_ref":
        res = run_gn_homography(cfg, motion="pos_scale", progress_cb=progress_cb, preview_cb=preview_cb, log_cb=log_cb, stop_check=stop_check)
    elif cfg.mode == "stabilize_auto":
        res = run_gn_homography(
            cfg, motion="homography",
            progress_cb=progress_cb, preview_cb=preview_cb, log_cb=log_cb, stop_check=stop_check,
            collect_probes=True,
        )
        probes = getattr(res, "_probe_frames", None)
        low_cache = getattr(res, "_low_cache", None)
        rob_cache = getattr(res, "_rob_cache", None)
        use_color_p = bool(cfg.color_zncc and res.auto_info.get("y_ratio", 1.0) < 0.60)
        det_model, info = classify_and_simplify_result(
            res,
            conf_threshold=(None if cfg.auto_conf else max(0.55, cfg.conf_threshold)),
            probe_frames=probes,
            use_color_probes=use_color_p,
        )
        res.auto_info.update(info)
        res.auto_info["detected_model"] = det_model
        # Liberar probes antes de un posible re-refinamiento secuencial
        if hasattr(res, "_probe_frames"):
            delattr(res, "_probe_frames")
        did_full_refit = False
        if det_model != "homography" and not (stop_check and stop_check()):
            p_px = float(info.get("persp_px_p99", 0.0))
            s_px = float(info.get("shear_px_p99", 0.0))
            r_px = float(info.get("rot_px_p99", 0.0))
            if det_model == "pos_scale":
                discarded_px = max(p_px, s_px, r_px)
            elif det_model == "similarity":
                discarded_px = max(p_px, s_px)
            else:
                discarded_px = p_px
            rob_overflow = bool(rob_cache and len(rob_cache) >= 180)
            # Si los DOF descartados tenían distorsión notable (>=8 px en esquina, p. ej.
            # capas lisas/sombras en NaughtyGirl), re-resolver toda la secuencia en el modelo
            # nativo con IRLS en vez de heredar errores de proyección algebraica 8-DOF.
            if (discarded_px >= 8.0 or rob_overflow) and res.num_frames >= 10:
                for attr in ("_low_cache", "_rob_cache"):
                    if hasattr(res, attr):
                        delattr(res, attr)
                low_cache = None
                rob_cache = None
                n_seq = refine_sequence_with_motion(
                    cfg, res, det_model, progress_cb=progress_cb, log_cb=log_cb, stop_check=stop_check
                )
                res.auto_info["native_dof_refit"] = int(n_seq)
                did_full_refit = True
        if (not did_full_refit) and det_model != "homography" and (low_cache or rob_cache):
            n_refit = refine_borderline_with_motion(
                res, det_model, low_cache or {}, use_color=use_color_p, rob_cache=rob_cache
            )
            if n_refit > 0:
                res.auto_info["borderline_refit"] = int(n_refit)
                if log_cb:
                    log_cb(f"Fine re-fit ({det_model}): {n_refit} transition/fade/IRLS frames refined in {det_model}.")
        # Liberar cachés JPEG temporales de RAM
        for attr in ("_probe_frames", "_low_cache", "_rob_cache"):
            if hasattr(res, attr):
                delattr(res, attr)
        if log_cb and "persp_px_p99" in info:
            probe_txt = ""
            if "d_hom_pos_2nd" in info:
                rej_s = f", {info['n_glitch_rejected']} glitch skipped" if info.get("n_glitch_rejected", 0) > 0 else ""
                probe_txt = (
                    f" | Edge-ZNCC verify ({info['n_probes']} peaks{rej_s}): "
                    f"Δ3D={info['d_hom_aff_2nd']:+.4f}, Δaffine={info['d_aff_sim_2nd']:+.4f}, Δrot={info['d_sim_pos_2nd']:+.4f}"
                )
            elif info.get("all_glitch"):
                probe_txt = f" | Edge-ZNCC verify: {info.get('n_glitch_rejected', 0)} glitch peaks skipped (strict SNR fallback)"
            log_cb(
                f"Auto-detected model: {res.mode_name} "
                f"(smooth p99: persp={info['persp_px_p99']:.2f}px [SNR {info.get('snr_persp', 0):.1f}], "
                f"shear={info['shear_px_p99']:.2f}px [SNR {info.get('snr_shear', 0):.1f}], "
                f"rot={info['rot_px_p99']:.2f}px / {info['rot_deg_p99']:.3f}°{probe_txt})."
            )
    elif cfg.mode == "stabilize_3d":
        res = run_gn_homography(cfg, motion="homography", progress_cb=progress_cb, preview_cb=preview_cb, log_cb=log_cb, stop_check=stop_check)
    elif cfg.mode == "stabilize_affine":
        res = run_gn_homography(cfg, motion="affine", progress_cb=progress_cb, preview_cb=preview_cb, log_cb=log_cb, stop_check=stop_check)
    elif cfg.mode == "stabilize_2d_noraw":
        res = _run_2d_no_raw_pose(cfg, progress_cb, preview_cb, log_cb, stop_check)
    else:
        raise ValueError(f"Unknown mode: {cfg.mode}")

    if inverted_mask_track and meta_orig_target is not None:
        _invert_track_result_to_target(
            res,
            orig_target=orig_target,
            orig_ref=orig_ref,
            W_t=meta_orig_target.width,
            H_t=meta_orig_target.height,
            fps_t=meta_orig_target.fps,
            start_t_sec=cfg.start_ref_sec,
            start_r_sec=cfg.start_target_sec,
        )
        res.auto_info["inverted_mask_track"] = True

    res.sync_score = sync_score

    # Post-procesado unificado (umbral adaptativo + reparación + suavizado auto/polar local o SG 2D).
    # En modo sin RAW v1.12, `solve_noraw_trajectory` ya repara, reconcilia cortes y suaviza en espacio log;
    # solo se re-suaviza aquí si el usuario elige explícitamente un perfil fijo/manual distinto de auto/off.
    cuts_detected = None
    if res.num_frames >= 2 and not (
        cfg.mode == "stabilize_2d_noraw" and cfg.smooth_preset in ("auto", "off")
    ):
        cuts, fixed = apply_postprocess(
            res,
            smooth_preset=cfg.smooth_preset,
            median_win=cfg.median_win,
            savgol_win=cfg.savgol_win,
            conf_threshold=cfg.conf_threshold,
            repair_bad=cfg.auto_repair_bad,
            respect_cuts=cfg.respect_cuts,
            from_raw=True,
            auto_conf=cfg.auto_conf,
        )
        cuts_detected = cuts
        if log_cb:
            eff_thr = res.auto_info.get("conf_threshold", cfg.conf_threshold)
            if fixed > 0:
                thr_tag = f"auto <{eff_thr:.2f}" if cfg.auto_conf else f"<{eff_thr:.2f}"
                log_cb(f"Auto-repair ({thr_tag}): {fixed} low-confidence/out-of-frame frames repaired.")
            if cfg.smooth_preset != "off":
                cut_msg = f" ({len(cuts)} cuts preserved)" if (cfg.respect_cuts and cuts) else ""
                summary = format_auto_summary(res.auto_info)
                extra = f" — {summary}" if summary else ""
                log_cb(f"Smoothing '{cfg.smooth_preset}' applied{cut_msg}{extra}.")

    # Native-alpha clipped-edge mitigation (Option 1: Feather / Option 2: Auto-Zoom Cover, v1.20)
    if res.num_frames >= 1 and cfg.alpha_edge_mode and cfg.alpha_edge_mode != "off":
        apply_alpha_edge_mitigation(
            res,
            mode=cfg.alpha_edge_mode,
            cuts=(None if cfg.respect_cuts else []),
            log_cb=log_cb,
        )

    return res


def _run_2d_with_reference(cfg: JobConfig, progress_cb, preview_cb, log_cb, stop_check) -> TrackResult:
    def log(m):
        if log_cb:
            log_cb(m)

    meta_fin = probe_video(cfg.video_target)
    meta_ref = probe_video(cfg.video_ref)
    ancho, alto = meta_fin.width, meta_fin.height
    fps_fin = meta_fin.fps
    fps_ref = meta_ref.fps

    base_fin_frame = int(round(cfg.start_target_sec * fps_fin)) + max(0, cfg.frame_start)
    base_ref_frame = int(round((cfg.start_ref_sec + max(0, cfg.frame_start) / fps_fin) * fps_ref))

    cap_fin = cv2.VideoCapture(cfg.video_target)
    cap_ref = cv2.VideoCapture(cfg.video_ref)
    cap_mask = cv2.VideoCapture(cfg.video_ext_mask) if (cfg.mask_mode == "external_alpha" and cfg.video_ext_mask) else None
    alpha_reader = None

    if cfg.mask_mode == "mov_alpha":
        try:
            alpha_reader = FFmpegAlphaReader(cfg.video_ref, meta_ref.width, meta_ref.height, start_sec=base_ref_frame / fps_ref)
        except Exception as e:
            log(f"FFmpeg alpha warning: {e}. Falling back to black-background mode.")

    exact_seek_capture(cap_fin, base_fin_frame)
    if alpha_reader is None:
        exact_seek_capture(cap_ref, base_ref_frame)
    if cap_mask is not None:
        exact_seek_capture(cap_mask, base_ref_frame)

    rem_fin = max(0, meta_fin.frame_count - base_fin_frame)
    rem_ref_in_fin = int(round(max(0, meta_ref.frame_count - base_ref_frame) * (fps_fin / max(fps_ref, 1e-6))))
    total = min(rem_fin, rem_ref_in_fin) if rem_ref_in_fin > 0 else rem_fin
    if cfg.frame_end >= 0:
        total = min(total, max(1, cfg.frame_end - max(0, cfg.frame_start) + 1))

    use_gpu = bool(cfg.use_gpu and CUDA_AVAILABLE)
    log(
        f"Mode {'Copy 2D (RAW->Target)' if cfg.mode == 'copy_2d' else 'Stabilize 2D (Ref)'} | "
        f"{total} frames ({ancho}x{alto} @ {fps_fin:.2f} fps) | "
        f"Engine: {'NVIDIA CUDA' if use_gpu else 'CPU'} | CLAHE: {'Yes' if cfg.use_clahe else 'No'}"
    )

    cx, cy = ancho / 2.0, alto / 2.0
    esc_loc, esc_glb = 0.25, 0.20
    esc_fin = float(np.clip(cfg.fine_res, 0.25, 1.0))
    w_loc, h_loc = int(round(ancho * esc_loc)), int(round(alto * esc_loc))
    w_glb, h_glb = int(round(ancho * esc_glb)), int(round(alto * esc_glb))
    w_fin, h_fin = int(round(ancho * esc_fin)), int(round(alto * esc_fin))
    escalas_globales = np.arange(cfg.scale_min, cfg.scale_max + 1e-6, max(0.01, cfg.scale_step))

    data_list = []
    conf_list = []
    last_px, last_py = cx, cy
    last_s = float(np.clip(1.0, cfg.scale_min, cfg.scale_max))
    last_coarse_score = 0.0
    ref_rel_idx = -1
    frame_ref_cur = None
    alpha_cur = None
    mask_ext_cur = None

    t0 = time.time()
    frame_i = 0

    try:
        while frame_i < total:
            if stop_check and stop_check():
                log("Process stopped by user. Keeping computed frames.")
                break

            ok_f, frame_fin = cap_fin.read()
            if not ok_f:
                break

            target_ref_rel = int(round((frame_i / fps_fin) * fps_ref))
            ok_r = True
            while ref_rel_idx < target_ref_rel:
                if alpha_reader is not None:
                    ok_r, frame_ref_cur, alpha_cur = alpha_reader.read()
                else:
                    ok_r, frame_ref_cur = cap_ref.read()
                if not ok_r:
                    break
                if cap_mask is not None:
                    _, mask_ext_cur = cap_mask.read()
                ref_rel_idx += 1
            if not ok_r or frame_ref_cur is None:
                break

            rgb_ref, mask_full = extract_rgb_and_mask(
                frame_ref_cur,
                mask_mode=cfg.mask_mode,
                target_size=(ancho, alto),
                external_mask_frame=mask_ext_cur,
                alpha_channel=alpha_cur,
                black_threshold=cfg.black_threshold,
                dilate_px=3,
                flip_h=cfg.flip_ref_h,
                flip_v=cfg.flip_ref_v,
            )

            coords = cv2.findNonZero(mask_full)
            if coords is None:
                px, py, sc, conf = last_px, last_py, last_s, 0.0
            else:
                bx, by, bw, bh = cv2.boundingRect(coords)
                raw_bcx = bx + bw / 2.0
                raw_bcy = by + bh / 2.0

                edges_raw = compute_edges(rgb_ref, use_clahe=cfg.use_clahe)
                edges_fin = compute_edges(frame_fin, use_clahe=cfg.use_clahe)
                templ_full = edges_raw[by : by + bh, bx : bx + bw]
                m_full = mask_full[by : by + bh, bx : bx + bw]

                pad_loc = max(
                    int(round(cfg.search_margin * esc_loc)),
                    int(round(max(bw, bh) * cfg.scale_max * esc_loc)) // 2 + 16,
                )
                fin_loc = cv2.resize(edges_fin, (w_loc, h_loc), interpolation=cv2.INTER_AREA)
                fin_pad_loc = cv2.copyMakeBorder(fin_loc, pad_loc, pad_loc, pad_loc, pad_loc, cv2.BORDER_CONSTANT, value=0)

                cand_loc = sorted(
                    {round(float(np.clip(last_s + d, cfg.scale_min, cfg.scale_max)), 4) for d in (-0.04, -0.02, 0.0, 0.02, 0.04)}
                )
                best_c = (-1.0, last_s, raw_bcx, raw_bcy)
                for s in cand_loc:
                    val, cx_e, cy_e = _eval_coarse_2d(fin_pad_loc, pad_loc, templ_full, m_full, bw, bh, s, esc_loc, use_gpu)
                    if val > best_c[0]:
                        best_c = (val, s, cx_e, cy_e)

                need_global = (
                    frame_i == 0
                    or best_c[0] < cfg.conf_threshold
                    or (last_coarse_score > 0 and best_c[0] < last_coarse_score * 0.78)
                )
                if need_global:
                    pad_glb = max(
                        int(round(cfg.search_margin * esc_glb)),
                        int(round(max(bw, bh) * cfg.scale_max * esc_glb)) // 2 + 16,
                    )
                    fin_glb = cv2.resize(edges_fin, (w_glb, h_glb), interpolation=cv2.INTER_AREA)
                    fin_pad_glb = cv2.copyMakeBorder(fin_glb, pad_glb, pad_glb, pad_glb, pad_glb, cv2.BORDER_CONSTANT, value=0)
                    for s in escalas_globales:
                        val, cx_e, cy_e = _eval_coarse_2d(fin_pad_glb, pad_glb, templ_full, m_full, bw, bh, float(s), esc_glb, use_gpu)
                        if val > best_c[0]:
                            best_c = (val, float(s), cx_e, cy_e)

                coarse_score, s_est, est_bcx, est_bcy = best_c

                edges_fin_f = edges_fin if esc_fin >= 0.999 else cv2.resize(edges_fin, (w_fin, h_fin), interpolation=cv2.INTER_AREA)
                cand_fin = sorted(
                    {round(float(np.clip(s_est + d, cfg.scale_min, cfg.scale_max)), 4) for d in (-0.02, -0.01, 0.0, 0.01, 0.02)}
                )
                best_f = (-1.0, s_est, est_bcx, est_bcy)
                for s in cand_fin:
                    val, f_bcx, f_bcy = _eval_fine_2d(
                        edges_fin_f, templ_full, m_full, bw, bh, s, est_bcx, est_bcy, cfg.fine_radius, esc_fin, use_gpu
                    )
                    if val > best_f[0]:
                        best_f = (val, s, f_bcx, f_bcy)

                conf, s_best, fin_bcx, fin_bcy = best_f
                ds = 0.005
                s_final = s_best
                if conf >= cfg.conf_threshold and cfg.scale_min <= s_best - ds and s_best + ds <= cfg.scale_max:
                    vm, _, _ = _eval_fine_2d(edges_fin_f, templ_full, m_full, bw, bh, s_best - ds, fin_bcx, fin_bcy, 6, esc_fin, use_gpu)
                    vp, _, _ = _eval_fine_2d(edges_fin_f, templ_full, m_full, bw, bh, s_best + ds, fin_bcx, fin_bcy, 6, esc_fin, use_gpu)
                    denom = vm - 2.0 * conf + vp
                    if abs(denom) > 1e-6 and conf >= vm and conf >= vp:
                        off = float(np.clip(0.5 * (vm - vp) / denom, -0.5, 0.5)) * ds
                        s_final = float(np.clip(s_best + off, cfg.scale_min, cfg.scale_max))

                if conf < cfg.conf_threshold:
                    px, py, sc = last_px, last_py, last_s
                else:
                    px = fin_bcx - s_final * (raw_bcx - cx)
                    py = fin_bcy - s_final * (raw_bcy - cy)
                    sc = s_final
                    last_px, last_py, last_s = px, py, sc
                    last_coarse_score = coarse_score

            # Si es estabilizar 2D con referencia, invertimos la transformación exactamente
            if cfg.mode == "stabilize_2d_ref":
                inv_s = 1.0 / max(sc, 1e-4)
                out_px = cx + (cx - px) * inv_s
                out_py = cy + (cy - py) * inv_s
                out_scale_pct = inv_s * 100.0
            else:
                out_px, out_py, out_scale_pct = px, py, sc * 100.0

            data_list.append((out_px, out_py, out_scale_pct))
            conf_list.append(conf)

            frame_i += 1
            if preview_cb and (frame_i == 1 or frame_i % 5 == 0):
                pw, ph = 640, max(180, int(round(640 * H_fin / max(W_fin, 1))))
                raw_t_s = cv2.resize(frame_fin, (pw, ph), interpolation=cv2.INTER_AREA)
                if cfg.mode == "copy_2d":
                    warped_raw = apply_transform_2d_frame(rgb_ref, out_px, out_py, out_scale_pct)
                    warped_mk = apply_transform_2d_frame(cv2.cvtColor(mask_ref, cv2.COLOR_GRAY2BGR), out_px, out_py, out_scale_pct)[:, :, 0]
                    payload = {
                        "estab": raw_t_s,
                        "raw_t": raw_t_s,
                        "ref": cv2.resize(warped_raw, (pw, ph), interpolation=cv2.INTER_AREA),
                        "mask": cv2.resize(warped_mk, (pw, ph), interpolation=cv2.INTER_NEAREST),
                        "raw_ref": cv2.resize(rgb_ref, (pw, ph), interpolation=cv2.INTER_AREA),
                        "raw_mask": cv2.resize(mask_ref, (pw, ph), interpolation=cv2.INTER_NEAREST),
                        "is_copy": True,
                    }
                else:
                    vis_st = apply_transform_2d_frame(frame_fin, out_px, out_py, out_scale_pct)
                    payload = {
                        "estab": cv2.resize(vis_st, (pw, ph), interpolation=cv2.INTER_AREA),
                        "raw_t": raw_t_s,
                        "ref": cv2.resize(rgb_ref, (pw, ph), interpolation=cv2.INTER_AREA),
                        "mask": cv2.resize(mask_ref, (pw, ph), interpolation=cv2.INTER_NEAREST),
                        "is_copy": False,
                    }
                preview_cb(payload, frame_i - 1, conf)

            if progress_cb and (frame_i % 10 == 0 or frame_i == total):
                dt = max(time.time() - t0, 1e-6)
                vel = frame_i / dt
                eta = max(0.0, (total - frame_i) / max(vel, 1e-6))
                msg = f"[{frame_i}/{total}] {vel:.1f} fps | ETA {eta:.0f}s | Conf {conf:.2f} | Pos ({out_px:.1f},{out_py:.1f}) Scale {out_scale_pct:.1f}%"
                progress_cb(frame_i, total, msg)
    finally:
        cap_fin.release()
        cap_ref.release()
        if cap_mask is not None:
            cap_mask.release()
        if alpha_reader is not None:
            alpha_reader.release()

    arr = np.array(data_list, dtype=np.float64) if data_list else np.zeros((0, 3), dtype=np.float64)
    confs = np.array(conf_list, dtype=np.float64) if conf_list else np.zeros((0,), dtype=np.float64)
    return TrackResult(
        kind="transform_2d",
        fps=fps_fin,
        width=ancho,
        height=alto,
        start_frame_ae=base_fin_frame,
        raw_data=arr.copy(),
        data=arr.copy(),
        confidences=confs,
        mode_name="Copy 2D (RAW->Target)" if cfg.mode == "copy_2d" else "Stabilize 2D (With Ref)",
        video_target_path=cfg.video_target,
        video_ref_path=cfg.video_ref,
        start_target_sec=base_fin_frame / fps_fin,
        start_ref_sec=base_ref_frame / fps_ref,
        flip_ref_h=cfg.flip_ref_h,
        flip_ref_v=cfg.flip_ref_v,
        flip_x_scale=(cfg.flip_ref_h if cfg.mode == "copy_2d" else False),
        flip_y_scale=(cfg.flip_ref_v if cfg.mode == "copy_2d" else False),
    )


def _run_2d_no_raw_pose(cfg: JobConfig, progress_cb, preview_cb, log_cb, stop_check) -> TrackResult:
    """
    Estabilización 2D sin video RAW v1.12 (compatible con mapas JD Next y .mov/.webm con alfa nativo):
    - Detección automática de canal alfa real (ProRes 4444 12-bit, VP9 alpha) con premultiplicación limpia,
      recorte ajustado al alfa para planos lejanos, deduplicación opcional `--fps` (ej. 30->25 fps) y
      recorte automático de colas finales vacías.
    - Calibración multi-hueso resistente a escorzo sobre múltiples coaches (`max_det=6`, cuantil superior).
    - Validación automática de Glow JD Next vs huesos (descarta halos shader no proporcionales al zoom).
    - Detección de cortes duros por silueta/escala y reconciliación global de saltos entre frames contiguos.
    - Anclaje al piso exacto por alfa sólido (conserva saltos individuales y puentea saltos simultáneos)
      con predicción en frames con borde inferior recortado, o cadera centrada.
    """
    def log(m):
        if log_cb:
            log_cb(m)

    meta = probe_video(cfg.video_target)
    ancho, alto = meta.width, meta.height
    src_fps = float(meta.fps or 25.0)
    out_fps = float(cfg.output_fps) if float(getattr(cfg, "output_fps", 0.0) or 0.0) > 0.1 else src_fps
    resample_fps = abs(out_fps - src_fps) > 0.05

    base_out_frame = int(round(cfg.start_target_sec * out_fps)) + max(0, cfg.frame_start)
    start_sec = base_out_frame / max(out_fps, 1e-6)
    total_est = max(0, int(round(meta.duration * out_fps)) - base_out_frame)
    if cfg.frame_end >= 0:
        total = min(max(total_est, 1), max(1, cfg.frame_end - max(0, cfg.frame_start) + 1))
    else:
        total = max(1, total_est)

    use_alpha = (cfg.mask_mode == "mov_alpha") or has_alpha_channel(cfg.video_target)
    work_w, work_h = ancho, alto
    if use_alpha and ancho > 960:
        work_w = 960
        work_h = max(16, int(round(work_w * alto / float(max(ancho, 1)))) & ~1)
    sx = ancho / float(max(work_w, 1))
    sy = alto / float(max(work_h, 1))

    scale_mode = cfg.noraw_scale_mode if cfg.noraw_scale_mode in ("bones", "glow", "hybrid") else "hybrid"
    use_glow = scale_mode in ("glow", "hybrid")

    if use_alpha:
        fps_msg = f" | Resample {src_fps:.2f} -> {out_fps:.2f} fps" if resample_fps else f" | {out_fps:.2f} fps"
        log(f"No-RAW v1.12: native alpha channel detected (analysis {work_w}x{work_h}{fps_msg}).")
    elif resample_fps:
        log(f"No-RAW v1.12: frame-rate resample {src_fps:.2f} -> {out_fps:.2f} fps.")

    model = None
    device = "cuda:0" if (cfg.use_gpu and CUDA_AVAILABLE) else "cpu"
    if YOLO_AVAILABLE:
        try:
            from ultralytics import YOLO
            log(f"Loading AI Pose model (yolov8n-pose.pt) on {device} | Scale: {scale_mode} (multi-coach)...")
            model = YOLO("yolov8n-pose.pt")
        except Exception as e:
            log(f"Could not initialize YOLO-Pose ({e}). Falling back to OpenCV / alpha.")
            model = None
    else:
        log(f"Ultralytics not installed. Falling back to OpenCV / alpha | No-RAW scale: {scale_mode}.")

    hog = None
    if model is None:
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    max_coaches = 6
    bones_list = []
    bconf_list = []
    hip_list = []
    ank_list = []
    knee_list = []
    head_list = []
    pconf_list = []
    ndet_list = []
    glow_w_list = []
    glow_c_list = []

    a_act_list = []
    a_area_list = []
    a_bh_list = []
    a_yt_list = []
    a_yb_list = []
    a_cxm_list = []
    a_cxd_list = []
    a_crop_list = []
    a_ncc_list = []
    cut_align = {}

    frame_q: "queue.Queue" = queue.Queue(maxsize=8)
    rd_stop = threading.Event()
    rd_err = []

    def _reader():
        alpha_rd = None
        cap_rd = None
        try:
            if use_alpha:
                dur_lim = ((total + 4) / out_fps) if cfg.frame_end >= 0 else 0.0
                alpha_rd = FFmpegAlphaReader(
                    cfg.video_target,
                    ancho,
                    alto,
                    start_sec=start_sec,
                    out_fps=(out_fps if resample_fps else 0.0),
                    out_size=(work_w, work_h),
                    threads=0,
                    duration_sec=dur_lim,
                )
                i_rd = 0
                while not rd_stop.is_set() and (cfg.frame_end < 0 or i_rd < total):
                    ok, bgr, alp = alpha_rd.read()
                    if not ok:
                        break
                    while not rd_stop.is_set():
                        try:
                            frame_q.put((bgr, alp), timeout=0.1)
                            break
                        except queue.Full:
                            continue
                    i_rd += 1
            else:
                cap_rd = cv2.VideoCapture(cfg.video_target)
                base_src = int(round(start_sec * src_fps))
                exact_seek_capture(cap_rd, base_src)
                src_pos = 0
                for i_rd in range(total):
                    if rd_stop.is_set():
                        break
                    if resample_fps:
                        tgt_src = int(round((i_rd / out_fps) * src_fps))
                        while src_pos < tgt_src:
                            if not cap_rd.grab():
                                return
                            src_pos += 1
                    ok, bgr = cap_rd.read()
                    if not ok:
                        break
                    src_pos += 1
                    while not rd_stop.is_set():
                        try:
                            frame_q.put((bgr, None), timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except Exception as e:
            rd_err.append(e)
        finally:
            if alpha_rd is not None:
                alpha_rd.release()
            if cap_rd is not None:
                cap_rd.release()
            frame_q.put(None)

    th = threading.Thread(target=_reader, daemon=True)
    th.start()

    # Corte temprano si tras frames activos aparece una cola final larga completamente vacía (>=3 s)
    tail_stop_thresh = max(50, int(round(out_fps * 3.0)))
    seen_active = 0
    empty_streak = 0
    last_active_idx = -1
    early_trimmed = False

    prev_alpha = None
    prev_area = 0.0
    prev_yb = np.nan
    t0 = time.perf_counter()
    frame_i = 0

    try:
        while True:
            if stop_check and stop_check():
                log("No-RAW stabilization stopped by user.")
                rd_stop.set()
                break
            item = frame_q.get()
            if item is None:
                break
            bgr_w, alp_w = item

            am = None
            is_active = True
            if alp_w is not None:
                am = extract_alpha_metrics(alp_w, ancho, alto, thresh=140)
                is_active = bool(am["active"])
                a_act_list.append(is_active)
                a_area_list.append(float(am["area_frac"]))
                a_bh_list.append(float(am["bh"]))
                a_yt_list.append(float(am["y_top"]))
                a_yb_list.append(float(am["y_bot"]))
                a_cxm_list.append(float(am["cx_mass"]))
                a_cxd_list.append(float(am["cx_mid"]))
                a_crop_list.append(int(am["crop_flags"]))
                a_ncc_list.append(int(am["n_cc"]))

                if is_active:
                    seen_active += 1
                    empty_streak = 0
                    last_active_idx = frame_i
                    # Registrar corte duro candidato con el frame alfa anterior (~40 ms de diferencia)
                    if prev_alpha is not None and prev_area > 1e-5 and am["area_frac"] > 1e-5:
                        dlsa = abs(0.5 * np.log(am["area_frac"] / prev_area))
                        dyb = abs(am["y_bot"] - prev_yb) if (np.isfinite(prev_yb) and np.isfinite(am["y_bot"])) else 0.0
                        if dlsa > 0.10 or (dyb > 0.042 * alto and dlsa > 0.045) or dyb > 0.080 * alto:
                            sr, dxf, dyf, cc_c = align_cut_silhouette_2d(prev_alpha, alp_w, ancho, alto)
                            cut_align[frame_i] = (sr, dxf, dyf, cc_c)
                    prev_alpha = alp_w
                    prev_area = float(am["area_frac"])
                    prev_yb = float(am["y_bot"])
                else:
                    empty_streak += 1
                    prev_alpha = None
                    prev_area = 0.0
                    prev_yb = np.nan

            # Inferencia pose multi-coach (omitir en frames alfa totalmente vacíos)
            kps_xy_raw = None
            kps_cf_raw = None
            rx0, ry0 = 0, 0
            pose_dict = None
            roi_box_w = None

            if is_active:
                if model is not None:
                    crop_bgr, rx0, ry0 = crop_for_pose(bgr_w, alp_w, pad_frac=0.24, bg_gray=44)
                    res = model.predict(crop_bgr, device=device, verbose=False, max_det=max_coaches)
                    if res and res[0].keypoints is not None and len(res[0].keypoints.xy) > 0:
                        kps_xy_raw = res[0].keypoints.xy.cpu().numpy()
                        kps_cf_raw = (
                            res[0].keypoints.conf.cpu().numpy()
                            if res[0].keypoints.conf is not None
                            else np.ones(kps_xy_raw.shape[:2], dtype=np.float32)
                        )
                    pose_dict = extract_multicoach_pose(
                        kps_xy_raw, kps_cf_raw,
                        x0=rx0, y0=ry0, sx=sx, sy=sy,
                        alpha_u8=alp_w, max_coaches=max_coaches, min_kp_conf=0.35,
                    )
                else:
                    src_det = composite_alpha_bgr(bgr_w, alp_w, (40, 40, 40)) if alp_w is not None else bgr_w
                    dw = min(640, work_w)
                    dh = max(16, int(round(dw * work_h / float(max(work_w, 1)))))
                    small = cv2.resize(src_det, (dw, dh))
                    sbx = ancho / float(dw)
                    sby = alto / float(dh)
                    rects, weights = hog.detectMultiScale(small, winStride=(8, 8), padding=(8, 8), scale=1.05)
                    pose_dict = extract_multicoach_pose(None, None, max_coaches=max_coaches)
                    if len(rects) > 0:
                        order = np.argsort(weights)[::-1][:max_coaches]
                        for ki, bi in enumerate(order):
                            rx, ry, rw, rh = rects[bi]
                            pose_dict["bones"][ki, 0] = (rh * sby) / 3.1
                            pose_dict["bconf"][ki, 0] = float(np.clip(weights[bi], 0.30, 0.85))
                            pose_dict["hip_xy"][ki] = [(rx + 0.5 * rw) * sbx, (ry + 0.5 * rh) * sby]
                            pose_dict["ank_y"][ki] = (ry + rh) * sby
                            pose_dict["pconf"][ki] = float(np.clip(weights[bi], 0.30, 0.85))
                        pose_dict["n_det"] = np.int32(len(order))

                if am is not None:
                    bx1, by1, bx2, by2 = am["bbox"]
                    roi_box_w = (int(bx1 / sx), int(by1 / sy), max(10, int((bx2 - bx1) / sx)), max(10, int((by2 - by1) / sy)))
            else:
                pose_dict = extract_multicoach_pose(None, None, max_coaches=max_coaches)

            bones_list.append(pose_dict["bones"])
            bconf_list.append(pose_dict["bconf"])
            hip_list.append(pose_dict["hip_xy"])
            ank_list.append(pose_dict["ank_y"])
            knee_list.append(pose_dict["knee_y"])
            head_list.append(pose_dict["head_y"])
            pconf_list.append(pose_dict["pconf"])
            ndet_list.append(int(pose_dict["n_det"]))

            glow_w, glow_conf, glow_samples = (0.0, 0.0, 0)
            if use_glow and is_active:
                fr_glow = composite_alpha_bgr(bgr_w, alp_w, (0, 0, 0)) if alp_w is not None else bgr_w
                kp0 = (kps_xy_raw[0] + np.array([rx0, ry0])) if (kps_xy_raw is not None and len(kps_xy_raw) > 0) else None
                kc0 = kps_cf_raw[0] if (kps_cf_raw is not None and len(kps_cf_raw) > 0) else None
                gw_r, glow_conf, glow_samples = measure_coach_glow_width(
                    fr_glow, roi_box=roi_box_w, keypoints=kp0, kp_conf=kc0,
                )
                glow_w = float(gw_r) * sx
            glow_w_list.append(glow_w)
            glow_c_list.append(glow_conf)

            frame_i += 1
            nd_cur = int(pose_dict["n_det"])
            pc_cur = float(np.mean(pose_dict["pconf"][:nd_cur])) if nd_cur > 0 else 0.0
            comb_conf = (
                glow_conf if scale_mode == "glow"
                else (0.5 * pc_cur + 0.5 * glow_conf if scale_mode == "hybrid" else pc_cur)
            )

            if preview_cb and (frame_i == 1 or frame_i % 5 == 0):
                vis = composite_alpha_bgr(bgr_w, alp_w, (18, 18, 22)) if alp_w is not None else bgr_w.copy()
                if roi_box_w is not None:
                    x0b, y0b, bwb, bhb = roi_box_w
                    cv2.rectangle(vis, (x0b, y0b), (x0b + bwb, y0b + bhb), (60, 180, 255), 2)
                if am is not None and is_active and np.isfinite(am["y_bot"]):
                    cv2.circle(vis, (int(am["cx_mass"] / sx), int(am["y_bot"] / sy)), 7, (0, 255, 120), -1)
                cv2.putText(
                    vis,
                    f"Coaches: {nd_cur}" + (f" | Glow: {glow_w:.1f}px" if use_glow else ""),
                    (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2,
                )
                preview_cb(vis, frame_i - 1, comb_conf)

            if progress_cb and (frame_i % 15 == 0 or frame_i == total):
                vel = frame_i / max(time.perf_counter() - t0, 1e-6)
                eta = max(0.0, (total - frame_i) / max(vel, 1e-6))
                extra = f" | Coaches {nd_cur}" + (f" | Glow {glow_w:.1f}px" if use_glow else "")
                progress_cb(frame_i, total, f"[{frame_i}/{total}] {vel:.1f} fps | ETA {eta:.0f}s | Conf {comb_conf:.2f}{extra}")

            if use_alpha and cfg.frame_end < 0 and seen_active >= 25 and empty_streak >= tail_stop_thresh:
                early_trimmed = True
                log(
                    f"Empty alpha tail detected ({empty_streak} frames since f={last_active_idx + 1}); "
                    f"stopping reader and trimming to {last_active_idx + 1} active frames."
                )
                rd_stop.set()
                break
    finally:
        rd_stop.set()
        while not frame_q.empty():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=4.0)

    if rd_err:
        raise rd_err[0]

    # Auto-recorte de cola final vacía en videos con canal alfa
    n_raw = frame_i
    n_keep = n_raw
    if use_alpha and last_active_idx >= 0 and last_active_idx + 1 < n_raw:
        n_keep = last_active_idx + 1
        if not early_trimmed:
            log(f"Trailing alpha tail automatically trimmed: {n_raw} -> {n_keep} active frames.")

    if n_keep <= 0:
        return TrackResult(
            kind="transform_2d", fps=out_fps, width=ancho, height=alto, start_frame_ae=base_out_frame,
            mode_name="Stabilize 2D No-RAW", video_target_path=cfg.video_target,
        )

    bones_arr = np.asarray(bones_list[:n_keep], dtype=np.float32)
    bconf_arr = np.asarray(bconf_list[:n_keep], dtype=np.float32)
    hip_arr = np.asarray(hip_list[:n_keep], dtype=np.float32)
    ank_arr = np.asarray(ank_list[:n_keep], dtype=np.float32)
    knee_arr = np.asarray(knee_list[:n_keep], dtype=np.float32)
    head_arr = np.asarray(head_list[:n_keep], dtype=np.float32)
    pconf_arr = np.asarray(pconf_list[:n_keep], dtype=np.float32)
    ndet_arr = np.asarray(ndet_list[:n_keep], dtype=np.int32)
    glow_w_arr = np.asarray(glow_w_list[:n_keep], dtype=np.float32)
    glow_c_arr = np.asarray(glow_c_list[:n_keep], dtype=np.float32)

    kw_alpha = {}
    if use_alpha and len(a_act_list) >= n_keep:
        kw_alpha = {
            "alpha_active": np.asarray(a_act_list[:n_keep], dtype=bool),
            "alpha_area": np.asarray(a_area_list[:n_keep], dtype=np.float32),
            "alpha_bh": np.asarray(a_bh_list[:n_keep], dtype=np.float32),
            "alpha_y_top": np.asarray(a_yt_list[:n_keep], dtype=np.float32),
            "alpha_y_bot": np.asarray(a_yb_list[:n_keep], dtype=np.float32),
            "alpha_cx_mass": np.asarray(a_cxm_list[:n_keep], dtype=np.float32),
            "alpha_cx_mid": np.asarray(a_cxd_list[:n_keep], dtype=np.float32),
            "alpha_crop": np.asarray(a_crop_list[:n_keep], dtype=np.int32),
            "alpha_n_cc": np.asarray(a_ncc_list[:n_keep], dtype=np.int32),
        }

    # Filtrar cut_align al rango activo conservado
    cut_align_keep = {int(k): v for k, v in cut_align.items() if 0 < int(k) < n_keep}

    if getattr(cfg, "noraw_cache_path", ""):
        try:
            ca_keys = np.array(sorted(cut_align_keep.keys()), dtype=np.int32)
            ca_vals = np.array([cut_align_keep[int(k)] for k in ca_keys], dtype=np.float64) if len(ca_keys) else np.zeros((0, 4), dtype=np.float64)
            np.savez_compressed(
                cfg.noraw_cache_path,
                width=np.int32(ancho), height=np.int32(alto), fps=np.float64(out_fps),
                src_fps=np.float64(src_fps), base_frame=np.int32(base_out_frame),
                bones=bones_arr, bconf=bconf_arr, hip_xy=hip_arr, ank_y=ank_arr,
                knee_y=knee_arr, head_y=head_arr, pconf=pconf_arr, n_det=ndet_arr,
                glow_w=glow_w_arr, glow_conf=glow_c_arr,
                cut_align_keys=ca_keys, cut_align_vals=ca_vals,
                **kw_alpha,
            )
            log(f"Raw No-RAW cache saved: {cfg.noraw_cache_path}")
        except Exception as e:
            log(f"Warning: could not save No-RAW cache ({e}).")

    out_data, confs, cuts, diag = solve_noraw_trajectory(
        width=ancho,
        height=alto,
        fps=out_fps,
        bones=bones_arr,
        bconf=bconf_arr,
        hip_xy=hip_arr,
        ank_y=ank_arr,
        knee_y=knee_arr,
        pconf=pconf_arr,
        anchor_mode=cfg.noraw_anchor,
        scale_mode=scale_mode,
        respect_cuts=cfg.respect_cuts,
        conf_threshold=cfg.conf_threshold,
        glow_w=glow_w_arr if use_glow else None,
        glow_conf=glow_c_arr if use_glow else None,
        cut_align=cut_align_keep,
        **kw_alpha,
    )

    dt_tot = max(time.perf_counter() - t0, 1e-6)
    ginfo = diag.get("glow", {})
    if use_glow and not ginfo.get("used", False) and ginfo.get("reason"):
        log(f"Glow automatically discarded ({ginfo['reason']}) -> using multi-bone scale.")
    elif use_glow and ginfo.get("used", False):
        log(f"Glow validated vs bones (corr={ginfo['corr']:+.2f}, slope={ginfo['slope']:+.2f}).")

    eff_mode = diag.get("eff_scale_mode", scale_mode)
    log(
        f"No-RAW v1.12 ready in {dt_tot:.1f}s ({n_raw / dt_tot:.1f} fps): "
        f"{n_keep}F @ {out_fps:.2f} fps | Ref H={diag['ref_h_px']:.0f}px, Floor Y={diag['ref_ay_px']:.0f}px | "
        f"Scale {diag['scale_min_pct']:.1f}%..{diag['scale_max_pct']:.1f}% (med {diag['scale_med_pct']:.1f}%) | "
        f"Cuts: {diag['n_cuts']} ({diag['n_cut_reconciled']} reconciled) | "
        f"Coaches med={float(np.median(ndet_arr)):.0f}."
    )

    scale_lbl = {"bones": "Multi-Bone", "glow": "JD Next Glow", "hybrid": "Hybrid Bones+Glow"}.get(eff_mode, eff_mode)
    if use_alpha:
        scale_lbl = f"Alpha+{scale_lbl}"
    anc_lbl = "Floor" if cfg.noraw_anchor == "floor" else "Hip"
    return TrackResult(
        kind="transform_2d",
        fps=out_fps,
        width=ancho,
        height=alto,
        start_frame_ae=base_out_frame,
        raw_data=out_data.copy(),
        data=out_data.copy(),
        confidences=confs,
        mode_name=f"No-RAW ({scale_lbl} / {anc_lbl})",
        video_target_path=cfg.video_target,
        start_target_sec=start_sec,
        auto_info=diag,
    )


def render_result_video(
    result: TrackResult,
    out_path: str,
    render_mode: str = "stabilized",      # stabilized | raw_over_target | diff
    mask_mode: str = "auto",
    use_nvenc: bool = True,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
):
    """Renderiza el video final usando los keyframes actuales (ya suavizados/reparados)."""
    if not result.video_target_path:
        raise RuntimeError("No source video associated with this result.")

    n = result.num_frames
    if n == 0:
        raise RuntimeError("No keyframes to render.")

    need_ref = bool(render_mode in ("raw_over_target", "diff") and result.video_ref_path)
    if need_ref and (mask_mode == "auto" or (mask_mode == "packed_2_3" and not is_packed_thumbnail(result.video_ref_path))):
        mask_mode, _ = detect_reference_mask_mode(result.video_ref_path)

    meta_t = probe_video(result.video_target_path)
    fps_t = float(meta_t.fps or result.fps)
    resample_t = abs(fps_t - float(result.fps)) > 0.05
    alpha_t = has_alpha_channel(result.video_target_path) or (
        (not need_ref) and mask_mode == "mov_alpha"
    )
    out_ext = os.path.splitext(out_path)[1].lower()
    keep_alpha = bool(alpha_t and render_mode == "stabilized" and out_ext in (".mov", ".webm"))
    feather_sched = result.edge_feather if result.edge_feather is not None else None
    feather_spans = getattr(result, "edge_feather_spans", None)

    exporter = VideoExporter(
        out_path,
        result.width,
        result.height,
        result.fps,
        use_nvenc=use_nvenc,
        with_alpha=keep_alpha,
    )
    frame_q: "queue.Queue" = queue.Queue(maxsize=10)
    rd_stop = threading.Event()
    rd_err = []

    def _rd():
        alpha_rd = None
        cap_t = None
        cap_r = None
        fps_r = result.fps
        try:
            if alpha_t:
                alpha_rd = FFmpegAlphaReader(
                    result.video_target_path,
                    meta_t.width,
                    meta_t.height,
                    start_sec=float(result.start_target_sec or 0.0),
                    out_fps=(float(result.fps) if resample_t else 0.0),
                    threads=0,
                    duration_sec=(n + 4) / max(float(result.fps), 1e-6),
                )
            else:
                cap_t = cv2.VideoCapture(result.video_target_path)
                base_src = int(round(float(result.start_target_sec or 0.0) * fps_t)) if resample_t else result.start_frame_ae
                exact_seek_capture(cap_t, base_src)
            if need_ref:
                meta_r = probe_video(result.video_ref_path)
                fps_r = meta_r.fps
                cap_r = cv2.VideoCapture(result.video_ref_path)
                exact_seek_capture(cap_r, int(round(result.start_ref_sec * fps_r)))
            ref_idx = -1
            src_pos = 0
            fr_r = None
            for i in range(n):
                if rd_stop.is_set():
                    break
                a_out = None
                if alpha_rd is not None:
                    ok_t, bgr_t, a_t = alpha_rd.read()
                    if not ok_t:
                        break
                    if feather_sched is not None and i < len(feather_sched):
                        sp_i = feather_spans[i] if (feather_spans is not None and i < len(feather_spans)) else None
                        a_t = apply_directional_alpha_feather(a_t, feather_sched[i], frame_spans=sp_i)
                    fr_t = composite_alpha_bgr(bgr_t, a_t, (0, 0, 0))
                    if keep_alpha:
                        a_out = a_t
                else:
                    if resample_t:
                        tgt_t = int(round((i / float(result.fps)) * fps_t))
                        while src_pos < tgt_t:
                            if not cap_t.grab():
                                return
                            src_pos += 1
                    ok_t, fr_t = cap_t.read()
                    if not ok_t:
                        break
                    src_pos += 1
                    if feather_sched is not None and i < len(feather_sched):
                        sp_i = feather_spans[i] if (feather_spans is not None and i < len(feather_spans)) else None
                        fr_t = apply_directional_bgr_feather(fr_t, feather_sched[i], frame_spans=sp_i)
                if cap_r is not None:
                    tgt_r = int(round((i / result.fps) * fps_r))
                    while ref_idx < tgt_r:
                        ok_r, fr_r = cap_r.read()
                        if not ok_r:
                            break
                        ref_idx += 1
                while not rd_stop.is_set():
                    try:
                        frame_q.put((i, fr_t, fr_r, a_out), timeout=0.1)
                        break
                    except queue.Full:
                        continue
        except Exception as e:
            rd_err.append(e)
        finally:
            if alpha_rd is not None:
                alpha_rd.release()
            if cap_t is not None:
                cap_t.release()
            if cap_r is not None:
                cap_r.release()
            frame_q.put(None)

    th = threading.Thread(target=_rd, daemon=True)
    th.start()
    t0 = time.perf_counter()

    try:
        while True:
            if stop_check and stop_check():
                rd_stop.set()
                break
            item = frame_q.get()
            if item is None:
                break
            i, fr_t, fr_r, a_t = item

            if result.kind == "corner_pin_3d":
                H = corners_to_homography(result.data[i], result.width, result.height)
                out_fr = cv2.warpPerspective(fr_t, H, (result.width, result.height), flags=cv2.INTER_CUBIC)
                if keep_alpha and a_t is not None:
                    a_w = cv2.warpPerspective(a_t, H, (result.width, result.height), flags=cv2.INTER_LINEAR)
                    inv_a = np.where(a_w > 0, 255.0 / np.maximum(a_w.astype(np.float32), 1.0), 0.0)[:, :, None]
                    rgb_s = np.clip(out_fr.astype(np.float32) * inv_a, 0, 255).astype(np.uint8)
                    out_fr = np.dstack([rgb_s, a_w])
                elif render_mode in ("raw_over_target", "diff") and fr_r is not None:
                    rgb_r, m_r = extract_rgb_and_mask(
                        fr_r, mask_mode=mask_mode, target_size=(result.width, result.height),
                        flip_h=result.flip_ref_h, flip_v=result.flip_ref_v,
                    )
                    if render_mode == "diff":
                        out_fr = np.clip(cv2.absdiff(out_fr, rgb_r).astype(np.float32) * 2.0, 0, 255).astype(np.uint8)
                    else:
                        alpha = (m_r.astype(np.float32) / 255.0 * 0.45)[:, :, None]
                        out_fr = np.clip(rgb_r * alpha + out_fr * (1.0 - alpha), 0, 255).astype(np.uint8)
            else:
                px, py, sc = result.data[i]
                if render_mode in ("raw_over_target", "diff") and fr_r is not None:
                    rgb_r, m_r = extract_rgb_and_mask(fr_r, mask_mode=mask_mode, target_size=(result.width, result.height), flip_h=result.flip_ref_h, flip_v=result.flip_ref_v)
                    warped_r = apply_transform_2d_frame(rgb_r, px, py, sc, interp=cv2.INTER_CUBIC)
                    if render_mode == "diff":
                        out_fr = cv2.absdiff(fr_t, warped_r)
                    else:
                        warped_m = apply_transform_2d_frame(cv2.cvtColor(m_r, cv2.COLOR_GRAY2BGR), px, py, sc)[:, :, 0]
                        alpha = (warped_m.astype(np.float32) / 255.0)[:, :, None]
                        out_fr = np.clip(warped_r * alpha + fr_t * (1.0 - alpha), 0, 255).astype(np.uint8)
                else:
                    out_fr = apply_transform_2d_frame(fr_t, px, py, sc, interp=cv2.INTER_CUBIC)
                    if keep_alpha and a_t is not None:
                        a_w = apply_transform_2d_frame(a_t, px, py, sc, interp=cv2.INTER_LINEAR)
                        inv_a = np.where(a_w > 0, 255.0 / np.maximum(a_w.astype(np.float32), 1.0), 0.0)[:, :, None]
                        rgb_s = np.clip(out_fr.astype(np.float32) * inv_a, 0, 255).astype(np.uint8)
                        out_fr = np.dstack([rgb_s, a_w])

            exporter.write(out_fr)
            if progress_cb and ((i + 1) % 15 == 0 or i + 1 == n):
                vel = (i + 1) / max(time.perf_counter() - t0, 1e-6)
                progress_cb(i + 1, n, f"Rendering [{i + 1}/{n}] {vel:.1f} fps...")
    finally:
        rd_stop.set()
        while not frame_q.empty():
            try:
                frame_q.get_nowait()
            except queue.Empty:
                break
        th.join(timeout=3.0)
        exporter.release()
    if rd_err:
        raise rd_err[0]
