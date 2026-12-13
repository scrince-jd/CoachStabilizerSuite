import time
from typing import Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from .auto_tune import color_grad_mag, color_grad_mag_u8
from .filters import is_valid_homography
from .precise import gn_ic_align, gn_ic_align_per_component
from .video_io import (
    FFmpegAlphaReader,
    compute_gray,
    detect_reference_mask_mode,
    extract_rgb_and_mask,
    is_packed_thumbnail,
    looks_like_reference_video,
)


def _match_sift(matcher, kp_ref, des_ref, kp_fin, des_fin, w: int, h: int, ratio: float = 0.77):
    if des_ref is None or des_fin is None or len(des_ref) < 8 or len(des_fin) < 8:
        return 0, None
    matches = matcher.knnMatch(des_ref, des_fin, k=2)
    good = [p[0] for p in matches if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    if len(good) < 8:
        return 0, None
    pts_ref = np.float32([kp_ref[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts_fin = np.float32([kp_fin[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, inliers = cv2.findHomography(pts_fin, pts_ref, cv2.RANSAC, 5.0)
    if H is None or inliers is None or not is_valid_homography(H, w, h, max_persp=0.005):
        return 0, None
    return int(inliers.sum()), (H.astype(np.float64) / float(H[2, 2]))


def _coarse_edge_template_H(
    rgb_fin: np.ndarray,
    anc: dict,
    w: int,
    h: int,
) -> Tuple[float, Optional[np.ndarray]]:
    """Respaldo multi-escala por magnitud de gradiente (inmune a recolor e inversión R↔B)."""
    tw_s, th_s = 240, max(68, int(round(240 * h / max(w, 1))))
    te = color_grad_mag(cv2.resize(rgb_fin, (tw_s, th_s), interpolation=cv2.INTER_AREA)).astype(np.float32)
    tpl_full = anc.get("edge_tpl")
    if tpl_full is None:
        return 0.0, None
    bx0, by0 = anc["edge_origin"]
    sx_up = w / float(tw_s)
    sy_up = h / float(th_s)
    best = (-1.0, 1.0, (0, 0))
    for sv in (0.42, 0.52, 0.62, 0.72, 0.82, 0.92, 1.02, 1.12):
        tw = max(8, int(round(tpl_full.shape[1] * sv)))
        th = max(8, int(round(tpl_full.shape[0] * sv)))
        if tw >= tw_s - 2 or th >= th_s - 2:
            continue
        res = cv2.matchTemplate(te, cv2.resize(tpl_full, (tw, th), interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
        _, mv, _, ml = cv2.minMaxLoc(res)
        if mv > best[0]:
            best = (float(mv), float(sv), ml)
    mv, sv, (lx, ly) = best
    if mv < 0.15:
        return 0.0, None
    inv_s = 1.0 / sv
    H = np.array(
        [[inv_s, 0.0, sx_up * (bx0 - lx * inv_s)], [0.0, inv_s, sy_up * (by0 - ly * inv_s)], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return mv, (H if is_valid_homography(H, w, h, max_persp=0.005) else None)


def _read_frames_by_indices(path: str, indices: List[int], stop_check=None) -> Dict[int, np.ndarray]:
    need = {i for i in indices if i >= 0}
    if not need:
        return {}
    max_i = max(need)
    out: Dict[int, np.ndarray] = {}
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return out
    try:
        idx = 0
        while idx <= max_i:
            if stop_check and stop_check():
                raise InterruptedError("Synchronization canceled.")
            if idx in need:
                ok, fr = cap.read()
                if not ok:
                    break
                out[idx] = fr
            else:
                if not cap.grab():
                    break
            idx += 1
    finally:
        cap.release()
    return out


def _score_offset_zncc(
    anclas: List[dict],
    fin_frames: Dict[int, dict],
    dt_frames: int,
    fps_fin: float,
    matcher,
    w: int,
    h: int,
    use_edge_fallback: bool = False,
) -> Tuple[float, int]:
    """
    Evalúa un desfase exacto en frames usando SIFT (gris + respaldo bordes) y
    refinamiento GN-IC tomando el mejor entre luminancia Y y RGB por canal
    (inmune a thumbnails recolorizados / R↔B invertido y a tintes de iluminación).
    """
    cc_vals = []
    inl_sum = 0
    last_H = None
    for anc in anclas:
        tf = int(round(anc["t_ref"] * fps_fin)) + dt_frames
        entry = fin_frames.get(tf)
        if entry is None:
            continue
        rgb_f = entry["rgb"]
        gray_f = entry["gray"]
        kp_f, des_f = entry["sift_y"]
        inl, H0 = _match_sift(matcher, anc["kp"], anc["des"], kp_f, des_f, w, h)
        H_e = None
        if inl < 10 and "sift_e" in entry and anc.get("des_e") is not None:
            kp_e, des_e = entry["sift_e"]
            inl_e, H_e = _match_sift(matcher, anc["kp_e"], anc["des_e"], kp_e, des_e, w, h, ratio=0.79)
            if inl_e > inl:
                inl = inl_e
        inl_sum += inl

        cands = [H_x for H_x in (H0, H_e, last_H) if H_x is not None]
        if not cands and use_edge_fallback:
            _, H_tpl = _coarse_edge_template_H(rgb_f, anc, w, h)
            if H_tpl is not None:
                cands.append(H_tpl)

        best_c = 0.0
        for cand_H in cands:
            # 1) Probar luminancia Y primero (3x más rápida e inmune a recolorización R↔B)
            cc_y, Hy, vis_y = gn_ic_align(
                gray_f, anc["gray"], anc["mask"], cand_H,
                motion="homography", max_iter=18, eps=0.015, blur_sigma=0.0, roi_margin=56, min_vis=0.45,
            )
            if Hy is not None and is_valid_homography(Hy, w, h, max_persp=0.005) and vis_y >= 0.45:
                if cc_y > best_c:
                    best_c = cc_y
                    if cc_y >= 0.72:
                        last_H = Hy
            if best_c >= 0.88:
                break
            # 1b) Si hay reflector individual / brillo desigual entre coaches, evaluar ZNCC por coach
            if best_c < 0.86:
                cc_pc, Hpc, vis_pc = gn_ic_align_per_component(
                    gray_f, anc["gray"], anc["mask"], cand_H,
                    motion="homography", max_iter=16, eps=0.015, blur_sigma=0.0, roi_margin=56, min_vis=0.45,
                )
                if Hpc is not None and is_valid_homography(Hpc, w, h, max_persp=0.005) and vis_pc >= 0.45 and cc_pc > best_c + 0.05:
                    best_c = cc_pc
                    if cc_pc >= 0.76:
                        last_H = Hpc
                if best_c >= 0.88:
                    break
            # 2) Si Y no llegó a 0.88, probar RGB por canal (mapas con tintes de color como DontStart)
            cc_r, Hr, vis_r = gn_ic_align(
                rgb_f, anc["rgb"], anc["mask"], cand_H,
                motion="homography", max_iter=15, eps=0.02, blur_sigma=0.0, roi_margin=48, min_vis=0.45,
            )
            if Hr is not None and is_valid_homography(Hr, w, h, max_persp=0.005) and vis_r >= 0.45:
                if cc_r > best_c:
                    best_c = cc_r
                    if cc_r >= 0.76:
                        last_H = Hr
            if best_c >= 0.88:
                break
        cc_vals.append(best_c)
    if not cc_vals:
        return 0.0, 0
    return float(np.mean(cc_vals)), inl_sum


def detect_video_offset(
    video_target: str,
    video_ref: str,
    mask_mode: str = "auto_black",
    anchor_ref_sec: float = 20.0,
    search_range_sec: float = 20.0,
    use_clahe: bool = False,
    flip_ref_h: bool = False,
    flip_ref_v: bool = False,
    log_cb: Optional[Callable[[str], None]] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    stop_check: Optional[Callable[[], bool]] = None,
) -> Tuple[float, float, int]:
    """
    Detecta el desfase visual exacto al fotograma entre video_target (Terminado) y video_ref (Thumbnail/RAW).
    1) Verifica primero los desfases naturales (diferencia exacta de frames y 0) con SIFT + GN-IC ZNCC (~2-3s).
    2) Si no hay pico nítido, barre la ventana completa ±search_range_sec y refina los candidatos con ZNCC.
    Devuelve (inicio_target_seg, inicio_ref_seg, score_inliers).
    """
    def log(msg: str):
        if log_cb:
            log_cb(msg)

    if (
        mask_mode in ("auto", "auto_black", "packed_2_3", "mov_alpha")
        and (not looks_like_reference_video(video_ref))
        and looks_like_reference_video(video_target)
    ):
        det_t_m, _ = detect_reference_mask_mode(video_target)
        ini_r_sw, ini_t_sw, sc_sw = detect_video_offset(
            video_ref, video_target, mask_mode=det_t_m,
            anchor_ref_sec=anchor_ref_sec, search_range_sec=search_range_sec,
            use_clahe=use_clahe, flip_ref_h=flip_ref_h, flip_ref_v=flip_ref_v,
            log_cb=log_cb, progress_cb=progress_cb, stop_check=stop_check,
        )
        return ini_t_sw, ini_r_sw, sc_sw

    if mask_mode == "auto" or (mask_mode == "packed_2_3" and not is_packed_thumbnail(video_ref)):
        mask_mode, _ = detect_reference_mask_mode(video_ref)

    t0 = time.perf_counter()
    cap_fin = cv2.VideoCapture(video_target)
    cap_ref = cv2.VideoCapture(video_ref)
    if not cap_fin.isOpened() or not cap_ref.isOpened():
        cap_fin.release()
        cap_ref.release()
        raise FileNotFoundError("Could not open the final video or the reference video.")

    w_fin = int(cap_fin.get(cv2.CAP_PROP_FRAME_WIDTH))
    h_fin = int(cap_fin.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_fin = float(cap_fin.get(cv2.CAP_PROP_FPS) or 25.0)
    fps_ref = float(cap_ref.get(cv2.CAP_PROP_FPS) or fps_fin)
    total_fin = int(cap_fin.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_ref = int(cap_ref.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    w_ref_raw = int(cap_ref.get(cv2.CAP_PROP_FRAME_WIDTH) or w_fin)
    h_ref_raw = int(cap_ref.get(cv2.CAP_PROP_FRAME_HEIGHT) or h_fin)
    cap_fin.release()
    dur_ref = total_ref / max(fps_ref, 1e-6)

    if dur_ref > 0 and anchor_ref_sec > dur_ref - 8.0:
        anchor_ref_sec = max(2.0, dur_ref * 0.35)

    w = 640
    h = max(120, int(round(w * h_fin / max(w_fin, 1))))
    tw_s, th_s = 240, max(68, int(round(240 * h / max(w, 1))))
    sift = cv2.SIFT_create(nfeatures=1200)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    kern_e = np.ones((5, 5), np.uint8)

    offsets_ancla = [0.0, 1.8, 3.6, 5.4, 7.2]

    def _collect_anchors(start_sec_a: float, min_mask_px: Optional[int] = None) -> List[dict]:
        frames_obj_a = [int(round((start_sec_a + dt) * fps_ref)) for dt in offsets_ancla]
        max_frame_a = max(frames_obj_a) + int(round(6.0 * fps_ref))
        if min_mask_px is None:
            min_mask_px = max(1200, int(0.006 * w * h))
        min_gap_f = max(15, int(round(1.0 * fps_ref)))
        out_a: List[dict] = []
        sig_a = 0
        last_taken = -10**9
        if mask_mode == "mov_alpha":
            try:
                f0 = frames_obj_a[0]
                dur_a = max(1.0, (max_frame_a - f0 + 5) / max(fps_ref, 1e-6))
                ard = FFmpegAlphaReader(video_ref, w_ref_raw, h_ref_raw, start_sec=f0 / max(fps_ref, 1e-6), out_size=(w, h), threads=2, duration_sec=dur_a)
                try:
                    idx_a = f0
                    while idx_a <= max_frame_a and sig_a < len(frames_obj_a):
                        if stop_check and stop_check():
                            raise InterruptedError("Synchronization canceled.")
                        ok_a, fr_a, alp_a = ard.read()
                        if not ok_a or fr_a is None:
                            break
                        if idx_a < frames_obj_a[sig_a] or (idx_a - last_taken) < min_gap_f:
                            idx_a += 1
                            continue
                        rgb, mask = extract_rgb_and_mask(
                            fr_a, mask_mode="mov_alpha", target_size=(w, h), alpha_channel=alp_a,
                            alpha_threshold=210, erode_px=1, flip_h=flip_ref_h, flip_v=flip_ref_v,
                        )
                        if cv2.countNonZero(mask) >= min_mask_px:
                            gris = compute_gray(rgb, use_clahe=use_clahe)
                            kp, des = sift.detectAndCompute(gris, mask)
                            mask_d = cv2.dilate(mask, kern_e)
                            edge_u8 = color_grad_mag_u8(rgb)
                            kp_e, des_e = sift.detectAndCompute(edge_u8, mask_d)
                            if (des is not None and len(kp) >= 10) or (des_e is not None and len(kp_e) >= 10):
                                rs_s = cv2.resize(rgb, (tw_s, th_s), interpolation=cv2.INTER_AREA)
                                mk_s = cv2.resize(mask_d, (tw_s, th_s), interpolation=cv2.INTER_NEAREST)
                                ys_s, xs_s = np.where(mk_s > 0)
                                e_tpl, e_org = None, (0, 0)
                                if len(xs_s) >= 40:
                                    bx0, bx1 = max(0, int(xs_s.min()) - 1), min(tw_s, int(xs_s.max()) + 2)
                                    by0, by1 = max(0, int(ys_s.min()) - 1), min(th_s, int(ys_s.max()) + 2)
                                    e_tpl = (color_grad_mag(rs_s)[by0:by1, bx0:bx1] * (mk_s[by0:by1, bx0:bx1] > 0)).astype(np.float32)
                                    e_org = (bx0, by0)
                                out_a.append({
                                    "t_ref": idx_a / fps_ref, "rgb": rgb, "gray": cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY),
                                    "mask": mask, "kp": kp, "des": des, "kp_e": kp_e, "des_e": des_e,
                                    "edge_tpl": e_tpl, "edge_origin": e_org,
                                })
                                last_taken = idx_a
                                sig_a += 1
                        idx_a += 1
                finally:
                    ard.release()
                return out_a
            except InterruptedError:
                raise
            except Exception:
                pass
        cap_r = cv2.VideoCapture(video_ref)
        try:
            idx_a = 0
            while idx_a <= max_frame_a and sig_a < len(frames_obj_a):
                if stop_check and stop_check():
                    raise InterruptedError("Synchronization canceled.")
                if idx_a < frames_obj_a[sig_a] or (idx_a - last_taken) < min_gap_f:
                    if not cap_r.grab():
                        break
                    idx_a += 1
                    continue
                ok, fr = cap_r.read()
                if not ok:
                    break
                rgb, mask = extract_rgb_and_mask(
                    fr, mask_mode=mask_mode, target_size=(w, h),
                    alpha_threshold=210, erode_px=1, flip_h=flip_ref_h, flip_v=flip_ref_v,
                )
                if cv2.countNonZero(mask) >= min_mask_px:
                    gris = compute_gray(rgb, use_clahe=use_clahe)
                    kp, des = sift.detectAndCompute(gris, mask)
                    mask_d = cv2.dilate(mask, kern_e)
                    edge_u8 = color_grad_mag_u8(rgb)
                    kp_e, des_e = sift.detectAndCompute(edge_u8, mask_d)
                    if (des is not None and len(kp) >= 10) or (des_e is not None and len(kp_e) >= 10):
                        rs_s = cv2.resize(rgb, (tw_s, th_s), interpolation=cv2.INTER_AREA)
                        mk_s = cv2.resize(mask_d, (tw_s, th_s), interpolation=cv2.INTER_NEAREST)
                        ys_s, xs_s = np.where(mk_s > 0)
                        e_tpl, e_org = None, (0, 0)
                        if len(xs_s) >= 40:
                            bx0, bx1 = max(0, int(xs_s.min()) - 1), min(tw_s, int(xs_s.max()) + 2)
                            by0, by1 = max(0, int(ys_s.min()) - 1), min(th_s, int(ys_s.max()) + 2)
                            e_tpl = (color_grad_mag(rs_s)[by0:by1, bx0:bx1] * (mk_s[by0:by1, bx0:bx1] > 0)).astype(np.float32)
                            e_org = (bx0, by0)
                        out_a.append({
                            "t_ref": idx_a / fps_ref, "rgb": rgb, "gray": cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY),
                            "mask": mask, "kp": kp, "des": des, "kp_e": kp_e, "des_e": des_e,
                            "edge_tpl": e_tpl, "edge_origin": e_org,
                        })
                        last_taken = idx_a
                        sig_a += 1
                idx_a += 1
        finally:
            cap_r.release()
        return out_a

    cap_ref.release()
    log(f"Sync: extracting 5 reference anchor poses (~{anchor_ref_sec:.1f}s)...")
    anclas = _collect_anchors(anchor_ref_sec)
    if len(anclas) < 3 and dur_ref > anchor_ref_sec + 25.0:
        alt_s = min(dur_ref - 12.0, max(anchor_ref_sec + 30.0, dur_ref * 0.42))
        log(f"Sync: few visible poses at {anchor_ref_sec:.1f}s — retrying at ~{alt_s:.1f}s...")
        anclas_alt = _collect_anchors(alt_s)
        if len(anclas_alt) > len(anclas):
            anclas = anclas_alt
    if not anclas:
        anclas = _collect_anchors(anchor_ref_sec, min_mask_px=100)

    if not anclas:
        raise RuntimeError("No visible poses found in the reference video. Check the mask mode.")

    # ---- Vía rápida en 2 etapas: primero diff_f ± 1 (3 desfases), luego ampliar a diff_f ± 2 y 0 ± 2 ----
    if progress_cb:
        progress_cb(1, 10)
    if total_fin > 0 and total_ref > 0 and abs(fps_fin - fps_ref) < 0.1:
        diff_f = total_fin - total_ref
        quick_bases = []
        if abs(diff_f / fps_fin) <= max(search_range_sec, 15.0):
            quick_bases.append(diff_f)
        if 0 not in quick_bases:
            quick_bases.append(0)

        fast_anclas = anclas
        quick_offsets = sorted({b + df for b in quick_bases for df in range(-2, 3)})
        need_t = [int(round(a["t_ref"] * fps_fin)) + off for a in fast_anclas for off in quick_offsets]
        raw_t = _read_frames_by_indices(video_target, need_t, stop_check=stop_check)

        # Si el ancla inicial cae en una intro negra/muy oscura, reintentar más adelante automáticamente
        if raw_t:
            stds = [float(np.std(cv2.resize(fr, (160, 90)))) for fr in list(raw_t.values())[:6]]
            if float(np.median(stds)) < 8.0 and dur_ref > anchor_ref_sec + 18.0:
                alt_anchor = min(dur_ref - 10.0, max(anchor_ref_sec + 22.0, dur_ref * 0.35))
                if abs(alt_anchor - anchor_ref_sec) >= 8.0:
                    log(f"Sync: segment at ~{anchor_ref_sec:.0f}s is too dark; retrying anchors at ~{alt_anchor:.0f}s...")
                    return detect_video_offset(
                        video_target, video_ref, mask_mode=mask_mode,
                        anchor_ref_sec=alt_anchor, search_range_sec=search_range_sec,
                        use_clahe=use_clahe, flip_ref_h=flip_ref_h, flip_ref_v=flip_ref_v,
                        log_cb=log_cb, progress_cb=progress_cb, stop_check=stop_check,
                    )

        fin_quick: Dict[int, dict] = {}

        def _ensure_sift_for_offset(off_v: int, with_edge: bool = False):
            for a in fast_anclas:
                tf = int(round(a["t_ref"] * fps_fin)) + off_v
                if tf not in raw_t:
                    continue
                if tf not in fin_quick:
                    rs = cv2.resize(raw_t[tf], (w, h), interpolation=cv2.INTER_AREA)
                    gr = compute_gray(rs, use_clahe=use_clahe)
                    fin_quick[tf] = {
                        "rgb": rs,
                        "gray": cv2.cvtColor(rs, cv2.COLOR_BGR2GRAY),
                        "sift_y": sift.detectAndCompute(gr, None),
                    }
                if with_edge and "sift_e" not in fin_quick[tf]:
                    fin_quick[tf]["sift_e"] = sift.detectAndCompute(color_grad_mag_u8(fin_quick[tf]["rgb"]), None)

        def _is_sharp_peak(
            b_cc: float,
            nbr_cc: float,
            tight: bool = False,
            b_inl: int = 0,
            nbr_inl: int = 0,
            nbr2_cc: Optional[float] = None,
        ) -> bool:
            margin = b_cc - nbr_cc
            if b_cc >= 0.65 and margin >= 0.008 and b_inl >= 80 and b_inl >= 1.45 * max(nbr_inl, 1):
                return True
            if tight:
                return (b_cc >= 0.88 and margin >= 0.015) or (b_cc >= 0.74 and margin >= 0.06)
            if (b_cc >= 0.86 and margin >= 0.015) or (b_cc >= 0.72 and margin >= 0.05):
                return True
            if b_cc >= 0.56 and margin >= 0.14 and b_inl >= 45:
                return True
            if nbr2_cc is not None and b_cc >= 0.60 and margin >= 0.028 and (b_cc - nbr2_cc) >= 0.065 and b_inl >= 50:
                return True
            return False

        q_scores: Dict[int, Tuple[float, int]] = {}
        # Fase 1: desfase natural principal ± 1 (y si el ganador es ±1, verifica su vecino exterior)
        prim = quick_bases[0]
        for off in (prim, prim - 1, prim + 1):
            _ensure_sift_for_offset(off)
            q_scores[off] = _score_offset_zncc(fast_anclas, fin_quick, off, fps_fin, matcher, w, h)

        p_best = max((prim - 1, prim, prim + 1), key=lambda k: (q_scores[k][0], q_scores[k][1]))
        if p_best != prim:
            outer = p_best + (1 if p_best > prim else -1)
            if outer in quick_offsets and outer not in q_scores:
                _ensure_sift_for_offset(outer)
                q_scores[outer] = _score_offset_zncc(fast_anclas, fin_quick, outer, fps_fin, matcher, w, h)
        p_cc, p_inl = q_scores[p_best]
        pl = q_scores.get(p_best - 1, (0.0, 0))
        pr = q_scores.get(p_best + 1, (0.0, 0))
        if _is_sharp_peak(p_cc, max(pl[0], pr[0]), tight=True, b_inl=p_inl, nbr_inl=max(pl[1], pr[1])):
            best_off, best_cc, best_inl = p_best, p_cc, p_inl
            found_quick = True
        else:
            # Fase 2: evaluar todos los desfases rápidos (diff_f ± 2 y 0 ± 2), re-evaluando con Edge-SIFT si Y fue débil
            need_edge_q = (p_cc < 0.85) or (p_inl < 40)
            for off in quick_offsets:
                if off not in q_scores or need_edge_q:
                    _ensure_sift_for_offset(off, with_edge=need_edge_q)
                    sc_new = _score_offset_zncc(
                        fast_anclas, fin_quick, off, fps_fin, matcher, w, h, use_edge_fallback=need_edge_q
                    )
                    if off not in q_scores or sc_new > q_scores[off]:
                        q_scores[off] = sc_new
            best_off = max(q_scores.keys(), key=lambda k: (q_scores[k][0], q_scores[k][1]))
            best_cc, best_inl = q_scores[best_off]
            bl = q_scores.get(best_off - 1, (0.0, 0))
            br = q_scores.get(best_off + 1, (0.0, 0))
            bl2 = q_scores.get(best_off - 2)
            br2 = q_scores.get(best_off + 2)
            nbr2_cc = max(bl2[0], br2[0]) if (bl2 is not None and br2 is not None) else None
            found_quick = _is_sharp_peak(
                best_cc, max(bl[0], br[0]), tight=False, b_inl=best_inl, nbr_inl=max(bl[1], br[1]), nbr2_cc=nbr2_cc
            )

        if found_quick:
            if progress_cb:
                progress_cb(10, 10)
            mejor_dt = best_off / fps_fin
            ini_target = max(0.0, mejor_dt)
            ini_ref = max(0.0, -mejor_dt)
            log(
                f"Offset detected (fast path) in {time.perf_counter() - t0:.1f}s: "
                f"{mejor_dt:+.4f}s ({best_off:+d} frames | ZNCC={best_cc:.4f} | {best_inl} inliers)"
            )
            return ini_target, ini_ref, best_inl

        # ---- Vía intermedia (±32 frames alrededor de 0, p. ej. si el thumbnail trae frames extra al final) ----
        mid_rad = min(32, int(round(search_range_sec * fps_fin)))
        if mid_rad >= 6:
            a0 = max(anclas, key=lambda a: len(a["kp"]) + len(a["kp_e"]))
            f_ref_0 = int(round(a0["t_ref"] * fps_fin))
            mid_dfs = [df for df in range(-mid_rad, mid_rad + 1, 2)]
            need_mid = [f_ref_0 + df for df in mid_dfs if (f_ref_0 + df) not in raw_t]
            if need_mid:
                raw_t.update(_read_frames_by_indices(video_target, need_mid, stop_check=stop_check))
            mid_cands: List[Tuple[int, int]] = []
            for df in mid_dfs:
                tf = f_ref_0 + df
                if tf not in raw_t:
                    continue
                if tf not in fin_quick:
                    rs = cv2.resize(raw_t[tf], (w, h), interpolation=cv2.INTER_AREA)
                    gr = compute_gray(rs, use_clahe=use_clahe)
                    fin_quick[tf] = {
                        "rgb": rs,
                        "gray": cv2.cvtColor(rs, cv2.COLOR_BGR2GRAY),
                        "sift_y": sift.detectAndCompute(gr, None),
                    }
                kp_f, des_f = fin_quick[tf]["sift_y"]
                inl, _ = _match_sift(matcher, a0["kp"], a0["des"], kp_f, des_f, w, h)
                if inl >= 10:
                    mid_cands.append((inl, df))
            if not mid_cands:
                # Respaldo Edge-SIFT rápido sobre los mismos ~33 frames
                for df in mid_dfs:
                    tf = f_ref_0 + df
                    if tf not in fin_quick:
                        continue
                    if "sift_e" not in fin_quick[tf]:
                        fin_quick[tf]["sift_e"] = sift.detectAndCompute(color_grad_mag_u8(fin_quick[tf]["rgb"]), None)
                    kp_e, des_e = fin_quick[tf]["sift_e"]
                    inl_e, _ = _match_sift(matcher, a0["kp_e"], a0["des_e"], kp_e, des_e, w, h, ratio=0.79)
                    if inl_e >= 10:
                        mid_cands.append((inl_e, df))
            if mid_cands:
                mid_cands.sort(reverse=True)
                top_df = mid_cands[0][1]
                ref_offs = list(range(top_df - 2, top_df + 3))
                need_r = [
                    int(round(a["t_ref"] * fps_fin)) + off
                    for a in fast_anclas
                    for off in ref_offs
                    if (int(round(a["t_ref"] * fps_fin)) + off) not in raw_t
                ]
                if need_r:
                    raw_t.update(_read_frames_by_indices(video_target, need_r, stop_check=stop_check))
                for off in ref_offs:
                    if off not in q_scores:
                        _ensure_sift_for_offset(off, with_edge=True)
                        q_scores[off] = _score_offset_zncc(fast_anclas, fin_quick, off, fps_fin, matcher, w, h)
                m_best = max(ref_offs, key=lambda k: (q_scores[k][0], q_scores[k][1]))
                m_cc, m_inl = q_scores[m_best]
                ml = q_scores.get(m_best - 1, (0.0, 0))
                mr = q_scores.get(m_best + 1, (0.0, 0))
                ml2 = q_scores.get(m_best - 2)
                mr2 = q_scores.get(m_best + 2)
                m_nbr2 = max(ml2[0], mr2[0]) if (ml2 is not None and mr2 is not None) else None
                if _is_sharp_peak(m_cc, max(ml[0], mr[0]), tight=False, b_inl=m_inl, nbr_inl=max(ml[1], mr[1]), nbr2_cc=m_nbr2):
                    if progress_cb:
                        progress_cb(10, 10)
                    mejor_dt = m_best / fps_fin
                    ini_target = max(0.0, mejor_dt)
                    ini_ref = max(0.0, -mejor_dt)
                    log(
                        f"Offset detected (medium path ±{mid_rad}F) in {time.perf_counter() - t0:.1f}s: "
                        f"{mejor_dt:+.4f}s ({m_best:+d} frames | ZNCC={m_cc:.4f} | {m_inl} inliers)"
                    )
                    return ini_target, ini_ref, m_inl

    # ---- Búsqueda completa en ±search_range_sec ----
    t_ref_0 = anclas[0]["t_ref"]
    t_ref_max = anclas[-1]["t_ref"]
    t_fin_min = max(0.0, t_ref_0 - search_range_sec)
    t_fin_max = t_ref_max + search_range_sec
    f_fin_min = int(round(t_fin_min * fps_fin))
    f_fin_max = int(round(t_fin_max * fps_fin))

    log(f"Sync: searching window [{t_fin_min:.1f}s - {t_fin_max:.1f}s] in final video...")
    cap_fin = cv2.VideoCapture(video_target)
    buffer_fin: List[Tuple[int, np.ndarray, np.ndarray]] = []
    idx_fin = 0
    try:
        while idx_fin <= f_fin_max:
            if stop_check and stop_check():
                raise InterruptedError("Synchronization canceled.")
            if idx_fin < f_fin_min:
                if not cap_fin.grab():
                    break
                idx_fin += 1
                continue
            ok, fr = cap_fin.read()
            if not ok:
                break
            rs = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            gr = compute_gray(rs, use_clahe=use_clahe)
            buffer_fin.append((idx_fin, rs, gr))
            idx_fin += 1
    finally:
        cap_fin.release()

    if not buffer_fin:
        raise RuntimeError("Could not read frames in the search window of the final video.")

    f0_buf = buffer_fin[0][0]
    cache_sift_y: Dict[int, tuple] = {}
    cache_sift_e: Dict[int, tuple] = {}

    def get_sift_y(pos_buf: int):
        if pos_buf not in cache_sift_y:
            cache_sift_y[pos_buf] = sift.detectAndCompute(buffer_fin[pos_buf][2], None)
        return cache_sift_y[pos_buf]

    def get_sift_e(pos_buf: int):
        if pos_buf not in cache_sift_e:
            cache_sift_e[pos_buf] = sift.detectAndCompute(color_grad_mag_u8(buffer_fin[pos_buf][1]), None)
        return cache_sift_e[pos_buf]

    def _collect_peaks(cands: List[Tuple[float, int]], max_peaks: int = 6) -> List[Tuple[float, int]]:
        cands.sort(key=lambda x: x[0], reverse=True)
        out_p: List[Tuple[float, int]] = []
        min_sep = max(5, int(round(0.5 * fps_fin)))
        for sc_v, df_c in cands:
            if all(abs(df_c - p_df) > min_sep for _, p_df in out_p):
                out_p.append((sc_v, df_c))
            if len(out_p) >= max_peaks:
                break
        return out_p

    # 1) Barrido SIFT en luminancia Y (usa las 2 anclas más ricas en keypoints)
    candidatos: List[Tuple[float, int]] = []
    anclas_by_kp = sorted(anclas, key=lambda a: len(a["kp"]) + len(a["kp_e"]), reverse=True)
    probe_anclas = anclas_by_kp[:2]
    total_steps = max(1, len(buffer_fin) // 2)
    used_edge_mode = False

    for ai, anc_p in enumerate(probe_anclas):
        if ai > 0 and len(candidatos) >= 3 and max(c[0] for c in candidatos) >= 18:
            break
        f_ref_a = int(round(anc_p["t_ref"] * fps_fin))
        step_i = 0
        for pos in range(0, len(buffer_fin), 2):
            if stop_check and stop_check():
                raise InterruptedError("Synchronization canceled.")
            df_cand = buffer_fin[pos][0] - f_ref_a
            dt = df_cand / fps_fin
            if -search_range_sec <= dt <= search_range_sec:
                kp_f, des_f = get_sift_y(pos)
                inl, _ = _match_sift(matcher, anc_p["kp"], anc_p["des"], kp_f, des_f, w, h)
                if inl >= 8:
                    candidatos.append((float(inl), df_cand))
            step_i += 1
            if ai == 0 and progress_cb and step_i % 10 == 0:
                progress_cb(step_i, total_steps)

    picos = _collect_peaks(candidatos, max_peaks=6)

    # 2) Respaldo Edge-SIFT (thumbnails recolorizados / sin color grading / inversión R↔B)
    if not picos or picos[0][0] < 14:
        log("Sync: few grayscale SIFT keypoints; trying Edge-SIFT (recolor-tolerant)...")
        used_edge_mode = True
        e_cands: List[Tuple[float, int]] = []
        for anc_p in probe_anclas:
            f_ref_a = int(round(anc_p["t_ref"] * fps_fin))
            for pos in range(0, len(buffer_fin), 2):
                if stop_check and stop_check():
                    raise InterruptedError("Synchronization canceled.")
                df_cand = buffer_fin[pos][0] - f_ref_a
                dt = df_cand / fps_fin
                if -search_range_sec <= dt <= search_range_sec:
                    kp_e, des_e = get_sift_e(pos)
                    inl_e, _ = _match_sift(matcher, anc_p["kp_e"], anc_p["des_e"], kp_e, des_e, w, h, ratio=0.79)
                    if inl_e >= 8:
                        e_cands.append((float(inl_e), df_cand))
            if e_cands and max(c[0] for c in e_cands) >= 20:
                break
        picos = _collect_peaks(candidatos + e_cands, max_peaks=6)

    # 3) Respaldo extremo: coincidencia multi-escala de bordes a 240px (si el vestuario carece de textura SIFT)
    if not picos:
        log("Sync: enabling multi-scale edge search (240px)...")
        used_edge_mode = True
        tpl_cands: List[Tuple[float, int]] = []
        a0 = anclas[0]
        f_ref_0 = int(round(a0["t_ref"] * fps_fin))
        for pos in range(0, len(buffer_fin), 2):
            if stop_check and stop_check():
                raise InterruptedError("Synchronization canceled.")
            df_cand = buffer_fin[pos][0] - f_ref_0
            dt = df_cand / fps_fin
            if -search_range_sec <= dt <= search_range_sec:
                mv, _ = _coarse_edge_template_H(buffer_fin[pos][1], a0, w, h)
                if mv >= 0.22:
                    tpl_cands.append((mv * 100.0, df_cand))
        picos = _collect_peaks(tpl_cands, max_peaks=6)

    if not picos:
        raise RuntimeError("No clear match found. Increase the search range or try enabling CLAHE.")

    # Refinar los 6 picos al frame exacto usando ZNCC (max Y/RGB) + inliers sobre las 5 poses ancla
    best_key = (-1.0, -1)
    best_df = picos[0][1]
    tested = set()
    for _, df_base in picos:
        for d in range(-3, 4):
            df_try = df_base + d
            if df_try in tested:
                continue
            tested.add(df_try)
            fin_sub: Dict[int, dict] = {}
            for anc in anclas:
                tf = int(round(anc["t_ref"] * fps_fin)) + df_try
                p = tf - f0_buf
                if 0 <= p < len(buffer_fin):
                    rs_b = buffer_fin[p][1]
                    ent = {
                        "rgb": rs_b,
                        "gray": cv2.cvtColor(rs_b, cv2.COLOR_BGR2GRAY),
                        "sift_y": get_sift_y(p),
                    }
                    if used_edge_mode:
                        ent["sift_e"] = get_sift_e(p)
                    fin_sub[tf] = ent
            cc_m, inl_s = _score_offset_zncc(
                anclas, fin_sub, df_try, fps_fin, matcher, w, h, use_edge_fallback=used_edge_mode
            )
            key = (round(cc_m, 4) if cc_m > 0.3 else 0.0, inl_s)
            if key > best_key:
                best_key = key
                best_df = df_try

    if best_key[0] < 0.35 and dur_ref > anchor_ref_sec + 30.0 and anchor_ref_sec < dur_ref * 0.38:
        alt_anchor = min(dur_ref - 12.0, max(anchor_ref_sec + 30.0, dur_ref * 0.42))
        log(f"Sync: weak match at ~{anchor_ref_sec:.0f}s (ZNCC={best_key[0]:.3f}); retrying anchors at ~{alt_anchor:.0f}s...")
        return detect_video_offset(
            video_target, video_ref, mask_mode=mask_mode,
            anchor_ref_sec=alt_anchor, search_range_sec=search_range_sec,
            use_clahe=use_clahe, flip_ref_h=flip_ref_h, flip_ref_v=flip_ref_v,
            log_cb=log_cb, progress_cb=progress_cb, stop_check=stop_check,
        )

    if progress_cb:
        progress_cb(total_steps, total_steps)

    mejor_dt = best_df / fps_fin
    ini_target = max(0.0, mejor_dt)
    ini_ref = max(0.0, -mejor_dt)
    log(
        f"Offset detected in {time.perf_counter() - t0:.1f}s: {mejor_dt:+.4f}s "
        f"({best_df:+d} frames | ZNCC={best_key[0]:.4f} | {best_key[1]} inliers)"
    )
    return ini_target, ini_ref, int(best_key[1])
