import argparse
import os
import sys


def _run_cli(args) -> int:
    from core.ae_export import save_ae_jsx, save_ae_txt
    from core.engines import JobConfig, render_result_video, run_job
    from core.hardware import detect_hardware
    from core.video_io import probe_video

    hw = detect_hardware()
    print(f"Hardware: {hw.summary()}", flush=True)

    target = os.path.abspath(args.target)
    ref = os.path.abspath(args.ref) if args.ref else ""
    if not os.path.exists(target):
        print(f"ERROR: Target video does not exist: {target}", file=sys.stderr)
        return 1
    if args.mode not in ("stabilize_auto", "stabilize_2d_noraw") and (not ref or not os.path.exists(ref)):
        print(f"ERROR: This mode requires a valid --ref video: {ref}", file=sys.stderr)
        return 1
    if ref and not os.path.exists(ref):
        print(f"ERROR: Reference video does not exist: {ref}", file=sys.stderr)
        return 1

    mask_mode = args.mask

    meta_t = probe_video(target)
    auto_sync = (args.offset_frames is None) and bool(ref) and (args.mode != "stabilize_2d_noraw") and (not args.no_auto_sync)
    start_t = 0.0
    start_r = 0.0
    if args.offset_frames is not None:
        if args.offset_frames >= 0:
            start_t = args.offset_frames / meta_t.fps
        else:
            start_r = (-args.offset_frames) / meta_t.fps

    auto_conf = args.conf is None
    cfg = JobConfig(
        mode=args.mode,
        video_target=target,
        video_ref=ref,
        mask_mode=mask_mode,
        flip_ref_h=args.flip_h,
        flip_ref_v=args.flip_v,
        auto_sync=auto_sync,
        start_target_sec=start_t,
        start_ref_sec=start_r,
        frame_start=args.frame_start,
        frame_end=args.frame_end,
        fine_res=args.fine_res,
        conf_threshold=(0.45 if auto_conf else float(args.conf)),
        auto_conf=auto_conf,
        use_clahe=args.clahe,
        color_zncc=not args.gray,
        noraw_anchor=args.noraw_anchor,
        noraw_scale_mode=args.noraw_scale,
        output_fps=float(args.fps or 0.0),
        smooth_preset=args.smooth,
        auto_repair_bad=not args.no_repair,
        respect_cuts=not args.no_cuts,
        alpha_edge_mode=args.alpha_edge,
        ae_lang=args.lang,
        use_nvenc=(hw.nvenc_available and not args.no_nvenc),
    )

    last_pct = [-1]

    def on_prog(cur, tot, msg):
        pct = int(100 * cur / max(tot, 1))
        if pct >= last_pct[0] + 10 or cur == tot:
            last_pct[0] = pct
            print(f"  {msg}", flush=True)

    res = run_job(cfg, progress_cb=on_prog, log_cb=lambda m: print(m, flush=True))

    app_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.abspath(args.out_dir or os.path.join(app_dir, "output"))
    os.makedirs(out_dir, exist_ok=True)
    stem = args.name or f"{os.path.splitext(os.path.basename(target))[0]}_stabilized"

    txt_path = os.path.join(out_dir, f"{stem}.txt")
    jsx_path = os.path.join(out_dir, f"{stem}.jsx")
    save_ae_txt(txt_path, res, language=args.lang)
    save_ae_jsx(jsx_path, res)
    print(f"Saved TXT: {txt_path}", flush=True)
    print(f"Saved JSX: {jsx_path}", flush=True)

    if args.render:
        vid_path = os.path.join(out_dir, f"{stem}.{args.ext.lstrip('.')}")
        last_pct[0] = -1
        rmode = "raw_over_target" if cfg.mode == "copy_2d" else args.render_mode
        render_result_video(
            res,
            vid_path,
            render_mode=rmode,
            mask_mode=cfg.mask_mode,
            use_nvenc=cfg.use_nvenc,
            progress_cb=on_prog,
        )
        print(f"Rendered video: {vid_path}", flush=True)

    print(
        f"Done: {res.num_frames} frames | Paste in AE at frame {res.start_frame_ae} "
        f"({res.start_target_sec:.4f}s @ {res.fps:.2f} fps)",
        flush=True,
    )
    return 0


def main():
    if len(sys.argv) > 1:
        p = argparse.ArgumentParser(
            description="Coach Stabilizer Suite v1.21 (launches the GUI when run without arguments)."
        )
        p.add_argument("--target", required=True, help="Finished HD target video (.webm / .mp4 / .mov)")
        p.add_argument("--ref", default="", help="Packed thumbnail or RAW reference video")
        p.add_argument(
            "--mode",
            default="stabilize_auto",
            choices=["stabilize_auto", "stabilize_3d", "stabilize_affine", "stabilize_2d_ref", "copy_2d", "stabilize_2d_noraw"],
        )
        p.add_argument(
            "--mask",
            default="auto",
            choices=["auto", "packed_2_3", "auto_black", "chroma_green", "chroma_cyan", "external_alpha", "mov_alpha"],
        )
        p.add_argument(
            "--smooth",
            default="auto",
            choices=["auto", "off", "soft", "balanced", "strong", "ultra"],
            help="Smoothing level (default 'auto': automatically calibrated to map noise)",
        )
        p.add_argument("--offset-frames", type=int, default=None, help="Manual offset in frames (+ = target ahead)")
        p.add_argument("--no-auto-sync", action="store_true", help="Disable automatic sync")
        p.add_argument("--frame-start", type=int, default=0)
        p.add_argument("--frame-end", type=int, default=-1)
        p.add_argument("--fine-res", type=float, default=0.50)
        p.add_argument("--conf", type=float, default=None, help="Manual confidence threshold (auto-calibrated if omitted)")
        p.add_argument("--clahe", action="store_true")
        p.add_argument("--gray", action="store_true", help="Use grayscale ZNCC instead of per-channel RGB")
        p.add_argument("--flip-h", action="store_true")
        p.add_argument("--flip-v", action="store_true")
        p.add_argument("--no-repair", action="store_true")
        p.add_argument("--no-cuts", action="store_true")
        p.add_argument(
            "--alpha-edge",
            default="off",
            choices=["off", "hybrid", "feather", "cover"],
            help="Alpha/cutout clipped-border handling: off | hybrid (Cover side entries & half-body zooms + Feather minor brushes) | feather (Option 1) | cover (Option 2)",
        )
        p.add_argument("--fps", type=float, default=0.0, help="Output FPS (0 = native; e.g. 25 to deduplicate 30 fps .mov)")
        p.add_argument("--noraw-anchor", default="floor", choices=["floor", "hip"], help="Anchor mode for no-RAW stabilization")
        p.add_argument("--noraw-scale", default="hybrid", choices=["hybrid", "bones", "glow"], help="Scale mode for no-RAW stabilization")
        p.add_argument("--lang", default="en", choices=["en", "es"], help="After Effects .txt export language (default 'en')")
        p.add_argument("--out-dir", default="", help="Output directory (default ./output)")
        p.add_argument("--name", default="", help="Base name for output files")
        p.add_argument("--render", action="store_true", help="Also render the stabilized video")
        p.add_argument("--render-mode", default="stabilized", choices=["stabilized", "raw_over_target", "diff"])
        p.add_argument("--ext", default="mp4", choices=["mp4", "webm", "mov"])
        p.add_argument("--no-nvenc", action="store_true")
        sys.exit(_run_cli(p.parse_args()))

    from PySide6.QtWidgets import QApplication
    from ui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setApplicationName("Coach Stabilizer Suite")
    app_dir = os.path.dirname(os.path.abspath(__file__))
    win = MainWindow(app_dir)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
