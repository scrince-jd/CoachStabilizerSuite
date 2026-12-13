import os
import shutil
import subprocess
from dataclasses import dataclass
import numpy as np
import cv2

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
    CUDA_AVAILABLE = bool(torch.cuda.is_available())
except Exception:
    torch = None
    F = None
    TORCH_AVAILABLE = False
    CUDA_AVAILABLE = False

try:
    import ultralytics
    YOLO_AVAILABLE = True
except Exception:
    YOLO_AVAILABLE = False


@dataclass
class HardwareInfo:
    cpu_cores: int
    cuda_available: bool
    gpu_name: str
    torch_available: bool
    yolo_available: bool
    ffmpeg_path: str
    nvenc_available: bool

    def summary(self) -> str:
        if self.cuda_available:
            gpu_txt = f"NVIDIA CUDA: {self.gpu_name}"
        elif self.gpu_name and self.nvenc_available:
            gpu_txt = f"CPU + {self.gpu_name} (NVENC; PyTorch CPU-only)"
        elif self.gpu_name:
            gpu_txt = f"CPU ({self.gpu_name} detected, no PyTorch CUDA)"
        else:
            gpu_txt = "CPU (no NVIDIA GPU)"
        nvenc_txt = "NVENC OK" if self.nvenc_available else "NVENC not detected"
        yolo_txt = "AI Pose OK" if self.yolo_available else "AI Pose optional"
        return f"{gpu_txt} | {nvenc_txt} | {yolo_txt} | {self.cpu_cores} CPU threads"


def _detect_nvenc(ffmpeg_path: str) -> bool:
    if not ffmpeg_path:
        return False
    try:
        res = subprocess.run(
            [ffmpeg_path, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return "h264_nvenc" in (res.stdout + res.stderr)
    except Exception:
        return False


def _detect_nvidia_smi() -> str:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return ""
    try:
        res = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        line = res.stdout.strip().splitlines()
        return line[0].strip() if line else ""
    except Exception:
        return ""


def detect_hardware() -> HardwareInfo:
    cpu_cores = os.cpu_count() or 4
    ffmpeg_path = shutil.which("ffmpeg") or ""
    nvenc = _detect_nvenc(ffmpeg_path)
    gpu_name = ""
    if CUDA_AVAILABLE and torch is not None:
        try:
            gpu_name = torch.cuda.get_device_name(0)
        except Exception:
            gpu_name = _detect_nvidia_smi() or "NVIDIA GPU"
    else:
        gpu_name = _detect_nvidia_smi()

    return HardwareInfo(
        cpu_cores=cpu_cores,
        cuda_available=CUDA_AVAILABLE,
        gpu_name=gpu_name,
        torch_available=TORCH_AVAILABLE,
        yolo_available=YOLO_AVAILABLE,
        ffmpeg_path=ffmpeg_path,
        nvenc_available=nvenc,
    )


def match_template_masked(
    image: np.ndarray,
    template: np.ndarray,
    mask: np.ndarray,
    use_gpu: bool = False,
) -> np.ndarray:
    """
    Correlación normalizada con máscara (TM_CCORR_NORMED).
    Si PyTorch CUDA está activo y use_gpu=True, la ejecuta en GPU NVIDIA.
    """
    if (
        use_gpu
        and CUDA_AVAILABLE
        and torch is not None
        and F is not None
        and image.shape[0] >= template.shape[0]
        and image.shape[1] >= template.shape[1]
    ):
        try:
            with torch.no_grad():
                img_t = torch.from_numpy(image.astype(np.float32)).to("cuda")[None, None]
                tpl_t = torch.from_numpy(template.astype(np.float32)).to("cuda")[None, None]
                msk_t = (torch.from_numpy(mask.astype(np.float32)).to("cuda")[None, None] > 0).float()

                wm_tpl = tpl_t * msk_t
                tpl_energy = torch.sum(wm_tpl * wm_tpl).clamp(min=1e-6)

                num = F.conv2d(img_t, wm_tpl)
                img_sq_sum = F.conv2d(img_t * img_t, msk_t).clamp(min=1e-6)
                denom = torch.sqrt(img_sq_sum * tpl_energy).clamp(min=1e-6)
                res = (num / denom).squeeze(0).squeeze(0).cpu().numpy()
                return np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        except Exception:
            pass

    res = cv2.matchTemplate(image, template, cv2.TM_CCORR_NORMED, mask=mask)
    return np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
