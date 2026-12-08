import json
import os
from typing import Dict, Any


DEFAULT_PRESETS: Dict[str, Dict[str, Any]] = {
    "Just Dance: Auto — Thumbnail (calibración completa)": {
        "mode": "stabilize_auto",
        "mask_mode": "packed_2_3",
        "auto_sync": True,
        "fine_res": 0.50,
        "conf_threshold": 0.45,
        "auto_conf": True,
        "use_clahe": False,
        "color_zncc": True,
        "smooth_preset": "auto",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 0,
        "ae_lang": "es",
    },
    "Just Dance: Estabilizar 3D con Thumbnail (Forzar Corner Pin)": {
        "mode": "stabilize_3d",
        "mask_mode": "packed_2_3",
        "auto_sync": True,
        "fine_res": 0.50,
        "conf_threshold": 0.45,
        "auto_conf": True,
        "use_clahe": False,
        "color_zncc": True,
        "smooth_preset": "auto",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 0,
        "ae_lang": "es",
    },
    "Just Dance: Estabilizar 2D con Thumbnail (Solo Posición + Escala)": {
        "mode": "stabilize_2d_ref",
        "mask_mode": "packed_2_3",
        "auto_sync": True,
        "fine_res": 0.50,
        "conf_threshold": 0.45,
        "auto_conf": True,
        "use_clahe": False,
        "color_zncc": True,
        "smooth_preset": "auto",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 0,
        "ae_lang": "es",
    },
    "Just Dance: Estabilizar Afín con Thumbnail (Sin perspectiva 3D)": {
        "mode": "stabilize_affine",
        "mask_mode": "packed_2_3",
        "auto_sync": True,
        "fine_res": 0.50,
        "conf_threshold": 0.45,
        "auto_conf": True,
        "use_clahe": False,
        "color_zncc": True,
        "smooth_preset": "auto",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 0,
        "ae_lang": "es",
    },
    "Just Dance: RAW -> Terminado (Fondo negro)": {
        "mode": "copy_2d",
        "mask_mode": "auto_black",
        "auto_sync": True,
        "scale_min": 0.88,
        "scale_max": 1.02,
        "scale_step": 0.02,
        "fine_res": 0.50,
        "search_margin": 900,
        "fine_radius": 10,
        "conf_threshold": 0.45,
        "use_clahe": False,
        "smooth_preset": "soft",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 5,
        "ae_lang": "es",
    },
    "Just Dance: RAW Invertido (Espejo H) -> Terminado": {
        "mode": "copy_2d",
        "mask_mode": "auto_black",
        "auto_sync": True,
        "flip_ref_h": True,
        "flip_ref_v": False,
        "scale_min": 0.88,
        "scale_max": 1.02,
        "scale_step": 0.02,
        "fine_res": 0.50,
        "search_margin": 900,
        "fine_radius": 10,
        "conf_threshold": 0.45,
        "use_clahe": False,
        "smooth_preset": "soft",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 5,
        "ae_lang": "es",
    },
    "Just Dance: Sombras Duras (CLAHE)": {
        "mode": "stabilize_3d",
        "mask_mode": "packed_2_3",
        "auto_sync": True,
        "fine_res": 0.50,
        "conf_threshold": 0.40,
        "use_clahe": True,
        "color_zncc": True,
        "smooth_preset": "balanced",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 0,
        "ae_lang": "es",
    },
    "Just Dance Next: Sin RAW (Híbrido Huesos + Glow)": {
        "mode": "stabilize_2d_noraw",
        "noraw_anchor": "floor",
        "noraw_scale_mode": "hybrid",
        "conf_threshold": 0.35,
        "smooth_preset": "strong",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 9,
        "ae_lang": "es",
    },
    "Just Dance Next: Sin RAW (Solo Grosor de Glow)": {
        "mode": "stabilize_2d_noraw",
        "noraw_anchor": "floor",
        "noraw_scale_mode": "glow",
        "conf_threshold": 0.30,
        "smooth_preset": "strong",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 11,
        "ae_lang": "es",
    },
    "Estabilizar 2D sin RAW (Solo Huesos IA Pose)": {
        "mode": "stabilize_2d_noraw",
        "noraw_anchor": "floor",
        "noraw_scale_mode": "bones",
        "conf_threshold": 0.35,
        "smooth_preset": "strong",
        "auto_repair_bad": True,
        "respect_cuts": True,
        "median_win": 0,
        "savgol_win": 9,
        "ae_lang": "es",
    },
}


class PresetManager:
    def __init__(self, presets_dir: str):
        self.presets_dir = presets_dir
        os.makedirs(self.presets_dir, exist_ok=True)
        self.user_file = os.path.join(self.presets_dir, "user_presets.json")

    def load_all(self) -> Dict[str, Dict[str, Any]]:
        merged = dict(DEFAULT_PRESETS)
        if os.path.exists(self.user_file):
            try:
                with open(self.user_file, "r", encoding="utf-8") as f:
                    user_data = json.load(f)
                if isinstance(user_data, dict):
                    merged.update(user_data)
            except Exception:
                pass
        return merged

    def save_preset(self, name: str, config: Dict[str, Any]):
        user_data: Dict[str, Dict[str, Any]] = {}
        if os.path.exists(self.user_file):
            try:
                with open(self.user_file, "r", encoding="utf-8") as f:
                    user_data = json.load(f)
            except Exception:
                user_data = {}
        user_data[name] = config
        with open(self.user_file, "w", encoding="utf-8") as f:
            json.dump(user_data, f, indent=2, ensure_ascii=False)

    def delete_preset(self, name: str) -> bool:
        if not os.path.exists(self.user_file):
            return False
        try:
            with open(self.user_file, "r", encoding="utf-8") as f:
                user_data = json.load(f)
            if name in user_data:
                del user_data[name]
                with open(self.user_file, "w", encoding="utf-8") as f:
                    json.dump(user_data, f, indent=2, ensure_ascii=False)
                return True
        except Exception:
            pass
        return False
