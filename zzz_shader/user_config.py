"""Lightweight persistent user config (remembers game_data_dir & header_probe_exe across scenes and restarts)."""
import json
from pathlib import Path

import bpy


def _config_file() -> Path:
    cfg_dir = bpy.utils.user_resource("CONFIG", path="zzz_shader", create=True)
    return Path(cfg_dir) / "user_config.json"


def load_config() -> dict:
    try:
        p = _config_file()
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def get_saved(key: str, default: str = "") -> str:
    val = load_config().get(key)
    return str(val) if val else default


def save_key(key: str, value: str):
    if not value:
        return
    try:
        p = _config_file()
        data = load_config()
        abs_val = bpy.path.abspath(value)
        if data.get(key) == abs_val:
            return
        data[key] = abs_val
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def apply_saved_paths_to_scenes():
    """Fill remembered game_data_dir / header_probe_exe into any scene whose field is still blank."""
    data = load_config()
    saved_game = data.get("game_data_dir", "")
    saved_probe = data.get("header_probe_exe", "")
    if not saved_game and not saved_probe:
        return
    for sc in bpy.data.scenes:
        s = getattr(sc, "zzz_shader", None)
        if s is None:
            continue
        if saved_game and not s.game_data_dir:
            s.game_data_dir = saved_game
        if saved_probe and not s.header_probe_exe:
            s.header_probe_exe = saved_probe
