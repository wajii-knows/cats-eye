"""Custom visual styles studio: per-user typography, animation, heading, layout, and streamer facecam templates."""
import json
import re
import secrets
import threading
import time
from pathlib import Path

from . import config, ctx

_lock = threading.RLock()

FONTS = ("Poppins ExtraBold", "Anton", "Archivo Black")
LAYOUTS = ("blur", "zoom", "crop", "facecam", "multishot")
ANIMATIONS = ("bounce", "clean", "box", "pill", "comic", "plain")
CAM_MODES = ("off", "top", "bottom", "corner")
CAM_CORNERS = ("tr", "tl", "br", "bl")
CAM_SHAPES = ("circle", "rounded", "rect")
CAM_SOURCES = ("auto", "manual")

DEFAULTS = {
    "name": "Custom Style",
    "layout": "blur",
    "show_hook": True,
    "hook_y": 0,
    "hook_size": 96,
    "hook_box": "#FFFFFF",
    "hook_ink": "#14100E",
    "show_captions": True,
    "cap_y": 0,
    "font": "Poppins ExtraBold",
    "size": 132,
    "animation": "bounce",
    "base": "#FFFFFF",
    "active": "#00F0FF",
    "strong": "#FFFFFF",
    "outline": 7,
    "upper": True,
    "per": 3,
    "cam_mode": "off",
    "cam_corner": "tr",
    "cam_shape": "circle",
    "cam_border_color": "#F59E0B",
    "cam_size": 0.28,
    "cam_source": "auto",
    "cam_box": None,
    "video_box": None,
}

PRESETS = [
    {**DEFAULTS, "id": "preset_full_blur", "name": "Full + blur", "layout": "blur", "cam_mode": "off"},
    {**DEFAULTS, "id": "preset_zoomed", "name": "Zoomed in", "layout": "zoom", "cam_mode": "off"},
    {**DEFAULTS, "id": "preset_fill", "name": "Fill the screen", "layout": "crop", "cam_mode": "off"},
    {**DEFAULTS, "id": "preset_cam_top", "name": "Cam on top", "layout": "facecam", "cam_mode": "top",
     "cam_shape": "rect", "font": "Anton", "size": 144, "active": "#FF3C3C", "strong": "#FFD700", "per": 2},
    {**DEFAULTS, "id": "preset_cam_bottom", "name": "Cam on bottom", "layout": "facecam", "cam_mode": "bottom",
     "cam_shape": "rect", "font": "Poppins ExtraBold", "size": 132, "active": "#F59E0B", "per": 2},
    {**DEFAULTS, "id": "preset_cam_corner", "name": "Cam in corner", "layout": "crop", "cam_mode": "corner",
     "cam_corner": "tr", "cam_shape": "circle", "cam_border_color": "#F59E0B", "cam_size": 0.28,
     "font": "Poppins ExtraBold", "size": 124, "active": "#40FF40", "per": 3},
    {**DEFAULTS, "id": "preset_gta_viral", "name": "GTA Viral", "layout": "facecam", "cam_mode": "top",
     "font": "Archivo Black", "size": 148, "base": "#FFFFFF", "active": "#FFEA00", "strong": "#00FF40",
     "outline": 9, "per": 2, "hook_box": "#FFEA00", "hook_ink": "#0A0A0A"},
    {**DEFAULTS, "id": "preset_vice_neon", "name": "Vice Neon", "layout": "facecam", "cam_mode": "top",
     "font": "Anton", "size": 150, "base": "#FFFFFF", "active": "#FF69B4", "strong": "#00FFFF",
     "outline": 8, "per": 2, "hook_box": "#1E0F14", "hook_ink": "#FF69B4"},
]


def _hex_color(v, fallback: str) -> str:
    s = str(v or "").strip()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", s):
        return "#" + s[1:].upper()
    if re.fullmatch(r"[0-9A-Fa-f]{6}", s):
        return "#" + s.upper()
    return fallback


def _clamp_int(v, lo: int, hi: int, fallback: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return fallback


def _clamp_float(v, lo: float, hi: float, fallback: float) -> float:
    try:
        return round(max(lo, min(hi, float(v))), 3)
    except (TypeError, ValueError):
        return fallback


def _norm_box(v):
    if v is None or v == "":
        return None
    if isinstance(v, (list, tuple)) and len(v) == 4:
        try:
            x, y, w, h = [float(i) for i in v]
        except (TypeError, ValueError):
            return None
        if 0.0 <= x < 1.0 and 0.0 <= y < 1.0 and 0.05 <= w <= 1.0 and 0.05 <= h <= 1.0:
            x = round(max(0.0, min(0.95, x)), 4)
            y = round(max(0.0, min(0.95, y)), 4)
            w = round(min(1.0 - x, max(0.05, w)), 4)
            h = round(min(1.0 - y, max(0.05, h)), 4)
            return [x, y, w, h]
    return None


def _file() -> Path:
    return config.user_dir(ctx.uid()) / "styles.json"


def _load() -> list:
    p = _file()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except (OSError, ValueError):
        return []


def _save(items: list):
    p = _file()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(items, indent=1), encoding="utf-8")
    tmp.replace(p)


def normalize(raw: dict, existing: dict = None) -> dict:
    base = dict(DEFAULTS)
    if existing:
        base.update(existing)
    if not isinstance(raw, dict):
        return base

    name = str(raw.get("name", base["name"]) or "Custom Style").strip()[:60]
    layout = str(raw.get("layout", base["layout"])).strip().lower()
    if layout not in LAYOUTS:
        layout = base["layout"]

    cam_mode = str(raw.get("cam_mode", base["cam_mode"])).strip().lower()
    if cam_mode not in CAM_MODES:
        cam_mode = base["cam_mode"]
    cam_corner = str(raw.get("cam_corner", base["cam_corner"])).strip().lower()
    if cam_corner not in CAM_CORNERS:
        cam_corner = base["cam_corner"]
    cam_shape = str(raw.get("cam_shape", base["cam_shape"])).strip().lower()
    if cam_shape not in CAM_SHAPES:
        cam_shape = base["cam_shape"]
    cam_source = str(raw.get("cam_source", base["cam_source"])).strip().lower()
    if cam_source not in CAM_SOURCES:
        cam_source = base["cam_source"]

    font = str(raw.get("font", base["font"])).strip()
    if font not in FONTS:
        font = base["font"]
    animation = str(raw.get("animation", base["animation"])).strip().lower()
    if animation not in ANIMATIONS:
        animation = base["animation"]

    hook_y_raw = raw.get("hook_y", base["hook_y"])
    hook_y = 0 if str(hook_y_raw) in ("0", "", "None") else _clamp_int(hook_y_raw, 120, 1600, 0)
    cap_y_raw = raw.get("cap_y", base["cap_y"])
    cap_y = 0 if str(cap_y_raw) in ("0", "", "None") else _clamp_int(cap_y_raw, 300, 1760, 0)

    out = {
        "id": base.get("id") or secrets.token_hex(6),
        "name": name or "Custom Style",
        "layout": layout,
        "show_hook": bool(raw["show_hook"]) if "show_hook" in raw else bool(base["show_hook"]),
        "hook_y": hook_y,
        "hook_size": _clamp_int(raw.get("hook_size"), 48, 140, int(base["hook_size"])),
        "hook_box": _hex_color(raw.get("hook_box"), base["hook_box"]),
        "hook_ink": _hex_color(raw.get("hook_ink"), base["hook_ink"]),
        "show_captions": bool(raw["show_captions"]) if "show_captions" in raw else bool(base["show_captions"]),
        "cap_y": cap_y,
        "font": font,
        "size": _clamp_int(raw.get("size"), 60, 190, int(base["size"])),
        "animation": animation,
        "base": _hex_color(raw.get("base"), base["base"]),
        "active": _hex_color(raw.get("active"), base["active"]),
        "strong": _hex_color(raw.get("strong"), base["strong"]),
        "outline": _clamp_int(raw.get("outline"), 0, 14, int(base["outline"])),
        "upper": bool(raw["upper"]) if "upper" in raw else bool(base["upper"]),
        "per": _clamp_int(raw.get("per"), 1, 5, int(base["per"])),
        "cam_mode": cam_mode,
        "cam_corner": cam_corner,
        "cam_shape": cam_shape,
        "cam_border_color": _hex_color(raw.get("cam_border_color"), base["cam_border_color"]),
        "cam_size": _clamp_float(raw.get("cam_size"), 0.18, 0.42, float(base["cam_size"])),
        "cam_source": cam_source,
        "cam_box": _norm_box(raw["cam_box"]) if "cam_box" in raw else base.get("cam_box"),
        "video_box": _norm_box(raw["video_box"]) if "video_box" in raw else base.get("video_box"),
        "updated": time.time(),
    }
    return out


def list_styles() -> list:
    with _lock:
        return _load()


def all_with_presets() -> dict:
    return {"styles": list_styles(), "presets": PRESETS}


def get(sid: str) -> dict | None:
    if not sid:
        return None
    for s in list_styles():
        if s.get("id") == sid:
            return s
    for p in PRESETS:
        if p.get("id") == sid:
            return dict(p)
    return None


def resolve(style_ref: str = "") -> dict | None:
    """Resolve a user style ID, preset ID, or style name to its style config dictionary."""
    if not style_ref:
        return None
    ref = str(style_ref).strip()
    if not ref:
        return None
    for s in list_styles():
        if s.get("id") == ref or s.get("name", "").lower() == ref.lower():
            return dict(s)
    for p in PRESETS:
        if p.get("id") == ref or p.get("name", "").lower() == ref.lower():
            return dict(p)
    return None


def create(data: dict) -> dict:
    with _lock:
        items = _load()
        style = normalize(data)
        style["id"] = secrets.token_hex(6)
        style["created"] = time.time()
        items.insert(0, style)
        _save(items)
    ctx.bump()
    return style


def update(sid: str, data: dict) -> dict | None:
    with _lock:
        items = _load()
        for i, item in enumerate(items):
            if item.get("id") == sid:
                updated = normalize(data, existing=item)
                updated["id"] = sid
                updated["created"] = item.get("created", time.time())
                items[i] = updated
                _save(items)
                ctx.bump()
                return updated
    return None


def delete(sid: str) -> bool:
    with _lock:
        items = _load()
        kept = [s for s in items if s.get("id") != sid]
        if len(kept) == len(items):
            return False
        _save(kept)
    ctx.bump()
    return True
