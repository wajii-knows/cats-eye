"""Brand & sponsor campaigns: per-user campaign rules, logo/small-text overlays, hashtags, and autopost settings."""
import json
import re
import secrets
import shutil
import threading
import time
from pathlib import Path

from . import brain, config, ctx

_lock = threading.RLock()

MAX_LOGO_BYTES = 5 * 1024 * 1024
LOGO_POSITIONS = ("bottom-right", "bottom-left", "top-right", "top-left", "bottom-center", "top-center")
SMALL_TEXT_POSITIONS = ("bottom", "top")

DEFAULTS = {
    "name": "New Campaign",
    "brand": "",
    "payout_info": "",
    "brief": "",
    "source_url": "",
    "logo_file": "",
    "logo_pos": "bottom-right",
    "logo_scale": 0.18,
    "logo_opacity": 0.92,
    "small_text": "",
    "small_text_pos": "bottom",
    "small_text_opacity": 0.90,
    "hashtags": [],
    "style_id": "",
    "language": "auto",
    "autopost": False,
    "accounts": [],
    "min_score": 75,
    "schedule_hour": -1,
    "active": True,
}


def _file() -> Path:
    return config.user_dir(ctx.uid()) / "campaigns.json"


def _assets_root() -> Path:
    d = config.user_dir(ctx.uid()) / "campaigns"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _camp_dir(cid: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_\-]{1,40}", cid or ""):
        raise ValueError("Invalid campaign id")
    root = _assets_root().resolve()
    target = (root / cid).resolve()
    if root not in target.parents:
        raise ValueError("Invalid campaign path")
    return target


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


def _clean_hashtags(raw) -> list[str]:
    if isinstance(raw, str):
        parts = re.split(r"[\s,]+", raw)
    elif isinstance(raw, list):
        parts = [str(x) for x in raw]
    else:
        return []
    seen, out = set(), []
    for p in parts:
        tag = re.sub(r"[^A-Za-z0-9_]", "", p.lstrip("#").strip())[:40]
        if tag and tag.lower() not in seen:
            seen.add(tag.lower())
            out.append(tag)
        if len(out) >= 15:
            break
    return out


def _clamp_float(v, lo: float, hi: float, fallback: float) -> float:
    try:
        return round(max(lo, min(hi, float(v))), 3)
    except (TypeError, ValueError):
        return fallback


def _clamp_int(v, lo: int, hi: int, fallback: int) -> int:
    try:
        return max(lo, min(hi, int(round(float(v)))))
    except (TypeError, ValueError):
        return fallback


def normalize(raw: dict, existing: dict = None) -> dict:
    base = dict(DEFAULTS)
    if existing:
        base.update(existing)
    if not isinstance(raw, dict):
        return base

    logo_pos = str(raw.get("logo_pos", base["logo_pos"])).strip().lower()
    if logo_pos not in LOGO_POSITIONS:
        logo_pos = base["logo_pos"]

    sm_pos = str(raw.get("small_text_pos", base["small_text_pos"])).strip().lower()
    if sm_pos not in SMALL_TEXT_POSITIONS:
        sm_pos = base["small_text_pos"]

    lang = str(raw.get("language", base["language"])).strip().lower()
    if lang not in brain.CAPTION_LANGUAGES:
        lang = base["language"]

    accts = raw.get("accounts", base["accounts"])
    if isinstance(accts, list):
        accts = [str(x).strip()[:40] for x in accts if str(x).strip()][:20]
    else:
        accts = []

    out = {
        "id": base.get("id") or secrets.token_hex(6),
        "name": str(raw.get("name", base["name"]) or "New Campaign").strip()[:80] or "New Campaign",
        "brand": str(raw.get("brand", base["brand"]) or "").strip()[:80],
        "payout_info": str(raw.get("payout_info", base["payout_info"]) or "").strip()[:120],
        "brief": str(raw.get("brief", base["brief"]) or "").strip()[:1500],
        "source_url": str(raw.get("source_url", base["source_url"]) or "").strip()[:400],
        "logo_file": str(base.get("logo_file") or ""),
        "logo_pos": logo_pos,
        "logo_scale": _clamp_float(raw.get("logo_scale"), 0.06, 0.45, float(base["logo_scale"])),
        "logo_opacity": _clamp_float(raw.get("logo_opacity"), 0.15, 1.0, float(base["logo_opacity"])),
        "small_text": str(raw.get("small_text", base["small_text"]) or "").strip()[:100],
        "small_text_pos": sm_pos,
        "small_text_opacity": _clamp_float(raw.get("small_text_opacity"), 0.25, 1.0, float(base["small_text_opacity"])),
        "hashtags": _clean_hashtags(raw["hashtags"]) if "hashtags" in raw else list(base.get("hashtags") or []),
        "style_id": str(raw.get("style_id", base["style_id"]) or "").strip()[:60],
        "language": lang,
        "autopost": bool(raw["autopost"]) if "autopost" in raw else bool(base["autopost"]),
        "accounts": accts,
        "min_score": _clamp_int(raw.get("min_score"), 0, 100, int(base["min_score"])),
        "schedule_hour": _clamp_int(raw.get("schedule_hour"), -1, 23, int(base["schedule_hour"])),
        "active": bool(raw["active"]) if "active" in raw else bool(base["active"]),
        "updated": time.time(),
    }
    return out


def list_campaigns() -> list:
    with _lock:
        return _load()


def get(cid: str) -> dict | None:
    if not cid:
        return None
    for c in list_campaigns():
        if c.get("id") == cid:
            return c
    return None


def create(data: dict) -> dict:
    with _lock:
        items = _load()
        camp = normalize(data)
        camp["id"] = secrets.token_hex(6)
        camp["logo_file"] = ""
        camp["created"] = time.time()
        items.insert(0, camp)
        _save(items)
    ctx.bump()
    return camp


def update(cid: str, data: dict) -> dict | None:
    with _lock:
        items = _load()
        for i, item in enumerate(items):
            if item.get("id") == cid:
                updated = normalize(data, existing=item)
                updated["id"] = cid
                updated["logo_file"] = item.get("logo_file", "")
                updated["created"] = item.get("created", time.time())
                items[i] = updated
                _save(items)
                ctx.bump()
                return updated
    return None


def delete(cid: str) -> bool:
    with _lock:
        items = _load()
        kept = [c for c in items if c.get("id") != cid]
        if len(kept) == len(items):
            return False
        _save(kept)
    try:
        shutil.rmtree(_camp_dir(cid), ignore_errors=True)
    except ValueError:
        pass
    ctx.bump()
    return True


def _detect_image_ext(raw: bytes) -> str:
    if not raw or len(raw) > MAX_LOGO_BYTES:
        raise ValueError("Logo must be an image smaller than 5 MB.")
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if raw.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("Unsupported logo format. Upload a valid PNG, JPEG, or WebP image.")


def save_logo(cid: str, raw_bytes: bytes, filename: str = "") -> dict | None:
    ext = _detect_image_ext(raw_bytes)
    with _lock:
        items = _load()
        idx = next((i for i, c in enumerate(items) if c.get("id") == cid), None)
        if idx is None:
            return None
        d = _camp_dir(cid)
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("logo*"):
            old.unlink(missing_ok=True)
        safe_name = f"logo{ext}"
        dest = (d / safe_name).resolve()
        if d.resolve() not in dest.parents:
            raise ValueError("Invalid logo path")
        dest.write_bytes(raw_bytes)
        items[idx]["logo_file"] = safe_name
        items[idx]["updated"] = time.time()
        _save(items)
        camp = dict(items[idx])
    ctx.bump()
    return camp


def logo_path(cid: str) -> Path | None:
    camp = get(cid)
    if not camp or not camp.get("logo_file"):
        return None
    try:
        d = _camp_dir(cid).resolve()
        p = (d / camp["logo_file"]).resolve()
    except ValueError:
        return None
    if d not in p.parents or not p.is_file():
        return None
    return p


def delete_logo(cid: str) -> bool:
    with _lock:
        items = _load()
        idx = next((i for i, c in enumerate(items) if c.get("id") == cid), None)
        if idx is None:
            return False
        items[idx]["logo_file"] = ""
        items[idx]["updated"] = time.time()
        _save(items)
    try:
        d = _camp_dir(cid)
        if d.is_dir():
            for old in d.glob("logo*"):
                old.unlink(missing_ok=True)
    except ValueError:
        pass
    ctx.bump()
    return True


def overlay_for(cid: str) -> dict | None:
    """Return overlay_cfg dict for studio/render.py if campaign has logo or small_text."""
    camp = get(cid)
    if not camp:
        return None
    lp = logo_path(cid)
    sm = str(camp.get("small_text") or "").strip()
    if not lp and not sm:
        return None
    return {
        "logo_path": str(lp) if lp else "",
        "logo_pos": camp.get("logo_pos", "bottom-right"),
        "logo_scale": float(camp.get("logo_scale", 0.18)),
        "logo_opacity": float(camp.get("logo_opacity", 0.92)),
        "small_text": sm,
        "small_text_pos": camp.get("small_text_pos", "bottom"),
        "small_text_opacity": float(camp.get("small_text_opacity", 0.90)),
    }
