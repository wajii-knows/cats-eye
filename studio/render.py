"""Turns a time range into a vertical clip: 9:16 layout, bouncy word captions, hook title, cover."""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from . import brain, config, flags, roman, timeutil
from .media import NO_WINDOW, run

W, H = config.OUT_W, config.OUT_H

# ASS colours are &HBBGGRR. `size` is the ASS font size (line height); _Font turns it into real pixels.
STYLES = {
    "bounce": {"label": "Bounce", "font": "Poppins ExtraBold", "size": 132, "base": "FFFFFF", "active": "00F0FF",
               "strong": "FFFFFF", "outline": 7, "pop": 112, "upper": True, "per": 3},
    "hype": {"label": "Hype", "font": "Anton", "size": 152, "base": "FFFFFF", "active": "3C3CFF",
             "strong": "00D7FF", "outline": 7, "pop": 114, "upper": True, "per": 2},
    "clean": {"label": "Clean", "font": "Poppins ExtraBold", "size": 100, "base": "FFFFFF", "active": "6BD7FF",
              "strong": "FFFFFF", "outline": 5, "pop": 106, "upper": False, "per": 4},
    "gta_viral": {"label": "GTA Viral", "font": "Archivo Black", "size": 148, "base": "FFFFFF", "active": "00EAFF",
                  "strong": "40FF00", "outline": 9, "pop": 118, "upper": True, "per": 2,
                  "hook_box": "00EAFF", "hook_ink": "0A0A0A"},
    "vice_neon": {"label": "Vice Neon", "font": "Anton", "size": 150, "base": "FFFFFF", "active": "B469FF",
                  "strong": "FFFF00", "outline": 8, "pop": 115, "upper": True, "per": 2,
                  "hook_box": "140F1E", "hook_ink": "B469FF"},
}
HOOK = {"font": "Poppins ExtraBold", "size": 96, "ink": "14100E", "box": "FFFFFF", "pad_x": 36, "pad_y": 22, "radius": 26,
        "max_w": 900}
FONT_FILES = {"Poppins ExtraBold": "Poppins-ExtraBold.ttf", "Anton": "Anton-Regular.ttf", "Archivo Black": "ArchivoBlack-Regular.ttf"}
CAP_MAX_W = 960   # captions never run wider than this, whatever is said


class _Font:
    """Measures text exactly as the renderer will draw it, so every word can be placed by hand: the highlighted
    word can grow without pushing its neighbours, and the heading box fits its text."""
    _cache: dict = {}

    def __init__(self, name):
        import struct
        path = Path(__file__).resolve().parent / "fonts" / FONT_FILES.get(name, FONT_FILES["Poppins ExtraBold"])
        d = path.read_bytes()
        tables = {}
        for i in range(struct.unpack(">H", d[4:6])[0]):
            tag, _, off, _ = struct.unpack(">4sIII", d[12 + 16 * i: 28 + 16 * i])
            tables[tag] = off
        self.upm = struct.unpack(">H", d[tables[b"head"] + 18: tables[b"head"] + 20])[0]
        o = tables[b"OS/2"]
        self.asc, self.desc = struct.unpack(">HH", d[o + 74: o + 78])      # what the renderer sizes the font by
        self.cap = struct.unpack(">h", d[o + 88: o + 90])[0] or int(self.upm * 0.7)
        self.path = str(path)
        self._pil = {}

    @classmethod
    def get(cls, name):
        if name not in cls._cache:
            cls._cache[name] = cls(name)
        return cls._cache[name]

    def em(self, size):
        return size * self.upm / (self.asc + self.desc)

    def width(self, text, size):
        """Pixels wide at this ASS size."""
        try:
            from PIL import ImageFont
            if "f" not in self._pil:
                self._pil["f"] = ImageFont.truetype(self.path, 200)
            return self._pil["f"].getlength(text) * self.em(size) / 200
        except Exception:  # noqa: BLE001 - no measuring library: a fair estimate keeps clips rendering
            return len(text) * self.em(size) * 0.62

    def cap_shift(self, size):
        """How far below the anchor the middle of a capital letter sits when text is centred on a point."""
        return ((self.asc - self.desc) / 2 - self.cap / 2) * size / (self.asc + self.desc)


CAPTION_LEAD = 0.0  # measured: word stamps are within 0.15 s of the voice, so no shift is needed
def install_fonts():
    """Copy the bundled caption fonts next to the data, so captions look the same on every machine and server."""
    src = Path(__file__).resolve().parent / "fonts"
    for f in src.glob("*.ttf"):
        if not (config.FONTS_DIR / f.name).exists():
            shutil.copyfile(f, config.FONTS_DIR / f.name)


FACECAM_CORNERS = {
    "cam_tl": (0.0, 0.0, 0.28, 0.32),    # Top-Left (Techno Gamerz, xQc)
    "cam_tr": (0.72, 0.0, 0.28, 0.32),   # Top-Right (IShowSpeed)
    "cam_ml": (0.0, 0.34, 0.24, 0.28),   # Mid-Left (Kai Cenat / chat below cam)
    "cam_mr": (0.76, 0.34, 0.24, 0.28),  # Mid-Right
    "cam_bl": (0.0, 0.65, 0.28, 0.35),   # Bottom-Left
    "cam_br": (0.72, 0.65, 0.28, 0.35),  # Bottom-Right
}
FACECAM_LAYOUTS = ("facecam", "cam_tl", "cam_tr", "cam_ml", "cam_mr", "cam_bl", "cam_br")
COLOR_PUNCH = "eq=brightness=-0.02:contrast=1.06:saturation=1.18"

LAYOUTS = {
    "multishot": "Multishot (dynamic cuts)",
    "facecam": "Streamer cam (auto-detects facecam + gameplay)",
    "blur": "Full frame + blurred fill",
    "zoom": "Zoomed in + blurred fill",
    "crop": "Fill the screen (centre crop)",
}


def resolve_facecam_box(layout: str = "facecam", facecam_box=None):
    """Return normalized (x, y, w, h) from a detected facecam_box or explicit preset, else None."""
    if isinstance(facecam_box, (list, tuple)) and len(facecam_box) == 4:
        try:
            bx, by, bw, bh = [float(v) for v in facecam_box]
            if 0.0 <= bx < 1.0 and 0.0 <= by < 1.0 and 0.05 <= bw <= 0.65 and 0.05 <= bh <= 0.65:
                return (
                    round(max(0.0, min(1.0 - bw, bx)), 4),
                    round(max(0.0, min(1.0 - bh, by)), 4),
                    round(bw, 4),
                    round(bh, 4),
                )
        except (TypeError, ValueError):
            pass
    if layout in FACECAM_CORNERS:
        return FACECAM_CORNERS[layout]
    return None


def _compute_frame_stats(valid_frames: list) -> dict:
    """Compute time-averaged grayscale, gradient, and YCbCr skin probability maps for corner PiP detection."""
    import numpy as np
    fh, fw = valid_frames[0].shape[:2]
    grays, skins = [], []
    for rgb in valid_frames:
        if rgb.shape[:2] != (fh, fw):
            continue
        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)
        gray = 0.299 * r + 0.587 * g + 0.114 * b
        cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
        cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
        skin = (
            (r > 60.0) & (g > 40.0) & (b > 20.0)
            & (r > g) & (r > b)
            & ((r - np.minimum(g, b)) > 12.0)
            & (cb >= 77.0) & (cb <= 127.0)
            & (cr >= 133.0) & (cr <= 173.0)
        )
        grays.append(gray)
        skins.append(skin.astype(np.float32))
    mean_gray = np.mean(grays, axis=0)
    mean_skin = np.mean(skins, axis=0)
    gx = np.abs(mean_gray[:, 2:] - mean_gray[:, :-2])
    gy = np.abs(mean_gray[2:, :] - mean_gray[:-2, :])
    global_edge = float(gx.mean() + gy.mean()) * 0.5 + 1e-3
    center_skin = float(mean_skin[int(fh * 0.35):int(fh * 0.65), int(fw * 0.35):int(fw * 0.65)].mean())
    return {
        "fh": fh, "fw": fw,
        "mean_gray": mean_gray, "mean_skin": mean_skin,
        "gx": gx, "gy": gy, "global_edge": global_edge,
        "center_skin": center_skin,
    }


def _corner_border_stats(stats: dict, is_left: bool, is_top: bool) -> tuple:
    """Measure persistent L-shaped rectangular border strength & coverage in one corner quadrant."""
    import numpy as np
    fh, fw = stats["fh"], stats["fw"]
    gx, gy, global_edge = stats["gx"], stats["gy"], stats["global_edge"]
    best_rank = -1.0
    best_min_b, best_min_cov = 0.0, 0.0
    best_w, best_h = 0.28, (0.32 if is_top else 0.35)
    for w_cand in (0.24, 0.28, 0.32):
        for h_cand in (0.28, 0.32, 0.35):
            vx = int(round((w_cand if is_left else (1.0 - w_cand)) * fw))
            hy = int(round((h_cand if is_top else (1.0 - h_cand)) * fh))
            vx_idx = max(1, min(gx.shape[1] - 2, vx - 1))
            hy_idx = max(1, min(gy.shape[0] - 2, hy - 1))
            y_sl = slice(0, min(gx.shape[0], hy)) if is_top else slice(max(0, hy), gx.shape[0])
            x_sl = slice(0, min(gy.shape[1], vx)) if is_left else slice(max(0, vx), gy.shape[1])
            if y_sl.stop <= y_sl.start or x_sl.stop <= x_sl.start:
                continue
            v_strip = gx[y_sl, max(0, vx_idx - 1):min(gx.shape[1], vx_idx + 2)]
            h_strip = gy[max(0, hy_idx - 1):min(gy.shape[0], hy_idx + 2), x_sl]
            v_row = np.max(v_strip, axis=1)
            h_col = np.max(h_strip, axis=0)
            v_edge = float(np.mean(v_row))
            h_edge = float(np.mean(h_col))
            v_cov = float(np.mean(v_row > 1.2 * global_edge))
            h_cov = float(np.mean(h_col > 1.2 * global_edge))
            min_b = min(v_edge, h_edge) / global_edge
            min_cov = min(v_cov, h_cov)
            rank = 0.6 * min_b + 1.4 * min_cov
            if rank > best_rank:
                best_rank = rank
                best_min_b, best_min_cov = min_b, min_cov
                best_w, best_h = w_cand, h_cand
    return best_min_b, best_min_cov, best_w, best_h


def _mid_side_border_stats(stats: dict, is_left: bool) -> tuple:
    """Measure persistent 3-sided rectangular PiP border strength & coverage in mid-left or mid-right side zones."""
    import numpy as np
    fh, fw = stats["fh"], stats["fw"]
    gx, gy, global_edge = stats["gx"], stats["gy"], stats["global_edge"]
    best_rank = -1.0
    best_min_b, best_min_cov = 0.0, 0.0
    best_y, best_w, best_h = 0.34, 0.24, 0.26
    for y_cand in (0.28, 0.32, 0.36, 0.40, 0.44):
        for w_cand in (0.18, 0.21, 0.24, 0.28):
            for h_cand in (0.18, 0.22, 0.26, 0.30):
                if y_cand + h_cand > 0.78:
                    continue
                rx = 0.0 if is_left else 1.0 - w_cand
                x0, x1 = int(round(rx * fw)), int(round((rx + w_cand) * fw))
                y0, y1 = int(round(y_cand * fh)), int(round((y_cand + h_cand) * fh))
                vx = x1 if is_left else x0
                vx_idx = max(1, min(gx.shape[1] - 2, vx - 1))
                ty_idx = max(1, min(gy.shape[0] - 2, y0 - 1))
                by_idx = max(1, min(gy.shape[0] - 2, y1 - 1))
                y_sl = slice(max(0, y0), min(gx.shape[0], y1))
                x_sl = slice(max(0, x0), min(gy.shape[1], x1))
                if y_sl.stop <= y_sl.start or x_sl.stop <= x_sl.start:
                    continue
                v_row = np.max(gx[y_sl, max(0, vx_idx - 2):min(gx.shape[1], vx_idx + 3)], axis=1)
                t_col = np.max(gy[max(0, ty_idx - 2):min(gy.shape[0], ty_idx + 3), x_sl], axis=0)
                b_col = np.max(gy[max(0, by_idx - 2):min(gy.shape[0], by_idx + 3), x_sl], axis=0)
                ve = float(np.mean(v_row)) / global_edge
                te = float(np.mean(t_col)) / global_edge
                be = float(np.mean(b_col)) / global_edge
                vc = float(np.mean(v_row > 1.2 * global_edge))
                tc = float(np.mean(t_col > 1.2 * global_edge))
                bc = float(np.mean(b_col > 1.2 * global_edge))
                min_b = min(ve, te, be)
                min_cov = min(vc, tc, bc)
                rank = 0.6 * min_b + 1.4 * min_cov
                if rank > best_rank:
                    best_rank = rank
                    best_min_b, best_min_cov = min_b, min_cov
                    best_y, best_w, best_h = y_cand, w_cand, h_cand
    return best_min_b, best_min_cov, best_y, best_w, best_h


def analyze_framing_from_frames(frames: list) -> dict:
    """Analyze sampled frames to determine vertical framing mode without false-cropping empty corners.
    Returns {'mode': 'facecam'|'speaker_crop'|'wide', 'facecam_box': (x,y,w,h)|None, 'focus_x': float, 'face_count': int}."""
    import numpy as np
    valid = [np.asarray(f, dtype=np.uint8) for f in (frames or []) if f is not None and getattr(f, "ndim", 0) == 3 and f.shape[0] >= 36 and f.shape[1] >= 64]
    if not valid:
        return {"mode": "wide", "facecam_box": None, "focus_x": 0.5, "face_count": 0}

    stats = _compute_frame_stats(valid)

    # 1. Try FaceDetector (OpenCV / registered detector) first
    det_faces_per_frame = []
    det_available = False
    try:
        from .pipeline.stages.analyze_snapshots import get_face_detector
        det = get_face_detector()
        if det and det.available:
            det_available = True
            for rgb in valid:
                det_faces_per_frame.append(list(det.detect(rgb) or []))
    except Exception:  # noqa: BLE001
        det_faces_per_frame = []

    if det_available and det_faces_per_frame:
        quad_obs = {"cam_tl": [], "cam_tr": [], "cam_ml": [], "cam_mr": [], "cam_bl": [], "cam_br": []}
        main_faces = []
        for flist in det_faces_per_frame:
            for b in flist:
                if not isinstance(b, (list, tuple)) or len(b) != 4:
                    continue
                bx, by, bw, bh = [float(v) for v in b]
                area = bw * bh
                cx, cy = bx + 0.5 * bw, by + 0.5 * bh
                q = None
                if 0.002 <= area <= 0.14:
                    if cx < 0.36 and cy < 0.34:
                        q = "cam_tl"
                    elif cx > 0.64 and cy < 0.34:
                        q = "cam_tr"
                    elif cx < 0.34 and 0.34 <= cy <= 0.64:
                        q = "cam_ml"
                    elif cx > 0.66 and 0.34 <= cy <= 0.64:
                        q = "cam_mr"
                    elif cx < 0.36 and cy > 0.64:
                        q = "cam_bl"
                    elif cx > 0.64 and cy > 0.64:
                        q = "cam_br"
                if q:
                    quad_obs[q].append((bx, by, bw, bh, cx, cy))
                else:
                    main_faces.append((bx, by, bw, bh, cx, cy))

        min_hits = max(1, len(valid) // 2)
        best_q = None
        best_q_len = 0
        for q, obs in quad_obs.items():
            if len(obs) >= min_hits:
                cxs, cys = [o[4] for o in obs], [o[5] for o in obs]
                if float(np.std(cxs)) <= 0.06 and float(np.std(cys)) <= 0.06 and len(obs) > best_q_len:
                    best_q = q
                    best_q_len = len(obs)

        if best_q is not None:
            obs = quad_obs[best_q]
            fcx = float(np.median([o[4] for o in obs]))
            fcy = float(np.median([o[5] for o in obs]))
            fbw = float(np.median([o[2] for o in obs]))
            fbh = float(np.median([o[3] for o in obs]))
            is_left = best_q in ("cam_tl", "cam_ml", "cam_bl")
            is_mid = best_q in ("cam_ml", "cam_mr")
            is_top = best_q in ("cam_tl", "cam_tr")
            if is_mid:
                min_b, min_cov, ry, rw, rh = _mid_side_border_stats(stats, is_left)
                rx = 0.0 if is_left else round(1.0 - rw, 4)
            else:
                min_b, min_cov, rw, rh = _corner_border_stats(stats, is_left, is_top)
                rx = 0.0 if is_left else round(1.0 - rw, 4)
                ry = 0.0 if is_top else round(1.0 - rh, 4)

            # Reject wide multi-person bottom/mid-side faces without a PiP border when other people sit beside them
            same_row_mains = [m for m in main_faces if abs(m[5] - fcy) < 0.20]
            irl_multi = (not is_top) and bool(same_row_mains) and not (min_b >= 1.8 and min_cov >= 0.55)
            if not irl_multi:
                border_encloses = (rx <= fcx <= rx + rw) and (ry <= fcy <= ry + rh)
                if min_b >= 1.6 and min_cov >= 0.55 and border_encloses:
                    box = (rx, ry, rw, rh)
                else:
                    cw = round(max(0.22, min(0.36, fbw * 2.5)), 4)
                    ch = round(max(0.22, min(0.38, fbh * 2.3)), 4)
                    cx = round(max(0.0, min(1.0 - cw, fcx - 0.5 * cw)), 4)
                    cy = round(max(0.0, min(1.0 - ch, fcy - 0.5 * ch)), 4)
                    box = (cx, cy, cw, ch)
                return {"mode": "facecam", "facecam_box": box, "focus_x": 0.5, "face_count": 1}

        non_empty = [f for f in det_faces_per_frame if f]
        if non_empty:
            med_faces = int(round(float(np.median([len(f) for f in non_empty]))))
            if med_faces == 1:
                focus_x = round(float(np.median([f[0][0] + 0.5 * f[0][2] for f in non_empty])), 4)
                return {"mode": "speaker_crop", "facecam_box": None, "focus_x": focus_x, "face_count": 1}
            if med_faces >= 2:
                return {"mode": "wide", "facecam_box": None, "focus_x": 0.5, "face_count": med_faces}

    # 2. Strict Zero-CV corner & mid-side webcam detector (requires continuous PiP border + inner skin + brightness)
    fh, fw = stats["fh"], stats["fw"]
    mean_gray, mean_skin = stats["mean_gray"], stats["mean_skin"]
    center_skin = stats["center_skin"]

    best_box = None
    best_score = -1e9
    for key, (cx0, cy0, _cw0, _ch0) in FACECAM_CORNERS.items():
        is_left = cx0 < 0.5
        is_mid = key in ("cam_ml", "cam_mr")
        is_top = key in ("cam_tl", "cam_tr")
        if is_mid:
            min_b, min_cov, ry, refined_w, refined_h = _mid_side_border_stats(stats, is_left)
            rx = 0.0 if is_left else round(1.0 - refined_w, 4)
            b_thresh, cov_thresh = 2.2, 0.65
        else:
            min_b, min_cov, refined_w, refined_h = _corner_border_stats(stats, is_left, is_top)
            rx = 0.0 if is_left else round(1.0 - refined_w, 4)
            ry = 0.0 if is_top else round(1.0 - refined_h, 4)
            b_thresh = 1.5 if is_top else 2.0
            cov_thresh = 0.55 if is_top else 0.70

        if min_b < b_thresh or min_cov < cov_thresh:
            continue

        x0, x1 = int(round(rx * fw)), int(round((rx + refined_w) * fw))
        y0, y1 = int(round(ry * fh)), int(round((ry + refined_h) * fh))
        pw, ph = max(4, x1 - x0), max(4, y1 - y0)

        patch_gray = mean_gray[y0:y1, x0:x1]
        inner_gray = patch_gray[int(ph * 0.18):int(ph * 0.85), int(pw * 0.20):int(pw * 0.80)]
        if not inner_gray.size or float(inner_gray.mean()) < 30.0 or float(inner_gray.std()) < 10.0:
            continue

        patch_skin = mean_skin[y0:y1, x0:x1]
        inner_skin_patch = patch_skin[int(ph * 0.18):int(ph * 0.85), int(pw * 0.20):int(pw * 0.80)]
        inner_skin = float(inner_skin_patch.mean()) if inner_skin_patch.size else 0.0
        outer_skin = max(0.0, (float(patch_skin.mean()) * patch_skin.size - inner_skin * inner_skin_patch.size) / max(1, patch_skin.size - inner_skin_patch.size))
        skin_signal = max(0.0, inner_skin - 0.5 * center_skin) + max(0.0, inner_skin - outer_skin)
        if inner_skin < 0.08 or inner_skin <= outer_skin * 1.1 or skin_signal < 0.06:
            continue

        portrait_signal = min(1.0, float(inner_gray.std()) / 32.0)
        total_score = 3.2 * skin_signal + 1.1 * min(3.0, min_b) + 0.4 * portrait_signal
        if total_score > best_score:
            best_score = total_score
            best_box = (rx, ry, refined_w, refined_h)

    if best_box is not None:
        return {"mode": "facecam", "facecam_box": best_box, "focus_x": 0.5, "face_count": 1}

    return {"mode": "wide", "facecam_box": None, "focus_x": 0.5, "face_count": 0}


def detect_facecam_from_frames(frames: list):
    """Return normalized (x, y, w, h) corner PiP facecam box from sampled RGB frames, or None if no corner facecam exists."""
    return analyze_framing_from_frames(frames).get("facecam_box")


def analyze_clip_framing(src: Path, start: float = 0.0, end: float = 0.0) -> dict:
    """Sample up to 4 640x360 frames across [start, end] and determine clip framing ('facecam', 'speaker_crop', or 'wide')."""
    import numpy as np
    from PIL import Image
    dur = max(0.5, float(end) - float(start))
    offsets = [start + dur * frac for frac in ((0.15, 0.38, 0.62, 0.85) if dur >= 3.0 else (0.5,))]
    frames = []
    tmp_dir = Path(tempfile.mkdtemp(prefix="fc_det_"))
    try:
        for idx, ts in enumerate(offsets):
            out_jpg = tmp_dir / f"f{idx}.jpg"
            p = subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-ss", f"{max(0.0, ts):.2f}", "-i", str(src),
                 "-frames:v", "1", "-vf", "scale=640:360", "-q:v", "4", str(out_jpg)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
                creationflags=NO_WINDOW, timeout=15,
            )
            if p.returncode == 0 and out_jpg.is_file():
                with Image.open(out_jpg) as im:
                    frames.append(np.asarray(im.convert("RGB"), dtype=np.uint8))
    except Exception:  # noqa: BLE001
        pass
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
    return analyze_framing_from_frames(frames)


def auto_detect_facecam(src: Path, start: float = 0.0, end: float = 0.0):
    """Return detected corner PiP facecam box (x, y, w, h) for [start, end], or None."""
    return analyze_clip_framing(src, start, end).get("facecam_box")


def _ts(t):
    return timeutil.sec_to_ass(t)


def _clean(text):
    return re.sub(r"[\x00-\x1f\x7f]+", " ", re.sub(r"[{}\\]", "", str(text))).strip()


def _key(word):
    return re.sub(r"[^a-z0-9']", "", word.lower())


def _groups(words, per):
    out, cur = [], []
    for w in words:
        if cur and (len(cur) >= per or sum(len(x["w"]) for x in cur) + len(w["w"]) > 16
                    or w["s"] - cur[-1]["e"] > 0.45 or cur[-1]["w"][-1:] in ".?!"):
            out.append(cur)
            cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def _rgb_to_ass(color: str, fallback: str = "FFFFFF") -> str:
    """Convert #RRGGBB (RGB hex) or 6-hex ASS BBGGRR into ASS BBGGRR."""
    s = str(color or "").strip()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", s):
        return f"{s[5:7]}{s[3:5]}{s[1:3]}".upper()
    if re.fullmatch(r"[0-9A-Fa-f]{6}", s):
        return s.upper()
    return fallback


def _rgb_tuple(color: str, fallback=(245, 158, 11)) -> tuple[int, int, int]:
    s = str(color or "").strip()
    if re.fullmatch(r"#[0-9A-Fa-f]{6}", s):
        return int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16)
    return fallback


def _merge_style(style_name: str, style_cfg: dict = None) -> dict:
    """Combine built-in STYLES entry with optional custom style_cfg overrides."""
    base = dict(STYLES.get(style_name, STYLES["bounce"]))
    st = {
        "font": base["font"],
        "size": int(base["size"]),
        "base": _rgb_to_ass(base["base"], "FFFFFF"),
        "active": _rgb_to_ass(base["active"], "00F0FF"),
        "strong": _rgb_to_ass(base["strong"], "FFFFFF"),
        "outline": int(base["outline"]),
        "pop": int(base["pop"]),
        "upper": bool(base["upper"]),
        "per": int(base["per"]),
        "hook_box": _rgb_to_ass(base.get("hook_box", HOOK["box"]), HOOK["box"]),
        "hook_ink": _rgb_to_ass(base.get("hook_ink", HOOK["ink"]), HOOK["ink"]),
        "hook_size": int(HOOK["size"]),
        "show_hook": True,
        "show_captions": True,
        "hook_y": 0,
        "cap_y": 0,
        "animation": "clean" if style_name == "clean" else "bounce",
    }
    if not isinstance(style_cfg, dict) or not style_cfg:
        return st
    if style_cfg.get("font") in FONT_FILES:
        st["font"] = style_cfg["font"]
    for k in ("size", "outline", "per", "hook_size", "hook_y", "cap_y"):
        if style_cfg.get(k) is not None:
            st[k] = int(style_cfg[k])
    for ck in ("base", "active", "strong", "hook_box", "hook_ink"):
        if style_cfg.get(ck):
            st[ck] = _rgb_to_ass(style_cfg[ck], st[ck])
    if "upper" in style_cfg:
        st["upper"] = bool(style_cfg["upper"])
    if "show_hook" in style_cfg:
        st["show_hook"] = bool(style_cfg["show_hook"])
    if "show_captions" in style_cfg:
        st["show_captions"] = bool(style_cfg["show_captions"])
    anim = str(style_cfg.get("animation") or st["animation"]).lower()
    st["animation"] = anim
    if anim == "clean":
        st["pop"] = 104
    elif anim == "plain":
        st["pop"] = 100
    elif anim == "comic":
        st["pop"] = max(st["pop"], 120)
        st["outline"] = max(st["outline"], 9)
    return st


def geometry(src_w, src_h, layout, cam_mode: str = ""):
    """Where the video sits in the 1080x1920 frame, and where hook and captions go."""
    if cam_mode == "bottom":
        top_h = int(round(H * 0.62 / 2)) * 2  # Top 62% (1190px) gameplay + Bottom 38% (730px) facecam
        return "facecam", top_h, 240, top_h
    if src_h >= src_w and layout not in ("crop", "multishot") and layout not in FACECAM_LAYOUTS and cam_mode != "corner":
        layout = "crop"  # already vertical or square: nothing to gain from a blurred fill
    if layout in FACECAM_LAYOUTS and cam_mode != "corner":
        top_h = int(round(H * 0.38 / 2)) * 2  # Top 38% (730px) facecam + Bottom 62% (1190px) gameplay
        return layout, top_h, top_h, 1420
    if layout in ("blur", "multishot"):
        fg_h = min(H, int(round(W * src_h / src_w / 2)) * 2) if (src_w and src_h) else int(W * 9 / 16)
    elif layout == "zoom":
        fg_h = 1000
    else:
        fg_h = H
    top = (H - fg_h) // 2
    if layout == "crop":
        return layout, fg_h, 300, 1380
    return layout, fg_h, max(230, top - 190), min(1640, top + fg_h + 180)


def _hook_events(hook, dur, y, style_name="bounce", hook_size=None, hook_box_hex=None):
    """The heading: styled text in a rounded pill box that fits it, on one line or two balanced ones."""
    st = STYLES.get(style_name, STYLES["bounce"])
    hook_box = _rgb_to_ass(hook_box_hex, st.get("hook_box", HOOK["box"])) if hook_box_hex else st.get("hook_box", HOOK["box"])
    f, size = _Font.get(HOOK["font"]), int(hook_size or HOOK["size"])
    words = hook.split()
    if not words:
        return []
    lines = [" ".join(words)]
    if f.width(lines[0], size) > HOOK["max_w"] and len(words) > 1:      # two lines, split where they come out most even
        cut = min(range(1, len(words)), key=lambda i: max(f.width(" ".join(words[:i]), size), f.width(" ".join(words[i:]), size)))
        lines = [" ".join(words[:cut]), " ".join(words[cut:])]
    widest = max(f.width(l, size) for l in lines)
    if widest > HOOK["max_w"]:
        size = max(40, int(size * HOOK["max_w"] / widest))
        widest = max(f.width(l, size) for l in lines)
    line_h = f.em(size) * 1.16
    bw, bh = widest + 2 * HOOK["pad_x"], line_h * len(lines) + 2 * HOOK["pad_y"]
    x0, y0, r = (W - bw) / 2, y - bh / 2, min(HOOK["radius"], bh / 2)
    x1, y1 = x0 + bw, y0 + bh
    n = lambda v: f"{v:.0f}"                                                         # noqa: E731
    box = (f"m {n(x0 + r)} {n(y0)} l {n(x1 - r)} {n(y0)} b {n(x1)} {n(y0)} {n(x1)} {n(y0)} {n(x1)} {n(y0 + r)} "
           f"l {n(x1)} {n(y1 - r)} b {n(x1)} {n(y1)} {n(x1)} {n(y1)} {n(x1 - r)} {n(y1)} "
           f"l {n(x0 + r)} {n(y1)} b {n(x0)} {n(y1)} {n(x0)} {n(y1)} {n(x0)} {n(y1 - r)} "
           f"l {n(x0)} {n(y0 + r)} b {n(x0)} {n(y0)} {n(x0)} {n(y0)} {n(x0 + r)} {n(y0)}")
    span = f"{_ts(0)},{_ts(dur)}"
    ev = [f"Dialogue: 3,{span},Hook,,0,0,0,,{{\\an7\\pos(0,0)\\c&H{hook_box}&\\p1}}{box}{{\\p0}}"]
    for i, line in enumerate(lines):
        cy = y - line_h * (len(lines) - 1) / 2 + i * line_h - f.cap_shift(size)
        ev.append(f"Dialogue: 4,{span},Hook,,0,0,0,,{{\\an5\\pos({W // 2},{cy:.0f})\\fs{size}}}{line}")
    return ev


def _pill_events(label: str, dur: float, y: float, box_col: str = "14100E", ink_col: str = "FFFFFF") -> list:
    """Corner pill badge used for A/B split-screen comparisons (e.g. 'GTA 5 (2013)' vs 'GTA 6 (2026)')."""
    text = _clean(label)
    if not text:
        return []
    f, size = _Font.get(HOOK["font"]), 54
    tw = min(680, f.width(text, size))
    if f.width(text, size) > 680:
        size = max(32, int(size * 680 / max(1, f.width(text, size))))
        tw = f.width(text, size)
    pad_x, pad_y, rad = 24, 14, 18
    bw, bh = tw + 2 * pad_x, f.em(size) * 1.15 + 2 * pad_y
    cx = 44 + bw / 2
    x0, y0, r = cx - bw / 2, y - bh / 2, min(rad, bh / 2)
    x1, y1 = x0 + bw, y0 + bh
    n = lambda v: f"{v:.0f}"                                                         # noqa: E731
    box = (f"m {n(x0 + r)} {n(y0)} l {n(x1 - r)} {n(y0)} b {n(x1)} {n(y0)} {n(x1)} {n(y0)} {n(x1)} {n(y0 + r)} "
           f"l {n(x1)} {n(y1 - r)} b {n(x1)} {n(y1)} {n(x1)} {n(y1)} {n(x1 - r)} {n(y1)} "
           f"l {n(x0 + r)} {n(y1)} b {n(x0)} {n(y1)} {n(x0)} {n(y1)} {n(x0)} {n(y1 - r)} "
           f"l {n(x0)} {n(y0 + r)} b {n(x0)} {n(y0)} {n(x0)} {n(y0)} {n(x0 + r)} {n(y0)}")
    span = f"{_ts(0)},{_ts(dur)}"
    cy = y - f.cap_shift(size)
    return [
        f"Dialogue: 3,{span},Hook,,0,0,0,,{{\\an7\\pos(0,0)\\c&H{box_col}&\\p1}}{box}{{\\p0}}",
        f"Dialogue: 4,{span},Hook,,0,0,0,,{{\\an5\\pos({cx:.0f},{cy:.0f})\\fs{size}\\c&H{ink_col}&}}{text}",
    ]


def build_ass(words, start, end, hook, style_name, highlight, hook_y, cap_y, top_label: str = "", bottom_label: str = "", style_cfg: dict = None, overlay_cfg: dict = None) -> str:
    st = _merge_style(style_name, style_cfg)
    hook_ink = st["hook_ink"]
    eff_hook_y = st["hook_y"] if st["hook_y"] > 0 else hook_y
    eff_cap_y = st["cap_y"] if st["cap_y"] > 0 else cap_y
    words = [dict(w, s=w["s"] - CAPTION_LEAD, e=w["e"] - CAPTION_LEAD) for w in words]
    strong = {_key(h) for h in highlight if _key(h)}
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{st['font']},{st['size']},&H00{st['base']},&H00{st['base']},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,{st['outline']},0,5,0,0,0,1
Style: Hook,{HOOK['font']},{st['hook_size']},&H00{hook_ink},&H00{hook_ink},&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,5,0,0,0,1
Style: Small,Poppins ExtraBold,44,&H00FFFFFF,&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,3,0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    dur = end - start
    ev = []
    if st["show_hook"]:
        ev += _hook_events(brain.censor_profanity(_clean(hook)), dur, eff_hook_y, style_name=style_name,
                           hook_size=st["hook_size"], hook_box_hex=st["hook_box"])
    if top_label:
        ev += _pill_events(brain.censor_profanity(top_label), dur, 120, box_col="14100E", ink_col="FFFFFF")
    if bottom_label:
        ev += _pill_events(brain.censor_profanity(bottom_label), dur, 1080, box_col="00EAFF", ink_col="0A0A0A")

    small_text = brain.censor_profanity(_clean((overlay_cfg or {}).get("small_text") or ""))
    if small_text:
        sm_pos = str((overlay_cfg or {}).get("small_text_pos") or "bottom").lower()
        sm_y = 140 if sm_pos == "top" else 1710
        sm_op = max(0.25, min(1.0, float((overlay_cfg or {}).get("small_text_opacity") or 0.9)))
        alpha_hex = f"{int(round((1.0 - sm_op) * 255)):02X}"
        ev.append(f"Dialogue: 5,{_ts(0)},{_ts(dur)},Small,,40,40,0,,{{\\an5\\pos({W // 2},{sm_y})\\alpha&H{alpha_hex}&}}{small_text}")

    if not st["show_captions"]:
        return head + "\n".join(ev) + "\n"

    f = _Font.get(st["font"])
    inside = [dict(w, w=_clean(w["w"])) for w in words if w["s"] >= start - 0.05 and w["s"] < end]
    inside = sorted((w for w in inside if w["w"]), key=lambda w: w["s"])
    for i, w in enumerate(inside[:-1]):
        w["e"] = max(w["s"], min(w["e"], inside[i + 1]["s"]))
    groups = _groups(inside, st["per"])
    anim = st["animation"]
    for gi, g in enumerate(groups):
        g_start = max(0.0, g[0]["s"] - start)
        g_end = min(g[-1]["e"] + 0.25, groups[gi + 1][0]["s"] if gi + 1 < len(groups) else end) - start
        if g_end - g_start < 0.02:
            continue
        texts = []
        for x in g:
            t = brain.censor_profanity(re.sub(r"[.,;:]+$", "", x["w"]))
            texts.append(t.upper() if st["upper"] else t)
        if not all(roman.drawable(t) for t in texts):
            # A script the caption font cannot draw (Japanese, Thai, Chinese...): its words cannot be measured, so
            # they are not placed one by one. The line is drawn whole and centred, in a font the system has for it.
            line = " ".join(texts)
            fs = max(44, min(int(st["size"] * 0.7), int(1500 / max(1, len(line)) * 1.6)))
            ev.append(f"Dialogue: 1,{_ts(g_start)},{_ts(g_end)},Cap,,60,60,0,,{{\\an5\\pos({W // 2},{eff_cap_y:.0f})\\q0\\fs{fs}}}{line}")
            continue
        size = st["size"]
        gap = f.width("n n", size) - 2 * f.width("n", size) + (2 * st["outline"] + 6) * size / max(1, st["size"])
        total = sum(f.width(t, size) for t in texts) + gap * (len(texts) - 1)
        if total > CAP_MAX_W:                                  # a long phrase: shrink it to fit, never run off the frame
            size = max(36, int(size * CAP_MAX_W / total))
            gap = f.width("n n", size) - 2 * f.width("n", size) + (2 * st["outline"] + 6) * size / max(1, st["size"])
            total = sum(f.width(t, size) for t in texts) + gap * (len(texts) - 1)

        if anim in ("box", "pill"):
            pad_x, pad_y = 26, 14
            em_h = f.em(size) * 1.15
            bx0, by0 = (W - total) / 2 - pad_x, eff_cap_y - em_h / 2 - pad_y
            bx1, by1 = (W + total) / 2 + pad_x, eff_cap_y + em_h / 2 + pad_y
            rad = 8 if anim == "box" else min(28, (by1 - by0) / 2)
            nv = lambda v: f"{v:.0f}"                                                  # noqa: E731
            pbox = (f"m {nv(bx0 + rad)} {nv(by0)} l {nv(bx1 - rad)} {nv(by0)} b {nv(bx1)} {nv(by0)} {nv(bx1)} {nv(by0)} {nv(bx1)} {nv(by0 + rad)} "
                    f"l {nv(bx1)} {nv(by1 - rad)} b {nv(bx1)} {nv(by1)} {nv(bx1)} {nv(by1)} {nv(bx1 - rad)} {nv(by1)} "
                    f"l {nv(bx0 + rad)} {nv(by1)} b {nv(bx0)} {nv(by1)} {nv(bx0)} {nv(by1)} {nv(bx0)} {nv(by1 - rad)} "
                    f"l {nv(bx0)} {nv(by0 + rad)} b {nv(bx0)} {nv(by0)} {nv(bx0)} {nv(by0)} {nv(bx0 + rad)} {nv(by0)}")
            ev.append(f"Dialogue: 0,{_ts(g_start)},{_ts(g_end)},Cap,,0,0,0,,{{\\an7\\pos(0,0)\\bord0\\c&H14100E&\\p1}}{pbox}{{\\p0}}")

        cy = eff_cap_y - f.cap_shift(size)
        x = (W - total) / 2
        for i, (w, t) in enumerate(zip(g, texts)):
            wd = f.width(t, size)
            p = max(104, min(st["pop"], 100 + int(2200 / max(wd, 1)))) if st["pop"] > 100 else 100
            pos = f"\\an5\\pos({x + wd / 2:.0f},{cy:.0f})\\fs{size}"
            x += wd + gap
            a = max(g_start, w["s"] - start)
            b = (g[i + 1]["s"] - start) if i + 1 < len(g) else g_end
            base = st["strong"] if _key(w["w"]) in strong else st["base"]
            if a - g_start >= 0.02:                                                   # waiting to be said
                ev.append(f"Dialogue: 1,{_ts(g_start)},{_ts(a)},Cap,,0,0,0,,{{{pos}\\c&H{base}&}}{t}")
            if b - a >= 0.02:                                                         # being said: colour and optional pop
                if p > 100:
                    ev.append(f"Dialogue: 2,{_ts(a)},{_ts(b)},Cap,,0,0,0,,{{{pos}\\c&H{st['active']}&\\fscx94\\fscy94"
                              f"\\t(0,90,\\fscx{p}\\fscy{p})\\t(90,200,\\fscx{p - 5}\\fscy{p - 5})}}{t}")
                else:
                    ev.append(f"Dialogue: 2,{_ts(a)},{_ts(b)},Cap,,0,0,0,,{{{pos}\\c&H{st['active']}&}}{t}")
            if g_end - b >= 0.02:                                                     # said
                if p > 100:
                    ev.append(f"Dialogue: 1,{_ts(b)},{_ts(g_end)},Cap,,0,0,0,,{{{pos}\\c&H{base}&\\fscx{p - 5}\\fscy{p - 5}"
                              f"\\t(0,90,\\fscx100\\fscy100)}}{t}")
                else:
                    ev.append(f"Dialogue: 1,{_ts(b)},{_ts(g_end)},Cap,,0,0,0,,{{{pos}\\c&H{base}&}}{t}")
    return head + "\n".join(ev) + "\n"


def _facecam_stack_chain(in_pad: str, out_pad: str, tag: str, cam_box: tuple, zoom_gameplay: float = 1.0,
                         cam_mode: str = "top", video_box=None) -> str:
    """Stack detected/manual facecam and clean gameplay (cam on top 38% or bottom 38%)."""
    cx, cy, cw, ch = cam_box
    top_h = int(round(H * 0.38 / 2)) * 2   # 730
    bot_h = H - top_h                      # 1190
    if isinstance(video_box, (list, tuple)) and len(video_box) == 4:
        vx, vy, vw, vh = [float(v) for v in video_box]
        gp_crop = f"crop=iw*{vw:.4f}:ih*{vh:.4f}:iw*{vx:.4f}:ih*{vy:.4f}"
    else:
        zg = max(1.0, float(zoom_gameplay or 1.0))
        if zg <= 1.01:
            gw = 0.5600
            if cx + cw * 0.5 < 0.5:
                gx = max(0.2200, min(1.0 - gw, round(cx + cw, 4)))
            else:
                gx = max(0.0, min(0.2200, round(cx - gw, 4)))
            gp_crop = f"crop=iw*{gw:.4f}:ih:iw*{gx:.4f}:0"
        else:
            gw = round(0.5600 / zg, 4)
            gh = round(1.0 / zg, 4)
            gy = round((1.0 - gh) * 0.5, 4)
            if cx + cw * 0.5 < 0.5:
                gx = max(round(cx + cw, 4), min(round(1.0 - gw, 4), round(0.5 - gw * 0.5, 4)))
            else:
                gx = max(0.0, min(round(cx - gw, 4), round(0.5 - gw * 0.5, 4)))
            gp_crop = f"crop=iw*{gw:.4f}:ih*{gh:.4f}:iw*{gx:.4f}:ih*{gy:.4f}"
    stack = f"[bot_{tag}][top_{tag}]vstack" if cam_mode == "bottom" else f"[top_{tag}][bot_{tag}]vstack"
    return (
        f"{in_pad}split=2[fc_t_{tag}][fc_b_{tag}];"
        f"[fc_t_{tag}]crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f},"
        f"scale={W}:{top_h}:force_original_aspect_ratio=increase,crop={W}:{top_h},setsar=1[top_{tag}];"
        f"[fc_b_{tag}]{gp_crop},"
        f"scale={W}:{bot_h}:force_original_aspect_ratio=increase,crop={W}:{bot_h},setsar=1[bot_{tag}];"
        f"{stack},{COLOR_PUNCH},setsar=1{out_pad};"
    )


def _facecam_corner_chain(base_layout: str, fg_h: int, cam_box: tuple, focus_x: float, src_w: int, src_h: int,
                          style_cfg: dict = None) -> str:
    """Full-frame gameplay base with floating corner PiP facecam (circle, rounded, or rect)."""
    sc = style_cfg or {}
    cx, cy, cw, ch = cam_box
    corner = str(sc.get("cam_corner") or "tr").lower()
    shape = str(sc.get("cam_shape") or "circle").lower()
    cam_size = max(0.18, min(0.42, float(sc.get("cam_size") or 0.28)))
    border_hex = str(sc.get("cam_border_color") or "#F59E0B").lstrip("#")
    cr, cg, cb = _rgb_tuple("#" + border_hex)
    pw = int(round(W * cam_size / 2)) * 2
    ph = pw if shape == "circle" else int(round(pw * 0.85 / 2)) * 2
    video_box = sc.get("video_box")

    fc = [f"[0:v]fps={config.OUT_FPS},split=2[bg_src][cam_src];"]
    if isinstance(video_box, (list, tuple)) and len(video_box) == 4:
        vx, vy, vw, vh = [float(v) for v in video_box]
        fc.append(f"[bg_src]crop=iw*{vw:.4f}:ih*{vh:.4f}:iw*{vx:.4f}:ih*{vy:.4f},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[base_bg];")
    elif base_layout == "crop":
        if abs(float(focus_x) - 0.5) > 0.02:
            fc.append("[bg_src]" + _filter_speaker_crop(focus_x, src_w, src_h) + "[base_bg];")
        else:
            fc.append(f"[bg_src]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[base_bg];")
    else:
        bfg_h = 1000 if base_layout == "zoom" else fg_h
        fc.append(
            f"[bg_src]split=2[ba][bb];"
            f"[ba]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,"
            f"scale={W}:{H},eq=brightness=-0.14:saturation=1.15[bbg];"
            f"[bb]scale={W}:{bfg_h}:force_original_aspect_ratio=increase,crop={W}:{bfg_h},{COLOR_PUNCH}[bfg];"
            f"[bbg][bfg]overlay=0:(H-h)/2,setsar=1[base_bg];"
        )

    cam_crop = f"[cam_src]crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f},"
    if shape == "circle":
        bw = 8
        r_out = pw // 2
        r_in = r_out - bw
        fc.append(
            f"{cam_crop}scale={pw}:{ph}:force_original_aspect_ratio=increase,crop={pw}:{ph},{COLOR_PUNCH},format=rgba,"
            f"geq=r='if(gt(hypot(X-{r_out},Y-{r_out}),{r_in}),{cr},r(X,Y))':"
            f"g='if(gt(hypot(X-{r_out},Y-{r_out}),{r_in}),{cg},g(X,Y))':"
            f"b='if(gt(hypot(X-{r_out},Y-{r_out}),{r_in}),{cb},b(X,Y))':"
            f"a='if(lte(hypot(X-{r_out},Y-{r_out}),{r_out}),255,0)'[pip];"
        )
    elif shape == "rounded":
        bw = 6
        rad = 26
        in_w, in_h = max(8, pw - 2 * bw), max(8, ph - 2 * bw)
        fc.append(
            f"{cam_crop}scale={in_w}:{in_h}:force_original_aspect_ratio=increase,crop={in_w}:{in_h},{COLOR_PUNCH},"
            f"pad={pw}:{ph}:{bw}:{bw}:color=0x{border_hex[:6]},format=rgba,"
            f"geq=r='r(X,Y)':g='g(X,Y)':b='b(X,Y)':"
            f"a='if(lt(X,{rad})*lt(Y,{rad})*gt(hypot({rad}-X,{rad}-Y),{rad})+"
            f"gt(X,W-{rad})*lt(Y,{rad})*gt(hypot(X-(W-{rad}),{rad}-Y),{rad})+"
            f"lt(X,{rad})*gt(Y,H-{rad})*gt(hypot({rad}-X,Y-(H-{rad})),{rad})+"
            f"gt(X,W-{rad})*gt(Y,H-{rad})*gt(hypot(X-(W-{rad}),Y-(H-{rad})),{rad}),0,255)'[pip];"
        )
    else:
        bw = 6
        in_w, in_h = max(8, pw - 2 * bw), max(8, ph - 2 * bw)
        fc.append(
            f"{cam_crop}scale={in_w}:{in_h}:force_original_aspect_ratio=increase,crop={in_w}:{in_h},{COLOR_PUNCH},"
            f"pad={pw}:{ph}:{bw}:{bw}:color=0x{border_hex[:6]},setsar=1[pip];"
        )

    pos_map = {
        "tr": "x=W-w-36:y=110",
        "tl": "x=36:y=110",
        "br": "x=W-w-36:y=H-h-240",
        "bl": "x=36:y=H-h-240",
    }
    ov_pos = pos_map.get(corner, pos_map["tr"])
    fc.append(f"[base_bg][pip]overlay={ov_pos}:format=auto,setsar=1[v0];")
    return "".join(fc)


def _filter_speaker_crop(focus_x: float = 0.5, src_w: int = 1920, src_h: int = 1080) -> str:
    """Comma-free 9:16 crop filter centered horizontally on normalized focus_x (0..1)."""
    sw = max(1, int(src_w or 1920))
    sh = max(1, int(src_h or 1080))
    crop_w_frac = min(1.0, (sh * (W / float(H))) / float(sw))
    if crop_w_frac >= 0.99:
        return f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1"
    fx = max(0.0, min(1.0, float(focus_x)))
    crop_x_frac = max(0.0, min(1.0 - crop_w_frac, fx - crop_w_frac * 0.5))
    return f"crop=iw*{crop_w_frac:.4f}:ih:iw*{crop_x_frac:.4f}:0,scale={W}:{H},{COLOR_PUNCH},setsar=1"


def _filter(layout, fg_h, facecam_box=None, focus_x: float = 0.5, src_w: int = 1920, src_h: int = 1080, style_cfg: dict = None):
    sc = style_cfg or {}
    cam_mode = str(sc.get("cam_mode") or "").lower()
    video_box = sc.get("video_box")
    if cam_mode == "corner":
        cam_box = resolve_facecam_box("facecam", facecam_box)
        if cam_box is not None:
            return _facecam_corner_chain(layout if layout in ("crop", "blur", "zoom") else "crop", fg_h, cam_box, focus_x, src_w, src_h, sc)
    if layout in FACECAM_LAYOUTS or cam_mode in ("top", "bottom"):
        cam_box = resolve_facecam_box(layout, facecam_box)
        if cam_box is not None:
            return f"[0:v]fps={config.OUT_FPS}[v_fps];" + _facecam_stack_chain(
                "[v_fps]", "[v0]", "main", cam_box, cam_mode=("bottom" if cam_mode == "bottom" else "top"), video_box=video_box
            )
        # Never crop a bogus corner when no PiP facecam exists; keep full wide frame + blurred fill
        layout = "blur"
    if isinstance(video_box, (list, tuple)) and len(video_box) == 4:
        vx, vy, vw, vh = [float(v) for v in video_box]
        return f"[0:v]fps={config.OUT_FPS},crop=iw*{vw:.4f}:ih*{vh:.4f}:iw*{vx:.4f}:ih*{vy:.4f},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[v0];"
    if layout == "crop":
        if abs(float(focus_x) - 0.5) > 0.02:
            return f"[0:v]fps={config.OUT_FPS}," + _filter_speaker_crop(focus_x, src_w, src_h) + "[v0];"
        return f"[0:v]fps={config.OUT_FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[v0];"
    return (f"[0:v]fps={config.OUT_FPS},split=2[a][b];"
            f"[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,"
            f"scale={W}:{H},eq=brightness=-0.14:saturation=1.15[bg];"
            f"[b]scale={W}:{fg_h}:force_original_aspect_ratio=increase,crop={W}:{fg_h},{COLOR_PUNCH}[fg];"
            f"[bg][fg]overlay=0:(H-h)/2,setsar=1[v0];")


def _multishot_filter(shots, fg_h, dur, src_w, src_h, facecam_box=None, layout="multishot", focus_x: float = 0.5):
    """FFmpeg filter graph to switch camera shots / framings dynamically across the clip."""
    dur = max(0.5, float(dur))
    cam_box = resolve_facecam_box(layout, facecam_box)
    clean = []
    if shots and isinstance(shots, list):
        for s in shots:
            if not isinstance(s, dict):
                continue
            st = max(0.0, min(dur, float(s.get("start", 0.0))))
            en = max(0.0, min(dur, float(s.get("end", dur))))
            typ = str(s.get("type", "wide")).lower()
            if typ not in ("wide", "close", "crop", "zoom", "split", "split_zoom"):
                typ = "wide"
            if en - st >= 0.4:
                clean.append({"start": st, "end": en, "type": typ})
    if not clean:
        count = max(2, min(8, int(round(dur / 4.0))))
        step = dur / count
        pats = ["split", "close", "zoom", "split", "crop", "wide"] if cam_box else ["wide", "zoom", "close", "crop", "wide"]
        for i in range(count):
            clean.append({"start": i * step, "end": min(dur, (i + 1) * step), "type": pats[i % len(pats)]})

    clean.sort(key=lambda s: s["start"])
    tiled = []
    cur = 0.0
    for s in clean:
        if s["start"] > cur + 0.1:
            tiled.append({"start": cur, "end": s["start"], "type": "wide"})
        tiled.append(s)
        cur = max(cur, s["end"])
    if cur < dur - 0.1:
        tiled.append({"start": cur, "end": dur, "type": "close" if tiled else "wide"})

    clean = [s for s in tiled if s["end"] - s["start"] >= 0.3][:6]
    if clean:
        clean[-1] = {**clean[-1], "end": dur}
    if not clean:
        return _filter("blur", fg_h, facecam_box=cam_box, focus_x=focus_x, src_w=src_w, src_h=src_h)

    if len(clean) == 1:
        st = clean[0]["type"]
        if st in ("split", "split_zoom") and cam_box is not None:
            return _filter("facecam", fg_h, facecam_box=cam_box, focus_x=focus_x, src_w=src_w, src_h=src_h)
        if st == "crop":
            return _filter("crop", fg_h, facecam_box=cam_box, focus_x=focus_x, src_w=src_w, src_h=src_h)
        if st == "zoom" or (st in ("split", "split_zoom") and cam_box is None):
            return _filter("zoom", 1000, facecam_box=cam_box, focus_x=focus_x, src_w=src_w, src_h=src_h)
        return _filter("blur", fg_h, facecam_box=cam_box, focus_x=focus_x, src_w=src_w, src_h=src_h)

    N = len(clean)
    fc = [f"[0:v]fps={config.OUT_FPS},split={N}" + "".join(f"[in{i}]" for i in range(N)) + ";"]
    is_vert = (src_h >= src_w) if (src_w and src_h) else False

    for i, s in enumerate(clean):
        t0, t1, stype = s["start"], s["end"], s["type"]
        trim = f"[in{i}]trim=start={t0:.2f}:end={t1:.2f},setpts=PTS-STARTPTS"
        if is_vert:
            if stype == "close":
                fc.append(f"{trim},scale={int(W*1.3/2)*2}:{int(H*1.3/2)*2}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[v{i}_p];")
            elif stype == "zoom":
                fc.append(f"{trim},scale={int(W*1.15/2)*2}:{int(H*1.15/2)*2}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[v{i}_p];")
            else:
                fc.append(f"{trim},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[v{i}_p];")
        else:
            eff_type = "zoom" if (stype in ("split", "split_zoom") and cam_box is None) else stype
            if eff_type == "crop":
                if abs(float(focus_x) - 0.5) > 0.02:
                    fc.append(f"{trim}," + _filter_speaker_crop(focus_x, src_w, src_h) + f"[v{i}_p];")
                else:
                    fc.append(f"{trim},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[v{i}_p];")
            elif eff_type == "close" and cam_box is not None:
                cx, cy, cw, ch = cam_box
                fc.append(f"{trim},crop=iw*{cw:.4f}:ih*{ch:.4f}:iw*{cx:.4f}:ih*{cy:.4f},"
                          f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},{COLOR_PUNCH},setsar=1[v{i}_p];")
            elif eff_type == "close":
                ch = min(H, int(round(fg_h * 1.36 / 2)) * 2)
                fc.append(f"{trim},split=2[cb{i}][cf{i}];"
                          f"[cb{i}]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,scale={W}:{H},eq=brightness=-0.14:saturation=1.15[cbg{i}];"
                          f"[cf{i}]scale={int(W*1.36/2)*2}:{ch}:force_original_aspect_ratio=increase,crop={W}:{ch},{COLOR_PUNCH}[cfg{i}];"
                          f"[cbg{i}][cfg{i}]overlay=0:(H-h)/2,setsar=1[v{i}_p];")
            elif eff_type == "zoom":
                fc.append(f"{trim},split=2[zb{i}][zf{i}];"
                          f"[zb{i}]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,scale={W}:{H},eq=brightness=-0.14:saturation=1.15[zbg{i}];"
                          f"[zf{i}]scale={W}:1000:force_original_aspect_ratio=increase,crop={W}:1000,{COLOR_PUNCH}[zfg{i}];"
                          f"[zbg{i}][zfg{i}]overlay=0:(H-h)/2,setsar=1[v{i}_p];")
            elif eff_type in ("split", "split_zoom"):
                zg = 1.22 if eff_type == "split_zoom" else 1.0
                fc.append(f"{trim}[tr_{i}];" + _facecam_stack_chain(f"[tr_{i}]", f"[v{i}_p]", f"s{i}", cam_box, zoom_gameplay=zg))
            else:  # wide / blur
                fc.append(f"{trim},split=2[wb{i}][wf{i}];"
                          f"[wb{i}]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,boxblur=6:2,scale={W}:{H},eq=brightness=-0.14:saturation=1.15[wbg{i}];"
                          f"[wf{i}]scale={W}:{fg_h}:force_original_aspect_ratio=increase,crop={W}:{fg_h},{COLOR_PUNCH}[wfg{i}];"
                          f"[wbg{i}][wfg{i}]overlay=0:(H-h)/2,setsar=1[v{i}_p];")

    concat_in = "".join(f"[v{i}_p]" for i in range(N))
    fc.append(f"{concat_in}concat=n={N}:v=1:a=0,setsar=1[v0];")
    return "".join(fc)


def _audio_filter_args(bgm_rel_name: str | None = None, bgm_vol: float = 0.18, trim_audio=None) -> tuple[list[str], str | None]:
    """Return extra ffmpeg input args and audio filter_complex graph (with sidechain ducking when BGM is attached)."""
    atrim = f"atrim=start={trim_audio[0]:.2f}:end={trim_audio[1]:.2f},asetpts=PTS-STARTPTS," if trim_audio else ""
    if not bgm_rel_name:
        if not atrim:
            return [], None
        return [], f"[0:a:0]{atrim}loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    vol = max(0.02, min(0.8, float(bgm_vol or 0.18)))
    af_complex = (
        f"[0:a:0]{atrim}aresample=48000,aformat=channel_layouts=stereo,asplit=2[main][sc];"
        f"[1:a:0]aresample=48000,aformat=channel_layouts=stereo,volume={vol:.2f}[bgm];"
        f"[bgm][sc]sidechaincompress=threshold=0.03:ratio=6:attack=15:release=250[bgm_ducked];"
        f"[main][bgm_ducked]amix=inputs=2:duration=first:dropout_transition=0,"
        f"loudnorm=I=-14:TP=-1.5:LRA=11[aout]"
    )
    return ["-stream_loop", "-1", "-i", bgm_rel_name], af_complex


def _comparison_split_filter(t_top: tuple[float, float], t_bot: tuple[float, float], dur: float) -> str:
    """Render two time ranges stacked vertically (50/50 1080x960 each) for A/B comparisons (e.g. GTA 5 vs GTA 6)."""
    half_h = H // 2
    s1 = max(0.0, float(t_top[0]))
    s2 = max(0.0, float(t_bot[0]))
    dur = max(0.5, float(dur))
    return (
        f"[0:v]fps={config.OUT_FPS},split=2[va][vb];"
        f"[va]trim=start={s1:.2f}:end={s1 + dur:.2f},setpts=PTS-STARTPTS,"
        f"scale={W}:{half_h}:force_original_aspect_ratio=increase,crop={W}:{half_h},setsar=1[top];"
        f"[vb]trim=start={s2:.2f}:end={s2 + dur:.2f},setpts=PTS-STARTPTS,"
        f"scale={W}:{half_h}:force_original_aspect_ratio=increase,crop={W}:{half_h},setsar=1[bot];"
        f"[top][bot]vstack,{COLOR_PUNCH},setsar=1[v0];"
    )


def _logo_overlay_filter(work: Path, overlay_cfg: dict | None, logo_idx: int) -> tuple[list[str], str, str]:
    """Prepare optional brand logo image inside work dir and return (extra_in_args, filter_chain, out_pad)."""
    cfg = overlay_cfg or {}
    raw_logo = cfg.get("logo_path")
    if not raw_logo:
        return [], "", "[v0]"
    lp = Path(str(raw_logo))
    if not lp.is_file():
        return [], "", "[v0]"
    ext = lp.suffix.lower() if lp.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp") else ".png"
    logo_rel = f"logo{ext}"
    shutil.copyfile(lp, work / logo_rel)

    scale = max(0.06, min(0.45, float(cfg.get("logo_scale") or 0.18)))
    opacity = max(0.15, min(1.0, float(cfg.get("logo_opacity") or 0.92)))
    lw = max(48, min(520, int(round(W * scale / 2)) * 2))
    pos_key = str(cfg.get("logo_pos") or "bottom-right").lower()
    pos_map = {
        "top-left": "x=36:y=90",
        "top-center": "x=(W-w)/2:y=90",
        "top-right": "x=W-w-36:y=90",
        "bottom-left": "x=36:y=H-h-220",
        "bottom-center": "x=(W-w)/2:y=H-h-220",
        "bottom-right": "x=W-w-36:y=H-h-220",
    }
    ov_pos = pos_map.get(pos_key, pos_map["bottom-right"])
    flt = (
        f"[{logo_idx}:v]scale={lw}:-2:flags=bicubic,format=rgba,colorchannelmixer=aa={opacity:.2f}[lg_s];"
        f"[v0][lg_s]overlay={ov_pos}:format=auto,setsar=1[v_lg];"
    )
    return ["-i", logo_rel], flt, "[v_lg]"


_qsv_ok = None
RENDER_SECONDS = 600      # one clip's video encode; far beyond normal, so a frozen encoder is stopped, not waited on


def render_clip(src: Path, out_dir: Path, name: str, clip: dict, words: list, src_w: int, src_h: int,
                style_cfg: dict = None, overlay_cfg: dict = None) -> dict:
    """Writes <name>.mp4, <name>.jpg and <name>.ass into out_dir. Returns file names."""
    out_dir.mkdir(parents=True, exist_ok=True)
    start, end = float(clip["start"]), float(clip["end"])
    style_cfg = style_cfg if isinstance(style_cfg, dict) else (clip.get("style_cfg") if isinstance(clip.get("style_cfg"), dict) else None)
    overlay_cfg = overlay_cfg if isinstance(overlay_cfg, dict) else (clip.get("overlay_cfg") if isinstance(clip.get("overlay_cfg"), dict) else None)
    req_layout = (style_cfg or {}).get("layout") or clip.get("layout", "blur")
    cam_mode = str((style_cfg or {}).get("cam_mode") or "off").lower()
    cam_source = str((style_cfg or {}).get("cam_source") or "auto").lower()
    shots = clip.get("shots") or []

    comp_range = None
    if clip.get("compare_start") is not None and clip.get("compare_end") is not None:
        cs, ce = float(clip["compare_start"]), float(clip["compare_end"])
        comp_dur = max(0.5, min(end - start, ce - cs))
        comp_range = ((start, start + comp_dur), (cs, cs + comp_dur), comp_dur)
        end = start + comp_dur

    framing = {"mode": "wide", "facecam_box": None, "focus_x": 0.5, "face_count": 0}
    manual_box = (style_cfg or {}).get("cam_box")
    explicit_box = resolve_facecam_box(req_layout, manual_box or clip.get("facecam_box"))
    if (manual_box or clip.get("facecam_box")) and explicit_box is not None and (cam_source == "manual" or not (cam_mode in ("top", "bottom", "corner"))):
        framing = {"mode": "facecam", "facecam_box": explicit_box, "focus_x": 0.5, "face_count": 1}
    elif not comp_range and (req_layout in ("facecam", "multishot") or cam_mode in ("top", "bottom", "corner")):
        framing = analyze_clip_framing(src, start, end)
        if framing.get("facecam_box") is not None:
            clip["facecam_box"] = list(framing["facecam_box"])

    effective_layout = req_layout
    if comp_range:
        effective_layout = "comparison"
    elif cam_mode == "corner":
        if (framing.get("facecam_box") or explicit_box) is not None:
            effective_layout = req_layout if req_layout in ("crop", "blur", "zoom") else "crop"
        elif framing["mode"] == "speaker_crop":
            effective_layout = "crop"
    elif req_layout == "facecam" or cam_mode in ("top", "bottom"):
        if (framing.get("facecam_box") or explicit_box) is not None:
            effective_layout = "facecam"
        elif framing["mode"] == "speaker_crop":
            effective_layout = "crop"
        else:
            effective_layout = "blur"

    if effective_layout == "comparison":
        fg_h, hook_y, cap_y = H, 960, 1520
    else:
        _, fg_h, hook_y, cap_y = geometry(src_w, src_h, effective_layout, cam_mode=(cam_mode if effective_layout == "facecam" or cam_mode == "corner" else ""))

    ass = build_ass(
        words, start, end, clip.get("hook", ""), clip.get("style", "bounce"),
        clip.get("highlight_words", []), hook_y, cap_y,
        top_label=str(clip.get("top_label") or ""),
        bottom_label=str(clip.get("bottom_label") or ""),
        style_cfg=style_cfg,
        overlay_cfg=overlay_cfg,
    )
    bgm_path = None
    if flags.is_on("PEAKCUT_ASSETS") and clip.get("bgm_path"):
        cand = Path(str(clip["bgm_path"]))
        if cand.is_file():
            bgm_path = cand
    bgm_vol = float(clip.get("bgm_vol") or 0.18)

    work = Path(tempfile.mkdtemp(prefix="pk"))
    try:
        res = _render_in(
            work, src, out_dir, name, start, end, effective_layout, fg_h, ass,
            shots=shots, src_w=src_w, src_h=src_h,
            facecam_box=framing.get("facecam_box") or explicit_box,
            focus_x=framing.get("focus_x", 0.5),
            req_layout=req_layout, framing_mode=framing["mode"],
            bgm_path=bgm_path, bgm_vol=bgm_vol, comp_range=comp_range,
            style_cfg=style_cfg, overlay_cfg=overlay_cfg,
        )
        return res
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _render_in(work: Path, src: Path, out_dir: Path, name: str, start, end, layout, fg_h, ass: str,
               shots: list = None, src_w: int = 0, src_h: int = 0, facecam_box=None,
               focus_x: float = 0.5, req_layout: str = "", framing_mode: str = "",
               bgm_path: Path = None, bgm_vol: float = 0.18, comp_range=None,
               style_cfg: dict = None, overlay_cfg: dict = None) -> dict:
    global _qsv_ok
    (work / f"{name}.ass").write_text(ass, encoding="utf-8")
    (work / "f").mkdir()
    for f in config.FONTS_DIR.glob("*.ttf"):
        shutil.copyfile(f, work / "f" / f.name)

    bgm_rel = None
    if bgm_path and Path(bgm_path).is_file():
        bgm_rel = f"bgm{Path(bgm_path).suffix or '.mp3'}"
        shutil.copyfile(bgm_path, work / bgm_rel)

    logo_idx = 2 if bgm_rel else 1
    logo_in, logo_flt, v_pad = _logo_overlay_filter(work, overlay_cfg, logo_idx)

    if comp_range:
        t_top, t_bot, dur = comp_range
        fc = _comparison_split_filter(t_top, t_bot, dur) + logo_flt + f"{v_pad}ass={name}.ass:fontsdir=f[v]"
        extra_in, af_complex = _audio_filter_args(bgm_rel, bgm_vol=bgm_vol, trim_audio=(t_top[0], t_top[0] + dur))
        in_args = ["-i", str(src)] + extra_in + logo_in
    else:
        dur = end - start
        if layout == "multishot":
            rel_shots = []
            for s in (shots or []):
                if isinstance(s, dict):
                    rel_shots.append({"start": float(s.get("start", start)) - start,
                                      "end": float(s.get("end", end)) - start,
                                      "type": s.get("type", "wide")})
            fc = _multishot_filter(rel_shots, fg_h, dur, src_w, src_h, facecam_box=facecam_box, layout=layout, focus_x=focus_x) + logo_flt + f"{v_pad}ass={name}.ass:fontsdir=f[v]"
        else:
            fc = _filter(layout, fg_h, facecam_box=facecam_box, focus_x=focus_x, src_w=src_w or 1920, src_h=src_h or 1080, style_cfg=style_cfg) + logo_flt + f"{v_pad}ass={name}.ass:fontsdir=f[v]"
        extra_in, af_complex = _audio_filter_args(bgm_rel, bgm_vol=bgm_vol)
        in_args = ["-ss", f"{start:.2f}", "-t", f"{dur:.2f}", "-i", str(src)] + extra_in + logo_in

    if af_complex:
        fc = fc + ";" + af_complex
        audio_map = ["-map", "[aout]"]
    else:
        audio_map = ["-map", "0:a:0", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11"]

    base = (
        ["ffmpeg", "-y", "-v", "error"]
        + in_args
        + ["-filter_complex", fc, "-map", "[v]"]
        + audio_map
        + ["-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", "-pix_fmt"]
    )
    encoders = []
    if _qsv_ok is not False:
        encoders.append(("qsv", ["nv12", "-c:v", "h264_qsv", "-global_quality", "23", "-preset", "fast"]))
    encoders.append(("x264", ["yuv420p", "-c:v", "libx264", "-crf", "21", "-preset", "veryfast"]))
    err = None
    for label, enc in encoders:
        p = subprocess.run(base + enc + [f"{name}.mp4"], cwd=work, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", creationflags=NO_WINDOW, timeout=RENDER_SECONDS)
        if p.returncode == 0:
            if label == "qsv":
                _qsv_ok = True
            break
        err = p.stderr[-1200:]
        if label == "qsv":
            _qsv_ok = False
    else:
        raise RuntimeError(f"Render failed: {err}")
    cover_t = min(1.2, dur / 2)
    run(["ffmpeg", "-y", "-v", "error", "-ss", f"{cover_t:.2f}", "-i", f"{name}.mp4", "-frames:v", "1",
         "-q:v", "3", f"{name}.jpg"], cwd=work)
    for ext in ("mp4", "jpg", "ass"):
        shutil.move(str(work / f"{name}.{ext}"), str(out_dir / f"{name}.{ext}"))
    out = {"file": f"{name}.mp4", "cover": f"{name}.jpg", "layout": req_layout or layout}
    if framing_mode:
        out["framing"] = framing_mode
    return out
