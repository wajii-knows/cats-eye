"""All settings come from environment variables (or a .env file next to the project), so the same code runs
on a laptop and on a server. Nothing here is specific to one machine."""
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv():
    f = ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


def env(name: str, default=None):
    """Read a setting from the environment, supporting both CATSEYE_* and legacy PEAKCUT_* names."""
    val = os.environ.get(name)
    if val is not None:
        return val
    if name.startswith("CATSEYE_"):
        return os.environ.get("PEAKCUT_" + name[8:], default)
    if name.startswith("PEAKCUT_"):
        return os.environ.get("CATSEYE_" + name[8:], default)
    return default


_kept: dict = {}


def _keep(key, make, seconds=60):
    """Settings read from files (keys, the Google client) are looked at once a minute, not on every request."""
    import time
    got = _kept.get(key)
    if not got or time.time() - got[0] > seconds:
        got = _kept[key] = (time.time(), make())
    return got[1]


def _secret(var: str, file_var: str, pattern: str = r"\S{16,}") -> str:
    """A secret given directly (VAR) or as a path to a file holding it (VAR_FILE)."""
    return _keep(("secret", var, file_var), lambda: _read_secret(var, file_var, pattern))


def _read_secret(var: str, file_var: str, pattern: str) -> str:
    if env(var):
        return env(var).strip()
    path = env(file_var)
    if path and Path(path).exists():
        text = Path(path).read_text(encoding="utf-8", errors="ignore")
        m = re.search(pattern, text)
        return m.group(0) if m else text.strip().strip('"')
    return ""


# ---------------------------------------------------------------- where things live
# Everything Cat's Eye keeps is in one folder. Which one: CATSEYE_DATA in .env if it is set; otherwise the folder the
# owner chose in Settings, Storage (kept in storage.json); otherwise "data" inside Cat's Eye's own folder.
STORAGE_FILE = Path(env("CATSEYE_STORAGE_FILE") or ROOT / "storage.json")


def _move_folder(old: Path, new: Path) -> bool:
    """Move everything from the old folder into the new one. Done at start, before anything is open. True when
    nothing is left behind; anything that could not be moved stays where it was and is tried again next start."""
    import shutil
    if not old.is_dir() or old.resolve() == new.resolve():
        return True
    items = list(old.iterdir())
    if items:
        print(f"\n  Moving Cat's Eye's folder to {new} ({len(items)} things). This is done once and can take a while...", flush=True)
    done = True
    for item in items:
        target = new / item.name
        try:
            if target.exists() and item.is_dir():
                for sub in item.iterdir():           # the folder is already there (made empty, or half moved): fill it
                    if not (target / sub.name).exists():
                        shutil.move(str(sub), str(target / sub.name))
                if not any(item.iterdir()):
                    item.rmdir()
                else:
                    done = False
            elif not target.exists():
                shutil.move(str(item), str(target))
            else:
                done = False
        except OSError as e:
            print(f"  Could not move {item.name}: {e}", flush=True)
            done = False
    if done:
        try:
            old.rmdir()
        except OSError:
            pass
        print("  Moved.\n", flush=True)
    return done


def _data_folder():
    if env("CATSEYE_DATA"):
        return Path(env("CATSEYE_DATA")), "env"
    try:
        chosen = json.loads(STORAGE_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        chosen = {}
    if not chosen.get("path"):
        return ROOT / "data", "default"
    new = Path(chosen["path"])
    try:
        new.mkdir(parents=True, exist_ok=True)
    except OSError:
        raise SystemExit(f"\n  Cat's Eye's folder is set to {new}, and that can't be reached right now.\n"
                         f"  Connect that drive and start Cat's Eye again, or delete {STORAGE_FILE} to go back to the\n"
                         f"  folder inside Cat's Eye (your videos and clips stay where they are).\n")
    if chosen.get("move_from"):
        if _move_folder(Path(chosen["move_from"]), new):
            STORAGE_FILE.write_text(json.dumps({"path": str(new)}, indent=1), encoding="utf-8")
    return new, "chosen"


DATA_DIR, DATA_FROM = _data_folder()
COLAB_MODE = env("CATSEYE_COLAB", "0").lower() in ("1", "true", "yes", "on")
WORK_DIR = Path(env("CATSEYE_WORK_DIR") or (Path("/content/cats_eye_work") if COLAB_MODE and Path("/content").exists() else DATA_DIR))
DURABLE_DIR = Path(env("CATSEYE_DURABLE_DIR") or (Path("/content/drive/MyDrive/CatsEye") if COLAB_MODE and Path("/content/drive").exists() else DATA_DIR))

if COLAB_MODE:
    DATA_DIR = WORK_DIR

OWNER_PASSWORD = env("CATSEYE_OWNER_PASSWORD", "")
DRIVE_MIN_FREE_GB = float(env("CATSEYE_DRIVE_MIN_FREE_GB", "3.0"))
DB_CHECKPOINT_INTERVAL_SEC = float(env("CATSEYE_DB_CHECKPOINT_INTERVAL_SEC", "30.0"))

USERS_DIR = DATA_DIR / "users"          # users/<user id>/{creators,jobs,accounts}
MODELS_DIR = Path(env("CATSEYE_MODELS") or DATA_DIR / "models")
TMP_DIR = DATA_DIR / "tmp"
FONTS_DIR = DATA_DIR / "fonts"          # caption fonts, copied from studio/fonts so every server renders the same
# YouTube already has a word-by-word transcript of most videos. With this on, that is what the AI reads to find the
# clips (seconds instead of transcribing hours), and our own model is run only on the clips themselves.
YT_TRANSCRIPT = env("CATSEYE_YT_TRANSCRIPT", "1") != "0"
# the compact model for processors; a machine with a graphics card sets CATSEYE_ASR_MODEL to the full-precision one
ASR_MODEL_NAME = env("CATSEYE_ASR_MODEL", "sherpa-onnx-nemo-parakeet-tdt-0.6b-v2-int8")
ASR_MODEL_DIR = MODELS_DIR / ASR_MODEL_NAME
_DB_FILE = DATA_DIR / ("peakcut.db" if (DATA_DIR / "peakcut.db").exists() and not (DATA_DIR / "catseye.db").exists() else "catseye.db")
DATABASE_URL = env("DATABASE_URL") or f"sqlite:///{_DB_FILE.as_posix()}"

for d in (USERS_DIR, MODELS_DIR, TMP_DIR, FONTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def user_dir(uid: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_]{6,40}", uid or ""):
        raise ValueError("bad user id")
    return USERS_DIR / uid


# ---------------------------------------------------------------- the site
HOST = env("CATSEYE_HOST", "127.0.0.1")
PORT = int(env("CATSEYE_PORT") or "8765")
PUBLIC_URL = (env("CATSEYE_PUBLIC_URL") or f"http://127.0.0.1:{PORT}").rstrip("/")   # e.g. https://cats-eye.example.com
HTTPS = PUBLIC_URL.startswith("https://")
SESSION_DAYS = int(env("CATSEYE_SESSION_DAYS", "30"))
# Accounts are off by default: Cat's Eye opens straight into the dashboard, with no sign-in, which is right for your own
# computer. On a server that other people can reach, set CATSEYE_ACCOUNTS=1: everyone then signs up
# and signs in, and each person only sees their own videos.
ACCOUNTS = env("CATSEYE_ACCOUNTS", "0") == "1"
# The two buttons along the top of the dashboard: the project's code, and where to follow its maker (feedback goes
# there too). Set either to an empty value to hide that button, or point them at your own pages in a fork.
REPO_URL = env("CATSEYE_REPO_URL", "https://github.com/wajii-knows/cats-eye").strip()
FOLLOW_URL = env("CATSEYE_FOLLOW_URL", "").strip()

# ---------------------------------------------------------------- limits (per user, and for the whole server)
# Your own Cat's Eye has no limits unless you set them: 0 (the default) means "none" for every limit below. The
# machine still protects itself: new work waits while the processor, memory or disk are nearly full (load.py).
_NONE = 10 ** 7                      # what "no limit" becomes: far beyond anything real, and still a plain number


def _limit(name: str, default: str = "0"):
    v = float(env(name) or default)
    return _NONE if v <= 0 else v


MAX_UPLOAD_MB = int(_limit("CATSEYE_MAX_UPLOAD_MB"))              # the largest video file someone may upload
# A big file is sent in pieces of this size and joined here, because web servers and CDNs in front of the app
# refuse very large single requests (Cloudflare stops at 100 MB).
UPLOAD_PART_MB = max(5, int(env("CATSEYE_UPLOAD_PART_MB", "40")))
# The most videos that may ever run at once. How many actually run is decided by how busy the machine is (load.py).
JOB_WORKERS = int(env("CATSEYE_JOB_WORKERS") or max(2, os.cpu_count() or 4))
MAX_ACTIVE_JOBS_PER_USER = int(_limit("CATSEYE_MAX_JOBS_PER_USER", "5"))    # videos sent and worked on at once
MAX_LIVE_TOTAL = int(env("CATSEYE_MAX_LIVE") or max(4, 2 * (os.cpu_count() or 4)))   # ceiling; real load decides below it
MAX_LIVE_PER_USER = int(_limit("CATSEYE_MAX_LIVE_PER_USER"))     # streams one person records at once
MAX_VIDEO_HOURS = _limit("CATSEYE_MAX_VIDEO_HOURS")              # longest video (or chosen part of one) that is processed
MAX_LIVE_HOURS = _limit("CATSEYE_MAX_LIVE_HOURS")                # a recording stops by itself after this long
MAX_USER_GB = _limit("CATSEYE_MAX_USER_GB")                      # disk space one account may fill
MAX_CREATORS = int(_limit("CATSEYE_MAX_CREATORS"))               # creators one account may add
ALLOWED_SITES = tuple(s.strip().lower() for s in env(
    "CATSEYE_ALLOWED_SITES", "youtube.com,youtu.be,twitch.tv,kick.com").split(",") if s.strip())

# ---------------------------------------------------------------- AI (bring your own key: see studio/ai.py)
# These are the starting values. Whatever is saved from the dashboard (Settings, AI) is used instead.
AI_PROVIDER = env("CATSEYE_AI_PROVIDER", "gemini").strip().lower()            # gemini, openai, xai, groq, openrouter, anthropic, ollama, custom
AI_MODELS = [m.strip() for m in env("CATSEYE_AI_MODELS", "").split(",") if m.strip()]   # tried in this order
AI_BASE_URL = env("CATSEYE_AI_BASE_URL", "").rstrip("/")                      # only for "custom", or to override a provider's address


def ai_key() -> str:
    return _secret("CATSEYE_AI_KEY", "CATSEYE_AI_KEY_FILE", r"\S{8,}")


def ai_ready() -> bool:
    from . import ai
    return ai.ready()


# ---------------------------------------------------------------- account emails (see mailer.py)
SMTP_HOST = env("CATSEYE_SMTP_HOST", "")
SMTP_PORT = int(env("CATSEYE_SMTP_PORT", "587"))
SMTP_USER = env("CATSEYE_SMTP_USER", "")
MAIL_FROM = env("CATSEYE_MAIL_FROM", "")
CONTACT_EMAIL = env("CATSEYE_CONTACT_EMAIL", "")
LEGAL_NAME = env("CATSEYE_LEGAL_NAME", "")            # the business that runs Cat's Eye, for the legal pages
LEGAL_COUNTRY = env("CATSEYE_LEGAL_COUNTRY", "")      # whose law applies, for the terms
# Set to 1 on a public site with email set up: password sign-ups must then confirm their address before clipping.
VERIFY_EMAIL = env("CATSEYE_VERIFY_EMAIL", "0") == "1"


def smtp_password() -> str:
    return _secret("CATSEYE_SMTP_PASSWORD", "CATSEYE_SMTP_PASSWORD_FILE", r"\S{4,}")


# ---------------------------------------------------------------- Google (sign in with Google, and connecting YouTube)
def google_client() -> tuple:
    """(client id, client secret). Either GOOGLE_CLIENT_ID/SECRET, or GOOGLE_CLIENT_FILE = the JSON Google lets you download."""
    return _keep("google", _read_google_client)


def _read_google_client() -> tuple:
    if env("GOOGLE_CLIENT_ID") and env("GOOGLE_CLIENT_SECRET"):
        return env("GOOGLE_CLIENT_ID").strip(), env("GOOGLE_CLIENT_SECRET").strip()
    path = env("GOOGLE_CLIENT_FILE")
    if path and Path(path).exists():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            web = data.get("web") or data.get("installed") or {}
            return web.get("client_id", ""), web.get("client_secret", "")
        except ValueError:
            pass
    return "", ""


# ---------------------------------------------------------------- video
MAX_SOURCE_HEIGHT = 1080
OUT_W, OUT_H, OUT_FPS = 1080, 1920, 30

# ---------------------------------------------------------------- visual understanding (CATSEYE_SNAPSHOTS)
SCENE_THRESHOLD = float(env("CATSEYE_SCENE_THRESHOLD", "0.30"))
SCENE_CHUNK_SEC = float(env("CATSEYE_SCENE_CHUNK_SEC", "600.0"))
SCENE_CHUNK_OVERLAP_SEC = float(env("CATSEYE_SCENE_CHUNK_OVERLAP_SEC", "2.0"))
SCENE_MIN_DURATION_SEC = float(env("CATSEYE_SCENE_MIN_DURATION_SEC", "0.6"))
SCENE_MAX_DURATION_SEC = float(env("CATSEYE_SCENE_MAX_DURATION_SEC", "60.0"))

SNAPSHOT_MAX_COUNT = int(env("CATSEYE_SNAPSHOT_MAX_COUNT", "3000"))
SNAPSHOT_INTERVAL_SEC = float(env("CATSEYE_SNAPSHOT_INTERVAL_SEC", "10.0"))
SNAPSHOT_CLIP_INTERVAL_SEC = float(env("CATSEYE_SNAPSHOT_CLIP_INTERVAL_SEC", "3.0"))
SNAPSHOT_BATCH_SIZE = int(env("CATSEYE_SNAPSHOT_BATCH_SIZE", "64"))
SNAPSHOT_DHASH_THRESHOLD = int(env("CATSEYE_SNAPSHOT_DHASH_THRESHOLD", "4"))
SNAPSHOT_DISK_BUDGET_MB = float(env("CATSEYE_SNAPSHOT_DISK_BUDGET_MB", "250.0"))
SNAPSHOT_LOCAL_CACHE_MAX_MB = float(env("CATSEYE_SNAPSHOT_LOCAL_CACHE_MAX_MB", "512.0"))
SNAPSHOT_AI_MAX_REQUESTS = int(env("CATSEYE_SNAPSHOT_AI_MAX_REQUESTS", "40"))
