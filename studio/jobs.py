"""Job pipeline: get video -> audio -> transcript -> AI picks -> rendered clips. One heavy task at a time."""
import collections
import json
import os
import math
import queue
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

from . import brain, campaigns, config, creators, ctx, flags, load, media, render, roman, safe, styles, timeutil, transcribe, usage

class _FairQueue:
    """Whose video is next. Each person has their own line and the lines take turns, so someone who adds ten
    videos does not make everyone else wait behind all ten. Small tasks (re-making one clip) go first."""

    def __init__(self):
        self.cv = threading.Condition()
        self.quick = collections.deque()
        self.lines = {}                       # user -> their waiting videos, oldest first
        self.turn = collections.deque()       # users with something waiting, in the order they will be served
        self.epoch = 0                        # goes up whenever the line moves
        self._pos = (0.0, {})
        self.running = 0                      # videos being worked on right now
        self.last_start = 0.0
        self.held = False                     # videos are waiting only because the machine is near full

    def _room(self) -> bool:
        """May one more video start? One always may. More only while the machine has room, and a few seconds
        after the last one started, so its weight is already showing in the measurements."""
        if self.running == 0:
            return True
        return self.running < config.JOB_WORKERS and time.time() - self.last_start > 6 and not load.busy()

    def done(self):
        with self.cv:
            self.running = max(0, self.running - 1)
            self.cv.notify_all()

    def put(self, item, user=None):
        with self.cv:
            if user is None:
                self.quick.append(item)
            else:
                if user not in self.lines:
                    self.lines[user] = collections.deque()
                    self.turn.append(user)
                self.lines[user].append(item)
            self.epoch += 1
            self.cv.notify()

    def remove(self, jid: str, include_clips: bool = False) -> bool:
        """Remove queued entries for jid before a worker pops them."""
        with self.cv:
            removed = False
            for u in list(self.lines):
                kept = collections.deque(
                    it for it in self.lines[u] if not (len(it) >= 2 and it[0] == "job" and it[1] == jid)
                )
                if len(kept) != len(self.lines[u]):
                    removed = True
                    if kept:
                        self.lines[u] = kept
                    else:
                        del self.lines[u]
                        self.turn = collections.deque(x for x in self.turn if x != u)
            if include_clips and self.quick:
                kept_q = collections.deque(
                    it for it in self.quick if not (isinstance(it, tuple) and len(it) >= 2 and it[0] == "clip" and it[1] == jid)
                )
                if len(kept_q) != len(self.quick):
                    removed = True
                    self.quick = kept_q
            if removed:
                self.epoch += 1
                self._pos = (0.0, {})
            return removed

    def get(self, quick_only=False):
        with self.cv:
            while True:
                if self.quick:
                    self.epoch += 1
                    return self.quick.popleft()
                if not quick_only and self.turn:
                    if self._room():
                        break
                    if not self.held:
                        self.held = True
                        self.epoch += 1
                elif self.held:
                    self.held = False
                    self.epoch += 1
                self.cv.wait(1.0)             # looked at again every second: the line moves the moment there is room
            self.epoch += 1
            self.held = False
            self.running += 1
            self.last_start = time.time()
            user = self.turn.popleft()
            item = self.lines[user].popleft()
            if self.lines[user]:
                self.turn.append(user)
            else:
                del self.lines[user]
            return item

    def ahead(self) -> dict:
        """job id -> how many videos will start before it. Worked out at most once a second."""
        with self.cv:
            if time.time() - self._pos[0] < 1:
                return self._pos[1]
            out, lines, order, n = {}, {u: list(q) for u, q in self.lines.items()}, list(self.turn), 0
            depth = 0
            while order:
                nxt = []
                for u in order:
                    if depth < len(lines[u]):
                        out[lines[u][depth][1]] = n
                        n += 1
                        if depth + 1 < len(lines[u]):
                            nxt.append(u)
                order, depth = nxt, depth + 1
            self._pos = (time.time(), out)
            return out


_q = _FairQueue()
_live_q: "queue.Queue" = queue.Queue()   # live clips never wait behind a long video
_jobs: dict = {}
_by_user: dict = {}                       # user -> {job id: job}: listing one person's videos never scans everyone's
_lock = threading.RLock()
on_clip_ready: list = []   # callbacks (job, clip), run once when a clip first finishes

DEFAULTS = {"max_clips": 6, "min_len": 15, "max_len": 35, "style": "bounce", "style_id": "", "language": "auto",
            "campaign_id": "", "layout": "blur", "quality": 720, "range_start": None, "range_end": None}


LIMITS = {"max_clips": (1, 20), "min_len": (5, 120), "max_len": (10, 180), "quality": (360, 1080)}


def clean_options(options) -> dict:
    """Only known settings, each inside its allowed range. Raises ValueError on nonsense."""
    out = {}
    for k, v in (options if isinstance(options, dict) else {}).items():
        if k not in DEFAULTS or v in ("", None):
            continue
        if k in LIMITS:
            lo, hi = LIMITS[k]
            v = max(lo, min(hi, int(float(v))))
        elif k == "style":
            v = v if v in render.STYLES else DEFAULTS["style"]
        elif k == "layout":
            v = v if v in render.LAYOUTS else DEFAULTS["layout"]
        elif k == "language":
            lang = str(v).strip().lower()
            v = lang if lang in brain.CAPTION_LANGUAGES else "auto"
        elif k in ("style_id", "campaign_id"):
            v = str(v).strip()[:60]
        else:                                    # range_start, range_end: seconds into the video
            v = float(v)
            if not math.isfinite(v) or v < 0:
                raise ValueError("That part of the video isn't valid.")
        out[k] = v
    if out.get("range_end") is not None and out["range_end"] <= out.get("range_start", 0):
        raise ValueError("The end of the chosen part must be after its start.")
    return out


def job_dir(jid) -> Path:
    return Path(_jobs[jid]["dir"])


HIDDEN = ("dir", "user", "source_path", "recover")


def public(job) -> dict:
    """What the browser may see: no server paths, no owner id."""
    out = {k: v for k, v in job.items() if k not in HIDDEN}
    out["source"] = {k: v for k, v in job["source"].items() if k != "path"}
    out["clips"] = [{k: v for k, v in c.items() if k not in ("src", "fixed_words", "fixed_for")} for c in job["clips"]]
    if isinstance(job.get("visuals"), dict):
        vis = dict(job["visuals"])
        out["visuals"] = {k: v for k, v in vis.items() if not k.endswith("_path")}
    ai = job.get("ai") or {}
    out["ai"] = {"tokens": ai.get("tokens", 0), "note": ai.get("note", ""), "used": bool(ai.get("model"))}   # never the model, never raw errors
    if job.get("status") == "queued":
        n = _q.ahead().get(job["id"])
        if n:
            out["stage"] = (f"High demand right now: {n} video{'s' if n != 1 else ''} ahead of yours" if _q.held else
                            f"Waiting in line: {n} video{'s' if n != 1 else ''} ahead of yours")
        elif n == 0 and _q.held:
            out["stage"] = "High demand right now: yours is next"
    return out


def _durable_rel(path: Path):
    """Relative POSIX path under config.DATA_DIR for Colab durable sync, or None if outside DATA_DIR."""
    try:
        return Path(path).resolve().relative_to(config.DATA_DIR.resolve()).as_posix()
    except ValueError:
        return None


def save(job):
    ctx.bump(job.get("user"))
    rel_p = None
    job_file = None
    with _lock:
        jid = job.get("id")
        if jid not in _jobs:
            return
        d = Path(job["dir"])
        if not d.is_dir():
            return
        for _ in range(5):
            try:
                text = json.dumps(job, indent=1)
                break
            except RuntimeError:  # changed mid-dump by another thread
                time.sleep(0.05)
        else:
            return
        tmp = d / "job.json.tmp"
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(d / "job.json")
        if config.COLAB_MODE and job.get("id") in _jobs and (d / "job.json").is_file():
            job_file = d / "job.json"
            rel_p = _durable_rel(job_file) or f"users/{job.get('user', 'default')}/jobs/{jid}/job.json"
    if job_file is not None and rel_p:
        try:
            from studio.storage.colab import get_colab_manager
            mgr = get_colab_manager(create=False)
            if mgr and job_file.is_file():
                mgr.db_checkpoint_mgr.mark_dirty()
                mgr.uploader.enqueue_file(job_file, rel_p)
        except Exception:
            pass


def _set(job, **kw):
    with _lock:
        jid = job.get("id")
        if jid not in _jobs:
            return
        if job.get("status") == "failed" and job.get("error") == "Cancelled by user" and kw.get("status") in ("running", "done", None):
            if "status" in kw or "stage" in kw:
                return
        if (jid in _paused_ids or job.get("status") == "paused") and kw.get("status") in ("running", "done", None):
            if any(k in kw for k in ("status", "stage", "progress")):
                return
        job.update(kw)
    save(job)


def _remap(path, folder: Path):
    """Paths saved before data moved into per-user folders (or on another machine): find the file by name."""
    if path and not Path(path).exists():
        cand = folder / Path(str(path).replace("\\", "/")).name
        if cand.exists():
            return str(cand)
    return path


def _load_file(f: Path, uid: str):
    try:
        job = json.loads(f.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return
    job.update(dir=str(f.parent), user=uid)
    job.setdefault("kind", "video")
    job.setdefault("creator", None)
    if job.get("source_path"):
        job["source_path"] = _remap(job["source_path"], f.parent)
    if job.get("source", {}).get("path"):
        job["source"]["path"] = _remap(job["source"]["path"], f.parent)
    if job.get("status") in ("queued", "running") and job.get("kind") != "live":
        # Picked up again as soon as the server is back (jobs.start), from the last finished part of the transcript.
        job.update(status="queued", stage="Picking up where it stopped", error=None, resume=True)
    if job.get("status") == "live":
        job.update(status="done", stage="Recording paused by a server update", was_live=True)
    buffered = job.get("kind") == "live" and any((f.parent / "buffer").glob("*.ts"))
    for c in job.get("clips", []):
        if c.get("src"):
            c["src"] = _remap(c["src"], f.parent / "clips")
        if c.get("status") in ("rendering", "queued"):
            if buffered and not c.get("src"):
                c["status"] = "queued"  # the stream is still on disk: live.recover() finishes these
                job["recover"] = True
            elif job.get("resume"):
                c["status"] = "queued"  # the video is being picked up again: this clip is made then
            elif job.get("kind") != "live" and (f.parent / "words.json").is_file():
                c["status"] = "queued"  # a single clip being re-made: jobs.start() makes it again
                job.setdefault("remake", []).append(c["id"])
            else:
                c.update(status="error", error="Interrupted by a restart. Open it and press Save and re-make.")
    _jobs[job["id"]] = job
    _by_user.setdefault(uid, {})[job["id"]] = job


def load_user(uid: str):
    d = config.USERS_DIR / uid
    for f in list((d / "jobs").glob("*/job.json")) + list((d / "creators").glob("*/*/*/job.json")):
        _load_file(f, uid)


def load_all():
    for d in config.USERS_DIR.iterdir():
        if d.is_dir():
            load_user(d.name)


def all_jobs() -> list:
    """Every user's jobs. Only for background work; never send this to a browser."""
    with _lock:
        return list(_jobs.values())


def list_jobs():
    u = ctx.uid()
    with _lock:
        return sorted((dict(j) for j in _by_user.get(u, {}).values()), key=lambda j: -j["created"])


def get(jid):
    """The job, only if it belongs to whoever this code is running for."""
    job = _jobs.get(jid)
    return job if job and job["user"] == ctx.uid() else None


def busy_count() -> int:
    u = ctx.uid()
    return sum(1 for j in list(_by_user.get(u, {}).values()) if j["kind"] == "video" and j["status"] in ("queued", "running"))


def waiting_total() -> int:
    return sum(1 for j in list(_jobs.values()) if j["kind"] == "video" and j["status"] == "queued")


def queue_epoch() -> int:
    return _q.epoch


def running_now() -> int:
    return _q.running


def create(source: dict, options: dict, enqueue=True, creator=None, kind="video") -> dict:
    jid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:10]
    c = creators.get(creator) if creator else None
    if c:
        d = creators.root(c["id"]) / ("live" if kind == "live" else "videos") / jid
        base = {**DEFAULTS, **{k: c.get(k, DEFAULTS[k]) for k in ("max_clips", "min_len", "max_len", "style", "layout", "style_id", "language", "campaign_id")}}
    else:
        d, base, creator = config.user_dir(ctx.uid()) / "jobs" / jid, dict(DEFAULTS), None
    d.mkdir(parents=True)
    opts = {**base, **clean_options(options)}
    camp_id = opts.get("campaign_id") or ""
    if camp_id:
        camp = campaigns.get(camp_id)
        if camp:
            if not opts.get("style_id") and camp.get("style_id"):
                opts["style_id"] = camp["style_id"]
            if (not opts.get("language") or opts["language"] == "auto") and camp.get("language") and camp["language"] != "auto":
                opts["language"] = camp["language"]
    if opts.get("style_id"):
        sc = styles.resolve(opts["style_id"])
        if sc and "layout" not in (options or {}):
            opts["layout"] = sc["layout"]
    if opts["min_len"] >= opts["max_len"]:
        opts["min_len"] = max(5, opts["max_len"] - 5)
    job = {"id": jid, "user": ctx.uid(), "kind": kind, "creator": creator, "campaign_id": camp_id,
           "dir": str(d), "created": time.time(), "source": source,
           "options": opts, "status": "queued", "stage": "Waiting", "progress": 0.0,
           "title": source.get("name", ""), "uploader": "", "duration": 0, "clips": [], "error": None, "ai": {}}
    with _lock:
        _jobs[jid] = job
        _by_user.setdefault(job["user"], {})[jid] = job
    save(job)
    if enqueue:
        _q.put(("job", jid, None), user=job["user"])
    return job


def enqueue(job):
    save(job)
    _q.put(("job", job["id"], None), user=job["user"])


def submit(fn):
    """Run any heavy task (a render, a cleanup) on the single worker, in order."""
    _q.put(("fn", ctx.bind(fn), None))


def submit_live(fn):
    """Live-stream renders and cleanups: their own worker, so a long video can never hold them up."""
    _live_q.put(ctx.bind(fn))


def _live_worker():
    while True:
        fn = _live_q.get()
        try:
            fn()
        except Exception:  # noqa: BLE001
            traceback.print_exc()


_running_contexts: dict = {}
_paused_ids: set = set()


class _JobPaused(Exception):
    pass


class _JobCancelled(Exception):
    pass


def pause(jid: str) -> bool:
    """Pause a queued or running video job so it stops work and can be resumed later."""
    with _lock:
        job = _jobs.get(jid)
        if not job or job.get("kind") == "live" or job.get("status") not in ("queued", "running"):
            return False
        _paused_ids.add(jid)
        _q.remove(jid)
        job.update(status="paused", stage="Paused", error=None, resume=True)
        for c in job.get("clips", []):
            if c.get("status") == "rendering":
                c["status"] = "queued"
        ctx_obj = _running_contexts.get(jid)
        if ctx_obj:
            if hasattr(ctx_obj, "cancel_event"):
                ctx_obj.cancel_event.set()
            if hasattr(ctx_obj, "kill_active_processes"):
                ctx_obj.kill_active_processes()
        save(job)
        return True


def resume(jid: str) -> bool:
    """Resume a paused video job by placing it back on the queue."""
    with _lock:
        job = _jobs.get(jid)
        if not job or job.get("status") != "paused":
            return False
        _paused_ids.discard(jid)
        job.update(status="queued", stage="Resuming where it paused", error=None, resume=True)
        for c in job.get("clips", []):
            if c.get("status") == "rendering":
                c["status"] = "queued"
        save(job)
        _q.put(("job", jid, None), user=job["user"])
        return True


def cancel(jid: str) -> bool:
    with _lock:
        job = _jobs.get(jid)
        if not job:
            return False
        _paused_ids.discard(jid)
        _q.remove(jid, include_clips=True)
        ctx_obj = _running_contexts.get(jid)
        if ctx_obj:
            if hasattr(ctx_obj, "cancel_event"):
                ctx_obj.cancel_event.set()
            if hasattr(ctx_obj, "kill_active_processes"):
                ctx_obj.kill_active_processes()
        job.update(status="failed", stage="Cancelled by user", error="Cancelled by user")
        save(job)
        return True


def delete(jid):
    with _lock:
        job = _jobs.get(jid)
        if job:
            _paused_ids.discard(jid)
            _q.remove(jid, include_clips=True)
            ctx_obj = _running_contexts.get(jid)
            if ctx_obj:
                if hasattr(ctx_obj, "cancel_event"):
                    ctx_obj.cancel_event.set()
                if hasattr(ctx_obj, "kill_active_processes"):
                    ctx_obj.kill_active_processes()
        job = _jobs.pop(jid, None)
        if job:
            _by_user.get(job["user"], {}).pop(jid, None)
    if job:
        j_dir = Path(job["dir"])
        (j_dir / "job.json").unlink(missing_ok=True)
        if config.COLAB_MODE:
            try:
                from studio.storage.colab import get_colab_manager
                mgr = get_colab_manager(create=False)
                if mgr:
                    prefs = {p for p in (_durable_rel(j_dir), f"users/{job['user']}/jobs/{jid}") if p}
                    for pref in prefs:
                        mgr.uploader.cancel_prefix(pref)
                        mgr.durable_store.delete_prefix(pref)
                    mgr.db_checkpoint_mgr.mark_dirty()
            except Exception:
                pass
        try:
            from studio.pipeline import visuals
            visuals.cleanup_job_artifacts(job)
        except Exception:
            pass
        ctx.bump(job["user"])
        shutil.rmtree(job["dir"], ignore_errors=True)
    return bool(job)


def request_render(jid, cid, changes: dict):
    job = _jobs[jid]
    clip = next(c for c in job["clips"] if c["id"] == cid)
    new = dict(clip)
    for k in ("start", "end"):
        if k in changes:
            new[k] = round(float(changes[k]), 2)
    if "src_offset" in clip:  # live clip: can only move inside the saved piece of stream
        new["start"] = max(new["start"], clip["src_offset"])
        new["end"] = min(new["end"], clip["src_end"])
    if not (math.isfinite(new["start"]) and math.isfinite(new["end"])) or new["start"] < 0:
        raise ValueError("Those times aren't valid.")
    if not 3 <= new["end"] - new["start"] <= 180:
        raise ValueError("A clip can be 3 to 180 seconds long.")
    for k in ("hook", "title", "description", "style", "layout", "style_id", "language", "campaign_id"):
        if k in changes:
            new[k] = str(changes[k])[:{"hook": 60, "title": 100, "description": 2000, "style_id": 60, "campaign_id": 60}.get(k, 20)]
    if "language" in new:
        new["language"] = new["language"] if new["language"] in brain.CAPTION_LANGUAGES else "auto"
    if changes.get("style_id"):
        sc = styles.resolve(changes["style_id"])
        if sc and "layout" not in changes:
            new["layout"] = sc["layout"]
    if new.get("style") not in render.STYLES:
        new["style"] = DEFAULTS["style"]
    if new.get("layout") not in render.LAYOUTS:
        new["layout"] = DEFAULTS["layout"]
    if "shots" in changes and isinstance(changes["shots"], list):
        new["shots"] = brain.plan_multishots(new["start"], new["end"], shots_input=changes["shots"])
    elif "start" in changes or "end" in changes:
        new["shots"] = brain.plan_multishots(new["start"], new["end"], shots_input=clip.get("shots"))
    clip.update(new, status="queued")
    save(job)
    _q.put(("clip", jid, cid))


def render_one(job, clip, words):
    d = Path(job["dir"])
    clip["status"] = "rendering"
    save(job)
    try:
        off = clip.get("src_offset", 0.0)
        src = Path(clip["src"]) if clip.get("src") else Path(job["source_path"])
        if not clip.get("src"):
            clip["end"] = min(clip["end"], job["duration"])

        opts = job.get("options") or {}
        camp_id = clip.get("campaign_id") or job.get("campaign_id") or opts.get("campaign_id") or ""
        camp = campaigns.get(camp_id) if camp_id else None
        style_id = clip.get("style_id") or opts.get("style_id") or (camp.get("style_id") if camp else "") or ""
        style_cfg = styles.resolve(style_id) if style_id else None
        overlay_cfg = campaigns.overlay_for(camp_id) if camp_id else None

        if camp and camp.get("hashtags"):
            existing_tags = list(clip.get("hashtags") or [])
            seen_tags = {str(x).lstrip("#").lower() for x in existing_tags}
            for ht in camp["hashtags"]:
                if ht.lower() not in seen_tags:
                    existing_tags.append(ht)
                    seen_tags.add(ht.lower())
            clip["hashtags"] = existing_tags[:15]

        target_lang = str(clip.get("language") or opts.get("language") or (camp.get("language") if camp else "") or "auto").lower()
        if target_lang not in brain.CAPTION_LANGUAGES:
            target_lang = "auto"

        local = dict(clip, start=clip["start"] - off, end=clip["end"] - off, hook=roman.to_roman(clip.get("hook") or ""))
        if style_cfg and style_cfg.get("layout"):
            local["layout"] = style_cfg["layout"]
        if not local.get("facecam_box"):
            vis_box = (job.get("visuals") or {}).get("facecam_box")
            if vis_box:
                local["facecam_box"] = vis_box
        if clip.get("shots"):
            local["shots"] = [dict(s, start=round(s["start"] - off, 2), end=round(s["end"] - off, 2)) for s in clip["shots"]]

        span = [round(clip["start"], 2), round(clip["end"], 2), "en2", target_lang]
        if clip.get("fixed_for") == span and clip.get("fixed_words") and (
            target_lang not in ("auto", "", "en", "hi", "ur")
            or not any(roman.needs_roman(w.get("w", "")) for w in clip["fixed_words"])
        ):
            raw = clip["fixed_words"]          # already prepared for this exact span & language: no second AI call
        else:
            raw = [w for w in words if clip["start"] - 1 <= w["s"] <= clip["end"] + 1]
            try:
                usage.set_context(job.get("creator"), job.get("title") or "")
                raw = brain.english_captions(raw, job.get("lang") or "", job.get("title") or "",
                                             youtube_english=lambda: _english_part(job, clip))
                if target_lang and target_lang != "auto":
                    raw, new_hook, new_title = brain.translate_clip_text(raw, clip.get("hook") or "", clip.get("title") or "", target_lang)
                    if new_hook:
                        local["hook"] = roman.to_roman(new_hook) if target_lang in ("en", "hi", "ur") else new_hook
                        clip["hook"] = new_hook
                    if new_title:
                        clip["title"] = new_title
                clip.update(fixed_words=raw, fixed_for=span)
            except Exception:  # noqa: BLE001 - captions still render with the words as heard
                pass

        word_list = roman.words(raw) if target_lang in ("auto", "", "en", "hi", "ur") else raw
        near = [dict(w, s=w["s"] - off, e=w["e"] - off) for w in word_list]
        out = render.render_clip(src, d / "clips", clip["id"], local, near, job["width"], job["height"],
                                 style_cfg=style_cfg, overlay_cfg=overlay_cfg)
        clip.update(out, status="done", version=clip.get("version", 0) + 1, error=None)
        post = {k: clip[k] for k in ("title", "description", "hashtags", "hook", "start", "end", "score", "shots") if k in clip}
        (d / "clips" / f"{clip['id']}.json").write_text(json.dumps(post, indent=1), encoding="utf-8")
        if clip["version"] == 1:
            clip.setdefault("made_at", time.time())
            creators.log(job["creator"], f"Clip ready (score {clip['score']}): {clip['title'] or clip['hook']}")
            save(job)
            for fn in on_clip_ready:
                try:
                    fn(job, clip)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
    except Exception as e:  # noqa: BLE001
        clip.update(status="error", error=safe.friendly(e, 400))
        creators.log(job["creator"], f"Clip failed: {safe.friendly(e, 200)}")
    save(job)


CLIP_MINUTES = float(config.env("PEAKCUT_CLIP_MINUTES", "15"))     # the longest one clip may take to make


def _wait_for_clips(job, futures, began, workers, sctx=None):
    """Wait for a video's clips, but not for ever. A clip that hangs (a download that stalls, an encoder that
    freezes) used to keep the whole video "in progress", and no other clip could be re-made. Now it is marked as
    failed after CLIP_MINUTES and the video finishes with the clips that did work."""
    left, given_up = list(futures), 0
    late = "This clip took too long and was stopped. Open it and press Save and re-make to try again."
    while left:
        if sctx and (sctx.is_cancelled() or job["id"] in _paused_ids or job["id"] not in _jobs):
            break
        still = []
        for f, clip in left:
            if f.done():
                f.result()
                continue
            t = began.get(clip["id"])
            if (t and time.time() - t > CLIP_MINUTES * 60) or (not t and given_up >= workers):
                given_up += 1
                clip.update(status="error", error=late)
                creators.log(job["creator"], f"Clip stopped after {CLIP_MINUTES:g} minutes: {clip.get('title') or clip.get('hook') or clip['id']}")
                save(job)
                continue
            still.append((f, clip))
        left = still
        if left:
            if sctx and (sctx.is_cancelled() or job["id"] in _paused_ids or job["id"] not in _jobs):
                break
            time.sleep(1)


def _english_part(job, clip):
    """YouTube's English captions for just this clip, for a video in another language. Fetched once per video."""
    if (job.get("source") or {}).get("type") != "url":
        return None
    f = Path(job["dir"]) / "words_en.json"
    if f.is_file():
        en = json.loads(f.read_text(encoding="utf-8"))
    else:
        try:
            en = media.youtube_english_words(job["source"]["url"]) or []
        except Exception:  # noqa: BLE001 - YouTube often refuses its translations: the AI translates instead
            en = []
        f.write_text(json.dumps(en), encoding="utf-8")       # asked once per video, refused or not
    return [w for w in en if clip["start"] - 0.5 <= w["s"] <= clip["end"] + 0.5]


LONG_VIDEO = 40 * 60   # above this, fetch only the pieces that become clips
PAD = 8                # seconds kept either side of a fetched piece, so clips can be re-trimmed


def _fetch_piece(job, clip, full_audio):
    """Long videos: download just this clip's stretch (at 1080p for sharp corner facecams & gameplay) and pin down where it starts."""
    d = Path(job["dir"])
    o = job["options"]
    try:
        want = max(0.0, clip["start"] - PAD)
        piece_quality = max(1080, int(o.get("quality", 720)))
        piece = media.download_section(job["source"]["url"], d / "clips", f"{clip['id']}.src", want,
                                       min(job["duration"], clip["end"] + PAD), piece_quality)
        wav = d / "clips" / f"{clip['id']}.wav"
        media.extract_audio(piece, wav)
        part = media.load_audio(wav)
        wav.unlink(missing_ok=True)
        meta = media.probe(piece)
        off = media.find_offset(full_audio, part, want)
        clip.update(src=str(piece), src_offset=round(off, 2), src_end=round(off + meta["duration"], 2))
        clip["start"], clip["end"] = max(clip["start"], clip["src_offset"]), min(clip["end"], clip["src_end"])
        job.setdefault("width", meta["width"])
        job.setdefault("height", meta["height"])
    except Exception as e:  # noqa: BLE001
        clip.update(status="error", error=f"Could not fetch this part of the video: {safe.friendly(e, 250)}")


BLOCK = 10 * 60         # long videos are transcribed and clipped one block at a time
PROGRESSIVE_FROM = 20 * 60


def _covers(words: list, start: float, end: float) -> bool:
    """Is a borrowed transcript good enough to find clips with? It has to reach the end of the part being clipped
    and have a normal amount of talking in it; otherwise our own model writes the transcript."""
    inside = [w for w in words if start <= w["s"] <= end]
    minutes = max(0.5, (end - start) / 60)
    return len(inside) >= 25 * minutes and inside[-1]["s"] >= start + 0.85 * (end - start)


def _run_job(job):
    import math
    from concurrent.futures import ThreadPoolExecutor
    d = Path(job["dir"])
    o = job["options"]
    src = job["source"]
    t0 = time.time()
    notes = []
    job.setdefault("stages", {})
    from studio.pipeline.stage import StageContext
    from studio.pipeline.artifacts import ArtifactStore
    store = ArtifactStore(user_dir=d.parent.parent, user_id=job.get("user", "default"))
    d_store = None
    if config.COLAB_MODE:
        try:
            from studio.storage.colab import get_colab_manager
            mgr = get_colab_manager(create=False)
            if mgr:
                d_store = mgr.durable_store
        except Exception:
            pass
    sctx = StageContext(
        job=job,
        user_dir=d.parent.parent,
        user_id=job.get("user", "default"),
        store=store,
        durable_store=d_store,
    )
    _running_contexts[job["id"]] = sctx
    try:
        _run_job_body(job, d, o, src, t0, notes, sctx)
    finally:
        if _running_contexts.get(job["id"]) is sctx:
            _running_contexts.pop(job["id"], None)


def _shutdown_pools(*pools):
    for pool in pools:
        if pool is not None:
            try:
                pool.shutdown(wait=False, cancel_futures=True)
            except TypeError:
                pool.shutdown(wait=False)


def _run_job_body(job, d, o, src, t0, notes, sctx):
    import math
    from concurrent.futures import ThreadPoolExecutor

    def _chk_cancel():
        jid = job.get("id")
        if jid in _paused_ids or job.get("status") == "paused":
            raise _JobPaused()
        if sctx.is_cancelled() or jid not in _jobs:
            raise _JobCancelled()

    _chk_cancel()
    job.setdefault("stages", {})
    usage.set_context(job["creator"], job["title"] or src.get("name"))
    resuming = bool(job.pop("resume", False)) and (d / "words.json").is_file()
    if resuming:   # after a restart or pause: keep the transcript parts, clips and AI answers already made, and carry on
        _set(job, status="running", stage="Picking up where it stopped", error=None)
    else:
        _set(job, status="running", stage="Getting the audio", progress=0.03, error=None, clips=[], ai={}, done_blocks=0)
    if not transcribe.model_ready() and not transcribe.REMOTE:
        from . import fetch_model
        _set(job, stage="Getting the speech model (one time, about 480 MB)")
        fetch_model.ensure()
        _set(job, stage="Getting the audio")
    fetch = ThreadPoolExecutor(1)
    renders = None
    ahead = None
    try:
        video = None
        if src["type"] == "url":
            meta = media.info(src["url"])
            _chk_cancel()
            if meta["kind"] != "video":
                raise RuntimeError("That link is a channel or playlist, not a single video. Paste the link of one video.")
            if ((o["range_end"] or meta["duration"]) - (o["range_start"] or 0)) > config.MAX_VIDEO_HOURS * 3600:
                raise RuntimeError(f"That is longer than {config.MAX_VIDEO_HOURS:g} hours. Choose a shorter part of it under Options.")
            if meta["is_live"]:
                raise RuntimeError("This link is a live stream, so it would never finish downloading. Open the creator, "
                                   "put this link under Setup, and press Start recording instead.")
            _set(job, title=meta["title"], uploader=meta["uploader"], duration=meta["duration"])
            if not job.get("thumb") and media.save_thumb(d, url=src["url"]):
                _set(job, thumb=True)
            usage.set_context(job["creator"], meta["title"])
            span = (o["range_end"] or meta["duration"]) - (o["range_start"] or 0)
            pieces = span > LONG_VIDEO or meta["duration"] <= 0
            if not pieces:  # shorter video: fetch all of it in the background while the audio is worked on
                dl_q = max(1080, int(o["quality"])) if o.get("layout") in render.FACECAM_LAYOUTS else int(o["quality"])
                video = fetch.submit(media.download, src["url"], d, dl_q)
            audio_file = media.download_audio(src["url"], d, lambda p: _set(job, progress=0.03 + 0.1 * p))
        else:
            pieces, audio_file = False, Path(src["path"])
            info = media.probe(audio_file)
            if info["duration"] > config.MAX_VIDEO_HOURS * 3600:
                raise RuntimeError(f"That video is longer than {config.MAX_VIDEO_HOURS:g} hours, which is the limit.")
            _set(job, source_path=str(audio_file), width=info["width"], height=info["height"], duration=info["duration"])
            if not job.get("thumb") and media.save_thumb(d, video=audio_file):
                _set(job, thumb=True)
        _chk_cancel()
        wav = d / "audio.wav"
        media.extract_audio(audio_file, wav)
        _chk_cancel()
        if src["type"] == "url":
            audio_file.unlink(missing_ok=True)
        stream_wav = wav.is_file() and wav.stat().st_size > 44
        if stream_wav:
            audio = None
            audio_src = wav
            total_samples = media.wav_frames(wav)
        else:
            audio = media.load_audio(wav)
            audio_src = audio
            total_samples = len(audio)
            wav.unlink(missing_ok=True)
        if not job["duration"]:
            job["duration"] = total_samples / 16000
        lo = int((o["range_start"] or 0) * 16000)
        hi = min(total_samples, int(o["range_end"] * 16000)) if o["range_end"] else total_samples
        span = (hi - lo) / 16000
        db = media.loudness_from_wav(wav, lo, hi) if stream_wav else media.loudness_per_second(audio[lo:hi])
        job["stages"]["fetch"] = {"status": "done", "cached": False}
        job["stages"]["extract_audio"] = {"status": "done", "cached": False}

        def _read_slice(a0: int, b0: int):
            if stream_wav:
                return media.read_audio_slice(wav, a0, b0)
            return audio[a0:b0]

        vlock, vstate = threading.Lock(), {}

        def whole_video():
            """Wait for the background download once; retry it, or give up and use pieces."""
            with vlock:
                if "path" not in vstate:
                    path = None
                    try:
                        path = video.result()
                    except Exception as e:  # noqa: BLE001 - sites sometimes refuse a download
                        notes.append(f"Video download refused once ({str(e)[-80:]}), retrying")
                        try:
                            path = media.download(src["url"], d, int(o["quality"]))
                        except Exception as e2:  # noqa: BLE001
                            notes.append(f"Whole-video download failed ({str(e2)[-80:]}), fetching clip parts instead")
                    if path:
                        info = media.probe(path)
                        job.update(source_path=str(path), width=info["width"], height=info["height"])
                    vstate["path"] = path
                return vstate["path"]

        exact = {}      # clip id -> (from, to, words): our own model's words for just that clip

        began = {}      # clip id -> when work on it started

        def make(clip, words_now):
            if sctx.is_cancelled() or job["id"] in _paused_ids or job["id"] not in _jobs:
                return
            began[clip["id"]] = time.time()
            if src["type"] == "url" and (pieces or not whole_video()):
                _fetch_piece(job, clip, audio_src)
            if sctx.is_cancelled() or job["id"] in _paused_ids or job["id"] not in _jobs:
                return
            if clip["status"] != "error" and yt and yt[1].lower().startswith("en"):
                # The clip was found with YouTube's transcript. What is shown on screen comes from our own model,
                # run on just this clip: full punctuation, nothing blanked out, timings to the word.
                a0, b0 = max(lo, int((clip["start"] - 1.5) * 16000)), min(hi, int((clip["end"] + 1.5) * 16000))
                try:
                    tw = [dict(w, s=round(w["s"] + a0 / 16000, 2), e=round(w["e"] + a0 / 16000, 2)) for w in transcribe.transcribe(_read_slice(a0, b0))]
                except Exception:  # noqa: BLE001 - the clip is still made, with YouTube's words
                    tw = []
                if len(tw) >= 3:
                    exact[clip["id"]] = (a0 / 16000, b0 / 16000, tw)
                    words_now = tw
            if clip["status"] != "error":
                render_one(job, clip, words_now)

        cpus = os.cpu_count() or 4
        renders = ThreadPoolExecutor(2 if cpus < 8 else min(6, cpus // 6))  # more clips made at once on a bigger machine
        futures = []
        step = BLOCK * 16000 if span > PROGRESSIVE_FROM else hi - lo
        blocks = [(x, min(hi, x + step)) for x in range(lo, hi, step)] or [(lo, hi)]
        words, tokens, model = [], 0, None
        done_blocks = 0
        yt = None
        viral_v2 = flags.is_on("PEAKCUT_VIRAL_V2")
        if src["type"] == "url" and config.YT_TRANSCRIPT and media.is_youtube(src["url"]):
            try:
                yt = media.youtube_words(src["url"])
            except Exception:  # noqa: BLE001 - no transcript to borrow: ours is written as usual
                yt = None
            if yt and not _covers(yt[0], lo / 16000, hi / 16000):
                yt = None
            job["transcript_from"] = "youtube" if yt else "own"
            job["lang"] = yt[1] if yt else ""          # the language spoken, when YouTube says (decides the captions)
        if resuming:
            try:
                words = json.loads((d / "words.json").read_text(encoding="utf-8"))
            except ValueError:
                words = []
            done_blocks = min(int(job.get("done_blocks", 0)), len(blocks)) if (words or viral_v2) else 0
            tokens, model = int((job.get("ai") or {}).get("tokens", 0)), (job.get("ai") or {}).get("model")
            if done_blocks < len(blocks):     # words past the last finished part are transcribed again
                cut = blocks[done_blocks][0] / 16000
                words = [w for w in words if w["s"] < cut]
            if not viral_v2:
                for c in job["clips"]:            # progressive restart: resume unfinished clips right away
                    if c.get("status") not in ("done", "error"):
                        c["status"] = "queued"
                        futures.append((renders.submit(ctx.bind(make), c, list(words)), c))
            save(job)

        if not viral_v2:
            # Default flag-OFF path: original progressive block-by-block clipping & immediate render dispatch.
            ahead = ThreadPoolExecutor(2, thread_name_prefix="ahead")
            heard, now_on = {}, [done_blocks]

            def hear(i):
                if i < len(blocks) and i >= done_blocks and i not in heard:
                    a_, b_ = blocks[i]
                    last = [0.0]

                    def tp(p, i=i, a_=a_, b_=b_):
                        if now_on[0] == i and p - last[0] > 0.05:
                            last[0] = p
                            _set(job, progress=max(job["progress"], 0.14 + 0.78 * ((a_ - lo) + p * (b_ - a_)) / max(1, hi - lo)))

                    def _run_tr(a_=a_, b_=b_, tp=tp):
                        return transcribe.transcribe(media.read_audio_slice(wav, a_, b_) if stream_wav else audio[a_:b_], tp)

                    heard[i] = ahead.submit(ctx.bind(_run_tr))

            for bi, (a, b) in enumerate(blocks):
                _chk_cancel()
                if bi < done_blocks:
                    continue
                shift = a / 16000
                where = f" (minute {round((a - lo) / 16000 / 60)} of {round(span / 60)})" if len(blocks) > 1 else ""
                if yt:
                    _set(job, stage="Reading the transcript" + where)
                    bw = [dict(w, s=round(w["s"] - shift, 2), e=round(w["e"] - shift, 2)) for w in yt[0] if a / 16000 <= w["s"] < b / 16000]
                else:
                    _set(job, stage="Writing the transcript" + where)
                    now_on[0] = bi
                    hear(bi)
                    hear(bi + 1)
                    bw = heard.pop(bi).result()
                _chk_cancel()
                _set(job, progress=max(job["progress"], 0.14 + 0.78 * (b - lo) / max(1, hi - lo)))
                words += [dict(w, s=round(w["s"] + shift, 2), e=round(w["e"] + shift, 2)) for w in bw]
                (d / "words.json").write_text(json.dumps(words), encoding="utf-8")
                job["stages"]["transcribe"] = {"status": "done", "cached": False}
                _set(job, stage="Finding the best moments" + where, word_count=len(words))
                left = int(o["max_clips"]) - len(job["clips"])
                if left <= 0 or len(bw) < 8:
                    job["done_blocks"] = bi + 1
                    save(job)
                    continue
                quota = max(1, math.ceil(left / (len(blocks) - bi)))
                s0 = int((a - lo) / 16000)
                snaps = None
                if flags.is_on("PEAKCUT_SNAPSHOTS"):
                    v_path = job.get("source_path") or (vstate.get("path") if "path" in vstate else None)
                    if not v_path and src.get("type") == "file":
                        v_path = src.get("path")
                    if v_path and Path(v_path).is_file():
                        try:
                            snaps = media.extract_snapshots(
                                Path(v_path), d / "snapshots" / f"block_{bi}",
                                start=a / 16000, end=b / 16000, interval_sec=4.0, max_snapshots=20,
                            )
                        except Exception:
                            snaps = None
                found, ai_meta = brain.find_clips(
                    bw, db[s0: s0 + int((b - a) / 16000) + 1], (b - a) / 16000, job["title"],
                    job["uploader"], quota, int(o["min_len"]), int(o["max_len"]), notes.append,
                    snapshots=snaps,
                )
                _chk_cancel()
                job["stages"]["select_clips"] = {"status": "done", "cached": False}
                tokens += ai_meta.get("tokens", 0)
                model = ai_meta.get("model") or model
                if ai_meta.get("note"):
                    notes.append(ai_meta["note"])
                for c in found:
                    if c.get("shots"):
                        c["shots"] = timeutil.shift_shots(c["shots"], shift)
                    c.update(id=f"clip{len(job['clips']) + 1:02d}", start=round(c["start"] + shift, 2),
                             end=round(c["end"] + shift, 2), style=o["style"], style_id=o.get("style_id", ""),
                             language=o.get("language", "auto"), campaign_id=job.get("campaign_id", ""),
                             layout=o["layout"], status="queued", version=0)
                    job["clips"].append(c)
                    futures.append((renders.submit(ctx.bind(make), c, list(words)), c))
                job["ai"] = {"model": model, "tokens": tokens, "note": "", "log": notes[-5:]}
                job["done_blocks"] = bi + 1
                save(job)
            _shutdown_pools(ahead)
            ahead = None
            if audio is not None and not pieces and not (yt and yt[1].lower().startswith("en")):
                audio = None
            shutil.rmtree(d / "snapshots", ignore_errors=True)
            if futures:
                _set(job, stage="Finishing the clips", progress=max(job["progress"], 0.92))
            _wait_for_clips(job, futures, began, renders._max_workers, sctx=sctx)
        else:
            # PEAKCUT_VIRAL_V2=1: 4-phase Full-Video-First global viral selection & multimodal scoring.
            already_selected = resuming and done_blocks >= len(blocks) and bool(job.get("clips"))

            # Phase 1: Full-video transcription first (every block is transcribed before any clip is picked).
            if done_blocks < len(blocks):
                ahead = ThreadPoolExecutor(2, thread_name_prefix="ahead")
                heard, now_on = {}, [done_blocks]

                def hear(i):
                    if i < len(blocks) and i >= done_blocks and i not in heard:
                        a_, b_ = blocks[i]
                        last = [0.0]

                        def tp(p, i=i, a_=a_, b_=b_):
                            if now_on[0] == i and p - last[0] > 0.05:
                                last[0] = p
                                _set(job, progress=max(job["progress"], 0.14 + 0.44 * ((a_ - lo) + p * (b_ - a_)) / max(1, hi - lo)))

                        def _run_tr(a_=a_, b_=b_, tp=tp):
                            return transcribe.transcribe(media.read_audio_slice(wav, a_, b_) if stream_wav else audio[a_:b_], tp)

                        heard[i] = ahead.submit(ctx.bind(_run_tr))

                for bi, (a, b) in enumerate(blocks):
                    _chk_cancel()
                    if bi < done_blocks:
                        continue
                    shift = a / 16000
                    where = f" (part {bi + 1} of {len(blocks)})" if len(blocks) > 1 else ""
                    if yt:
                        _set(job, stage="Reading the transcript" + where)
                        bw = [dict(w, s=round(w["s"] - shift, 2), e=round(w["e"] - shift, 2)) for w in yt[0] if a / 16000 <= w["s"] < b / 16000]
                    else:
                        _set(job, stage="Writing the full transcript" + where)
                        now_on[0] = bi
                        hear(bi)
                        hear(bi + 1)
                        bw = heard.pop(bi).result()
                    _chk_cancel()
                    words += [dict(w, s=round(w["s"] + shift, 2), e=round(w["e"] + shift, 2)) for w in bw]
                    (d / "words.json").write_text(json.dumps(words), encoding="utf-8")
                    job["stages"]["transcribe"] = {"status": "done", "cached": False}
                    job["done_blocks"] = bi + 1
                    _set(job, progress=max(job["progress"], 0.14 + 0.44 * (b - lo) / max(1, hi - lo)), word_count=len(words))
                _shutdown_pools(ahead)
                ahead = None
            elif not (d / "words.json").is_file():
                (d / "words.json").write_text(json.dumps(words), encoding="utf-8")

            if audio is not None and not pieces and not (yt and yt[1].lower().startswith("en")):
                audio = None

            if not already_selected:
                _chk_cancel()
                # Phase 2: Check all frame shots across the full video before picking clips.
                frames_file = d / "frame_metrics.json"
                v_path = None
                if src["type"] == "file":
                    v_path = job.get("source_path") or src.get("path")
                elif not pieces:
                    _set(job, stage="Getting the video for frame analysis", progress=max(job["progress"], 0.60))
                    v_path = whole_video()
                else:
                    v_path = job.get("source_path")
                _chk_cancel()

                visual_metrics = None
                if resuming and frames_file.is_file():
                    try:
                        visual_metrics = json.loads(frames_file.read_text(encoding="utf-8"))
                    except ValueError:
                        visual_metrics = None
                if visual_metrics is None and v_path and Path(v_path).is_file() and (flags.is_on("PEAKCUT_VIRAL_V2") or flags.is_on("PEAKCUT_SNAPSHOTS")):
                    _set(job, stage="Checking all video frames", progress=max(job["progress"], 0.62))
                    last_vp = [0.0]

                    def _vp(frac):
                        if frac - last_vp[0] > 0.08:
                            last_vp[0] = frac
                            _set(job, progress=max(job["progress"], 0.62 + 0.12 * frac))

                    try:
                        visual_metrics = media.scan_frame_metrics(
                            Path(v_path),
                            start=lo / 16000,
                            end=hi / 16000,
                            interval_sec=3.0,
                            max_frames=300,
                            on_progress=_vp,
                            should_cancel=lambda: sctx.is_cancelled() or job["id"] in _paused_ids or job["id"] not in _jobs,
                        )
                        _chk_cancel()
                        frames_file.write_text(json.dumps(visual_metrics), encoding="utf-8")
                        job["stages"]["analyze_frames"] = {"status": "done", "frames": len(visual_metrics)}
                        save(job)
                    except _JobPaused:
                        raise
                    except _JobCancelled:
                        raise
                    except Exception:
                        visual_metrics = None

                snaps = None
                if flags.is_on("PEAKCUT_SNAPSHOTS") and v_path and Path(v_path).is_file():
                    try:
                        snaps = media.extract_snapshots(
                            Path(v_path),
                            d / "snapshots" / "full",
                            start=lo / 16000,
                            end=hi / 16000,
                            interval_sec=max(4.0, span / 40.0),
                            max_snapshots=40,
                        )
                    except Exception:
                        snaps = None

                # Phase 3: Global viral selection across the entire video (no per-block quotas).
                _chk_cancel()
                _set(job, stage="Finding the most viral clips across the full video", progress=max(job["progress"], 0.76))
                shift0 = lo / 16000
                rel_words = [dict(w, s=round(w["s"] - shift0, 2), e=round(w["e"] - shift0, 2)) for w in words if lo / 16000 <= w["s"] <= hi / 16000] if shift0 > 0 else words
                rel_vmetrics = (
                    [dict(m, timestamp=round(float(m.get("timestamp", m.get("time", 0.0))) - shift0, 2), time=round(float(m.get("time", m.get("timestamp", 0.0))) - shift0, 2))
                     for m in visual_metrics]
                    if (visual_metrics and shift0 > 0) else visual_metrics
                )
                rel_snaps = (
                    [dict(s, time=round(float(s.get("time", 0.0)) - shift0, 2)) for s in snaps]
                    if (snaps and shift0 > 0) else snaps
                )
                found, ai_meta = brain.find_clips(
                    rel_words,
                    db,
                    span,
                    job["title"],
                    job["uploader"],
                    int(o["max_clips"]),
                    int(o["min_len"]),
                    int(o["max_len"]),
                    notes.append,
                    snapshots=rel_snaps,
                    visual_metrics=rel_vmetrics,
                )
                _chk_cancel()
                job["stages"]["select_clips"] = {"status": "done", "cached": False}
                tokens += ai_meta.get("tokens", 0)
                model = ai_meta.get("model") or model
                if ai_meta.get("note"):
                    notes.append(ai_meta["note"])
                job["clips"] = []
                for idx, c in enumerate(found):
                    if c.get("shots") and shift0 > 0:
                        c["shots"] = timeutil.shift_shots(c["shots"], shift0)
                    c.update(
                        id=f"clip{idx + 1:02d}",
                        start=round(c["start"] + shift0, 2),
                        end=round(c["end"] + shift0, 2),
                        style=o["style"],
                        style_id=o.get("style_id", ""),
                        language=o.get("language", "auto"),
                        campaign_id=job.get("campaign_id", ""),
                        layout=o["layout"],
                        status="queued",
                        version=0,
                    )
                    job["clips"].append(c)
                job["ai"] = {"model": model, "tokens": tokens, "note": "", "log": notes[-5:]}
                save(job)

            shutil.rmtree(d / "snapshots", ignore_errors=True)
            # Phase 4: Render only the globally winning clips (or resume unfinished clips).
            for c in job["clips"]:
                if c.get("status") not in ("done", "error"):
                    c["status"] = "queued"
                    futures.append((renders.submit(ctx.bind(make), c, list(words)), c))
            if futures:
                save(job)
                _set(job, stage="Finishing the clips", progress=max(job["progress"], 0.86))
            _wait_for_clips(job, futures, began, renders._max_workers, sctx=sctx)

        _chk_cancel()
        if job["clips"]:
            job["stages"]["render_clip"] = {"status": "done", "cached": False}
        if exact:           # keep our own words for the clips in the saved transcript, so editing a clip later uses them
            for a_s, b_s, tw in exact.values():
                words = [w for w in words if not a_s <= w["s"] < b_s] + tw
            words.sort(key=lambda w: w["s"])
            (d / "words.json").write_text(json.dumps(words), encoding="utf-8")
        audio = None
        clips = job["clips"]
        job["ai"] = {"model": model, "tokens": tokens, "log": notes[-5:],
                     "note": "The AI was unavailable, so clips were picked by loudness only." if clips and not model else ""}
        stage = "Done" if clips else "Done, but nothing clip-worthy was found"
        _set(job, status="done", stage=stage, progress=1.0, took=round(time.time() - t0))
        try:
            from . import notices
            name = job.get("title") or job["source"].get("name") or "your video"
            notices.add(job.get("user"), "clips", f"{len(clips)} clip{'s' if len(clips) != 1 else ''} ready" if clips else "Nothing clip-worthy found",
                        name, f"/app/creators/{job['creator']}" if job.get("creator") else "/app/videos")
        except Exception:  # noqa: BLE001
            pass
        creators.log(job["creator"], f"Video finished with {len(clips)} clips in {round(time.time() - t0)}s: {job['title']}")
    finally:
        audio = None
        _shutdown_pools(ahead, renders, fetch)
        if (d / "audio.wav").is_file():
            try:
                (d / "audio.wav").unlink(missing_ok=True)
            except OSError:
                pass


def _worker(quick_only=False):
    while True:
        kind, a, cid = _q.get(quick_only)
        if kind == "fn":
            try:
                a()
            except Exception:  # noqa: BLE001
                traceback.print_exc()
            continue
        job = _jobs.get(a)
        if not job or (kind == "job" and (job.get("status") in ("paused", "failed") or a in _paused_ids)):
            if kind == "job":
                _q.done()
            continue
        token = ctx._uid.set(job["user"])  # everything this job does runs as its owner
        try:
            if kind == "job":
                _run_job(job)
            else:
                words = json.loads((Path(job["dir"]) / "words.json").read_text(encoding="utf-8"))
                clip = next(c for c in job["clips"] if c["id"] == cid)
                render_one(job, clip, words)
        except _JobPaused:
            if job["id"] in _jobs and (job["id"] in _paused_ids or job.get("status") == "paused"):
                job.update(status="paused", stage="Paused", error=None, resume=True)
                for c in job.get("clips", []):
                    if c.get("status") == "rendering":
                        c["status"] = "queued"
                save(job)
        except _JobCancelled:
            if job["id"] not in _jobs:
                shutil.rmtree(job["dir"], ignore_errors=True)
        except Exception as e:  # noqa: BLE001
            if job["id"] not in _jobs:
                shutil.rmtree(job["dir"], ignore_errors=True)
            elif job["id"] in _paused_ids or job.get("status") == "paused":
                job.update(status="paused", stage="Paused", error=None, resume=True)
                save(job)
            else:
                (Path(job["dir"]) / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
                if kind == "job":
                    for c in job["clips"]:
                        if c.get("status") in ("queued", "rendering"):
                            c.update(status="error", error="The video stopped before this clip was made.")
                    _set(job, status="error", error=safe.friendly(e), stage="Stopped")
                    creators.log(job["creator"], f"Video failed: {safe.friendly(e)[:200]}")
        finally:
            if kind == "job" and job and _running_contexts.get(job["id"]) is None:
                _running_contexts.pop(job["id"], None)
            ctx._uid.reset(token)
            if kind == "job":
                _q.done()


def _pick_up_after_restart():
    """Videos and single clips that were being made when the server stopped: queued again, oldest first."""
    waiting = sorted((j for j in all_jobs() if j.get("status") == "queued" and j.get("resume")), key=lambda j: j["created"])
    if config.COLAB_MODE:
        try:
            from studio.storage.colab import get_colab_manager
            mgr = get_colab_manager(create=False)
            if mgr:
                mgr.set_resumed_jobs_count(len(waiting))
        except Exception:
            pass
    for j in waiting:
        _q.put(("job", j["id"], None), user=j["user"])
    for j in all_jobs():
        for cid in j.pop("remake", []):
            _q.put(("clip", j["id"], cid))
        if j.get("status") == "done":
            save(j)


def start():
    load.start()
    load_all()
    _pick_up_after_restart()
    for _ in range(max(1, config.JOB_WORKERS)):
        threading.Thread(target=_worker, daemon=True).start()
    threading.Thread(target=_worker, args=(True,), daemon=True).start()   # re-making a single clip never waits behind whole videos
    threading.Thread(target=_live_worker, daemon=True).start()
