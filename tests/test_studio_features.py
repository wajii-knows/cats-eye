"""Verify unlinked Cat's Eye naming, Styles Studio, Caption Language fallback, Campaigns & Overlays, and Post Scheduling."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

BASE = sys.argv[1] if len(sys.argv) > 1 else None
fails = []


def check(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"   {extra}" if extra else ""))
    if not ok:
        fails.append(name)


def run_env_and_module_checks():
    print("\n=== 1. Cat's Eye Naming, Bidirectional Env & Flags ===")
    tmp = Path(tempfile.mkdtemp(prefix="catseye-feat-"))
    try:
        # Test bidirectional CATSEYE_* / PEAKCUT_* in isolated subprocesses
        code_cat = (
            "import os\n"
            "from studio import config, flags, updates\n"
            "assert config.env('CATSEYE_DATA') == os.environ['CATSEYE_DATA']\n"
            "assert config.env('PEAKCUT_DATA') == os.environ['CATSEYE_DATA']\n"
            "assert flags.is_on('CATSEYE_VIRAL_V2') is True\n"
            "assert flags.is_on('PEAKCUT_VIRAL_V2') is True\n"
            "assert updates.REPO == 'wajii-knows/cats-eye', updates.REPO\n"
            "assert config.FOLLOW_URL == '', config.FOLLOW_URL\n"
            "assert config.DATABASE_URL.endswith('catseye.db'), config.DATABASE_URL\n"
            "print('ENV_OK')\n"
        )
        env1 = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "CATSEYE_DATA": str(tmp / "d1"),
            "CATSEYE_VIRAL_V2": "1",
            "CATSEYE_UPDATE_CHECK": "0",
        }
        r1 = subprocess.run([sys.executable, "-c", code_cat], cwd=ROOT, env=env1, capture_output=True, text=True)
        check("CATSEYE_* env works and populates PEAKCUT_* fallback", r1.returncode == 0 and "ENV_OK" in r1.stdout, r1.stderr[-300:])

        code_leg = (
            "import os\n"
            "from studio import config, flags\n"
            "assert config.env('CATSEYE_DATA') == os.environ['PEAKCUT_DATA']\n"
            "assert flags.is_on('CATSEYE_SNAPSHOTS') is True\n"
            "print('LEGACY_OK')\n"
        )
        env2 = {
            "PATH": os.environ.get("PATH", ""),
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
            "PEAKCUT_DATA": str(tmp / "d2"),
            "PEAKCUT_SNAPSHOTS": "1",
        }
        r2 = subprocess.run([sys.executable, "-c", code_leg], cwd=ROOT, env=env2, capture_output=True, text=True)
        check("Legacy PEAKCUT_* env still works seamlessly", r2.returncode == 0 and "LEGACY_OK" in r2.stdout, r2.stderr[-300:])

        print("\n=== 2. Frame-0 Hook, Custom Styles Rendering, Campaigns & Scheduling ===")
        inner_script = tmp / "run_inner.py"
        inner_script.write_text(
            f"""
import json, subprocess, sys, time
from pathlib import Path
from PIL import Image
sys.path.insert(0, {json.dumps(str(ROOT))})

from fastapi.testclient import TestClient
from studio import accounts, auth, brain, campaigns, config, ctx, db, jobs, posting, render, server, styles

fails = []
def c(name, ok, extra=""):
    print(("PASS " if ok else "FAIL ") + name + (f"   {{extra}}" if extra else ""))
    if not ok:
        fails.append(name)

db.init()
_u_ctx = ctx.as_user(auth.local_user().id)
_u_ctx.__enter__()
render.install_fonts()

# 1) Hook frame-0 check (no fade-in hiding cover text)
hook_ev = "\\n".join(render._hook_events("WAIT FOR THIS", 5.0, 400, "bounce"))
c("Hook banner has no fade-in (opaque at frame 0)", "\\\\fad(" not in hook_ev and "WAIT FOR THIS" in hook_ev, hook_ev)

# 2) Language fallback with no AI key
words = [{{"w": "Hola", "s": 0.2, "e": 0.6}}, {{"w": "amigos", "s": 0.7, "e": 1.2}}]
tw, th, tt = brain.translate_clip_text(words, "Original Hook", "Original Title", "es")
c("translate_clip_text no-AI fallback preserves words/hook/title", tw == words and th == "Original Hook" and tt == "Original Title")
c("CAPTION_LANGUAGES exposes auto, en, ur, hi, es, ar", all(k in brain.CAPTION_LANGUAGES for k in ("auto", "en", "ur", "hi", "es", "ar")))

# 3) Render clip tests with synthetic video & PNG logo
work = Path({json.dumps(str(tmp))}) / "render_work"
work.mkdir(parents=True, exist_ok=True)
src = work / "src.mp4"
subprocess.run([
    "ffmpeg", "-y", "-v", "error",
    "-f", "lavfi", "-i", "testsrc=size=1280x720:rate=30:duration=2",
    "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
    "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", "-shortest", str(src)
], check=True)

logo_png = work / "brand_logo.png"
Image.new("RGBA", (180, 60), (245, 158, 11, 255)).save(logo_png)

# A: cam_mode='bottom', show_hook=False, show_captions=False
st_bot = styles.create({{"name": "Bottom Cam Clean", "layout": "facecam", "cam_mode": "bottom", "cam_source": "manual",
                        "cam_box": [0.02, 0.02, 0.25, 0.30], "show_hook": False, "show_captions": False}})
clip_a = {{"start": 0.0, "end": 1.6, "hook": "SHOULD NOT SHOW", "style": "bounce", "layout": "facecam"}}
res_a = render.render_clip(src, work / "out_a", "c_bot", clip_a, words, 1280, 720, style_cfg=st_bot)
ass_a = (work / "out_a" / "c_bot.ass").read_text(encoding="utf-8")
c("cam_mode=bottom renders valid mp4 & jpg", (work / "out_a" / res_a["file"]).stat().st_size > 1000 and (work / "out_a" / res_a["cover"]).is_file())
c("show_hook=False and show_captions=False omit hook/caption dialogues", "SHOULD NOT SHOW" not in ass_a and ",Cap," not in ass_a)

# B: cam_mode='corner' circle + brand logo + small_text
st_circ = styles.create({{"name": "Circle Corner", "layout": "crop", "cam_mode": "corner", "cam_corner": "tr",
                         "cam_shape": "circle", "cam_border_color": "#F59E0B", "cam_source": "manual",
                         "cam_box": [0.0, 0.0, 0.25, 0.30], "animation": "pill"}})
camp = campaigns.create({{"name": "Lux Sponsor Test", "brand": "TestCo", "hashtags": ["gta6", "#sponsor", "gta6"],
                          "small_text": "Use code TEST", "small_text_pos": "bottom", "logo_pos": "bottom-left"}})
c("Campaign hashtags deduplicated & cleaned", camp["hashtags"] == ["gta6", "sponsor"])
campaigns.save_logo(camp["id"], logo_png.read_bytes(), "logo.png")
ov = campaigns.overlay_for(camp["id"])
clip_b = {{"start": 0.0, "end": 1.6, "hook": "CORNER TEST", "style": "bounce", "layout": "crop"}}
res_b = render.render_clip(src, work / "out_b", "c_circ", clip_b, words, 1280, 720, style_cfg=st_circ, overlay_cfg=ov)
ass_b = (work / "out_b" / "c_circ.ass").read_text(encoding="utf-8")
c("cam_mode=corner circle + logo_path renders valid mp4", (work / "out_b" / res_b["file"]).stat().st_size > 1000)
c("small_text written to ASS events", "Use code TEST" in ass_b)

# C: cam_mode='corner' rounded
st_rnd = styles.create({{"name": "Rounded Corner", "layout": "blur", "cam_mode": "corner", "cam_corner": "bl",
                        "cam_shape": "rounded", "cam_source": "manual", "cam_box": [0.72, 0.0, 0.28, 0.32]}})
res_c = render.render_clip(src, work / "out_c", "c_rnd", clip_b, words, 1280, 720, style_cfg=st_rnd)
c("cam_mode=corner rounded renders valid mp4", (work / "out_c" / res_c["file"]).stat().st_size > 1000)

# 4) HTTP APIs via TestClient: Styles, Campaigns + Logo failure path, Post Later + Reschedule + Failure path
client = TestClient(server.app, base_url="http://127.0.0.1:8765", headers={{"Origin": "http://127.0.0.1:8765"}})
rs = client.get("/api/styles")
c("GET /api/styles returns 200 with created styles & presets", rs.status_code == 200 and len(rs.json()["styles"]) >= 3 and len(rs.json()["presets"]) >= 5)

rc_bad_logo = client.post(f"/api/campaigns/{{camp['id']}}/logo", files={{"file": ("bad.png", b"not-a-real-image", "image/png")}})
c("Invalid non-image logo upload rejected with 400", rc_bad_logo.status_code == 400)

rc_good_logo = client.post(f"/api/campaigns/{{camp['id']}}/logo", files={{"file": ("ok.png", logo_png.read_bytes(), "image/png")}})
rc_get_logo = client.get(f"/api/campaigns/{{camp['id']}}/logo")
c("Valid PNG logo upload & serve return 200", rc_good_logo.status_code == 200 and rc_get_logo.status_code == 200 and rc_get_logo.content.startswith(b"\\x89PNG"))

# Save account cleanly and test job campaign hashtag merge + Post Later + Reschedule
accounts._put({{"id": "acc_test_yt", "platform": "youtube", "name": "TestYT", "added": time.time()}})

job = jobs.create({{"type": "file", "path": str(src), "name": "demo.mp4"}}, {{"campaign_id": camp["id"], "style_id": st_circ["id"], "language": "es"}}, enqueue=False)
job["width"], job["height"], job["duration"] = 1280, 720, 2.0
job["source_path"] = str(src)
(Path(job["dir"]) / "clips").mkdir(parents=True, exist_ok=True)
job["clips"].append({{"id": "clip01", "start": 0.0, "end": 1.5, "score": 88, "hook": "H", "title": "Scheduled Test", "status": "queued", "hashtags": ["clip"]}})
jobs.save(job)
jobs.render_one(job, job["clips"][0], words)
c("jobs.render_one merges campaign hashtags without duplicates", job["clips"][0]["hashtags"] == ["clip", "gta6", "sponsor"], job["clips"][0]["hashtags"])
c("jobs.render_one finishes with campaign overlay", job["clips"][0]["status"] == "done")

future_t = int(time.time()) + 7200
rp_later = client.post("/api/posts", json={{"job": job["id"], "clip": "clip01", "accounts": ["acc_test_yt"], "now": False, "due_at": future_t, "campaign_id": camp["id"]}})
c("POST /api/posts with due_at queues post later", rp_later.status_code == 200 and rp_later.json()["queued"] == 1)

rg_posts = client.get(f"/api/posts?campaign={{camp['id']}}")
posts_arr = rg_posts.json()["posts"]
c("GET /api/posts filters by campaign & preserves future due_at", rg_posts.status_code == 200 and len(posts_arr) == 1 and abs(posts_arr[0]["due_at"] - future_t) < 5)

pid = posts_arr[0]["id"]
new_t = future_t + 3600
rr_ok = client.post(f"/api/posts/{{pid}}/reschedule", json={{"due_at": new_t}})
c("POST /api/posts/{{pid}}/reschedule updates due_at", rr_ok.status_code == 200 and abs(rr_ok.json()["due_at"] - new_t) < 5)

rr_bad = client.post(f"/api/posts/{{pid}}/reschedule", json={{"due_at": -5}})
c("Invalid reschedule timestamp rejected with 400", rr_bad.status_code == 400)

client.post(f"/api/posts/{{pid}}/cancel")
rr_cancelled = client.post(f"/api/posts/{{pid}}/reschedule", json={{"due_at": new_t + 60}})
c("Rescheduling a cancelled post rejected with 400", rr_cancelled.status_code == 400)

sys.exit(1 if fails else 0)
""",
            encoding="utf-8",
        )
        inner_env = {
            **os.environ,
            "CATSEYE_DATA": str(tmp / "app_data"),
            "CATSEYE_ACCOUNTS": "0",
            "CATSEYE_UPDATE_CHECK": "0",
            "CATSEYE_AI_KEY": "",
            "PYTHONIOENCODING": "utf-8",
        }
        ri = subprocess.run([sys.executable, str(inner_script)], cwd=ROOT, env=inner_env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        for line in ri.stdout.splitlines():
            if line.startswith("PASS "):
                check(line[5:], True)
            elif line.startswith("FAIL "):
                check(line[5:], False)
        if ri.returncode != 0 and not any(x.startswith("FAIL ") for x in ri.stdout.splitlines()):
            check("in-process feature checks ran without crash", False, ri.stderr[-600:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_live_http_checks():
    if not BASE:
        return
    print("\n=== 3. Live Server HTTP Endpoints ===")
    import httpx
    client = httpx.Client(base_url=BASE, headers={"Origin": BASE}, timeout=10)
    client.post("/api/auth/signup", json={"email": "studio_feat@example.com", "password": "Password1234", "name": "Studio"})

    r_st = client.get("/api/status")
    check("GET /api/status exposes languages & style_presets", r_st.status_code == 200 and "languages" in r_st.json() and "style_presets" in r_st.json())

    r_cr = client.post("/api/styles", json={"name": "Live HTTP Style", "cam_mode": "corner", "cam_shape": "circle"})
    check("Live POST /api/styles creates custom style", r_cr.status_code == 200 and r_cr.json().get("cam_shape") == "circle")
    sid = r_cr.json().get("id", "")
    if sid:
        r_up = client.put(f"/api/styles/{sid}", json={"name": "Live HTTP Style 2"})
        r_dl = client.delete(f"/api/styles/{sid}")
        check("Live PUT & DELETE /api/styles work", r_up.status_code == 200 and r_dl.status_code == 200)

    r_cp = client.post("/api/campaigns", json={"name": "Live HTTP Camp", "brand": "BrandX"})
    check("Live POST /api/campaigns creates campaign", r_cp.status_code == 200 and r_cp.json().get("name") == "Live HTTP Camp")
    cid = r_cp.json().get("id", "")
    if cid:
        r_bad = client.post(f"/api/campaigns/{cid}/logo", files={"file": ("x.png", b"badbytes", "image/png")})
        check("Live server rejects invalid campaign logo with 400", r_bad.status_code == 400)
        client.delete(f"/api/campaigns/{cid}")


if __name__ == "__main__":
    run_env_and_module_checks()
    run_live_http_checks()
    print("\nALL PASSED" if not fails else f"\n{len(fails)} failed")
    sys.exit(1 if fails else 0)
