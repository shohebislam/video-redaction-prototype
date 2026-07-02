"""
Redaction Review - local prototype server.

Run:  python app.py     then open http://localhost:5000

Everything is stored on disk under ./data/<project-id>/ :
  original.<ext>   untouched upload (never modified)
  proxy.mp4        browser-playable preview
  tracks.json      all detection tracks + manual regions + redact flags
  audit.json       append-only audit trail of every decision
  export.mp4       rendered disclosure copy (after export)
"""

import json
import os
import threading
import time
import uuid

from flask import Flask, jsonify, request, send_from_directory, abort

import pipeline

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "data")
os.makedirs(DATA, exist_ok=True)

app = Flask(__name__, static_folder="static", static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 2 * 1024 * 1024 * 1024  # 2 GB

JOBS = {}          # project_id -> {stage, progress, error}
JOBS_LOCK = threading.Lock()


# ------------------------------------------------------------ persistence

def pdir(pid):
    d = os.path.join(DATA, pid)
    if not os.path.isdir(d):
        abort(404)
    return d


def load_json(pid, name, default):
    path = os.path.join(DATA, pid, name)
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def save_json(pid, name, obj):
    path = os.path.join(DATA, pid, name)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def audit(pid, actor, action, detail):
    log = load_json(pid, "audit.json", [])
    log.append({"ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                "actor": actor, "action": action, "detail": detail})
    save_json(pid, "audit.json", log)


def set_job(pid, **kw):
    with JOBS_LOCK:
        JOBS.setdefault(pid, {})
        JOBS[pid].update(kw)


# ----------------------------------------------------------------- routes

@app.get("/")
def index():
    return send_from_directory("static", "index.html")


@app.get("/api/projects")
def list_projects():
    out = []
    for pid in sorted(os.listdir(DATA)):
        meta = load_json(pid, "meta.json", None)
        if meta:
            out.append(meta)
    return jsonify(out)


@app.post("/api/projects")
def create_project():
    f = request.files.get("video")
    if not f or not f.filename:
        return jsonify({"error": "No video file in request."}), 400
    pid = uuid.uuid4().hex[:12]
    d = os.path.join(DATA, pid)
    os.makedirs(d)
    ext = os.path.splitext(f.filename)[1].lower() or ".mp4"
    orig = os.path.join(d, "original" + ext)
    f.save(orig)

    opts = {
        "detect": request.form.get("detect", "face,plate,screen").split(","),
        "stride": max(1, int(request.form.get("stride", 2))),
        "detect_width": int(request.form.get("detect_width", 640)),
    }
    meta = {"id": pid, "name": f.filename, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "original": os.path.basename(orig), "opts": opts}
    save_json(pid, "meta.json", meta)
    audit(pid, "system", "ingest",
          f"Uploaded '{f.filename}'. Original preserved as {meta['original']}. "
          f"Detection: {', '.join(opts['detect'])}, every {opts['stride']} frame(s).")

    set_job(pid, stage="queued", progress=0.0, error=None)
    threading.Thread(target=_process, args=(pid, orig, opts), daemon=True).start()
    return jsonify(meta)


def _process(pid, orig, opts):
    d = os.path.join(DATA, pid)
    try:
        set_job(pid, stage="proxy", progress=0.02)
        pipeline.make_proxy(orig, os.path.join(d, "proxy.mp4"))

        set_job(pid, stage="detecting", progress=0.05)
        tracks, info = pipeline.run_detection(
            orig, set(opts["detect"]), opts["stride"], opts["detect_width"],
            progress_cb=lambda p: set_job(pid, progress=0.05 + 0.9 * p))

        meta = load_json(pid, "meta.json", {})
        meta["video"] = info
        save_json(pid, "meta.json", meta)
        save_json(pid, "tracks.json", tracks)

        by = {}
        for t in tracks:
            by[t["label"]] = by.get(t["label"], 0) + 1
        summary = ", ".join(f"{v} {k}(s)" for k, v in sorted(by.items())) or "none"
        audit(pid, "AI", "auto-detect",
              f"Automatic pass complete: {len(tracks)} track(s) [{summary}]. "
              f"All detections redacted by default pending review.")
        set_job(pid, stage="ready", progress=1.0)
    except Exception as e:  # surfaced to the UI
        set_job(pid, stage="error", error=str(e))
        audit(pid, "system", "error", f"Processing failed: {e}")


@app.get("/api/projects/<pid>")
def project(pid):
    pdir(pid)
    meta = load_json(pid, "meta.json", {})
    with JOBS_LOCK:
        job = dict(JOBS.get(pid, {"stage": "ready", "progress": 1.0}))
    has_export = os.path.exists(os.path.join(DATA, pid, "export.mp4"))
    return jsonify({"meta": meta, "job": job, "has_export": has_export})


@app.get("/api/projects/<pid>/tracks")
def get_tracks(pid):
    pdir(pid)
    return jsonify(load_json(pid, "tracks.json", []))


@app.post("/api/projects/<pid>/tracks/<int:tid>/toggle")
def toggle_track(pid, tid):
    pdir(pid)
    tracks = load_json(pid, "tracks.json", [])
    for t in tracks:
        if t["id"] == tid:
            t["redacted"] = not t.get("redacted", True)
            save_json(pid, "tracks.json", tracks)
            state = "REDACTED" if t["redacted"] else "RESTORED (visible on export)"
            audit(pid, "reviewer", "toggle",
                  f"{t['label']} #{tid} set to {state} "
                  f"(frames {t['start']}-{t['end']}).")
            return jsonify(t)
    abort(404)


@app.delete("/api/projects/<pid>/tracks/<int:tid>")
def delete_track(pid, tid):
    pdir(pid)
    tracks = load_json(pid, "tracks.json", [])
    keep = [t for t in tracks if t["id"] != tid]
    if len(keep) == len(tracks):
        abort(404)
    gone = next(t for t in tracks if t["id"] == tid)
    save_json(pid, "tracks.json", keep)
    audit(pid, "reviewer", "delete",
          f"Deleted {gone['label']} #{tid} (marked false detection).")
    return jsonify({"ok": True})


@app.post("/api/projects/<pid>/tracks")
def add_track(pid):
    """Manual region. Body: {label, box:[x,y,w,h], frame, mode, seconds}."""
    pdir(pid)
    body = request.get_json(force=True)
    meta = load_json(pid, "meta.json", {})
    fps = meta.get("video", {}).get("fps", 30.0)
    n_total = meta.get("video", {}).get("frame_count", 10 ** 9)
    start = int(body["frame"])
    label = body.get("label", "manual")
    box = [float(v) for v in body["box"]]
    seconds = float(body.get("seconds", 3.0))
    span = max(1, int(seconds * fps))

    if body.get("mode") == "track":
        orig = os.path.join(DATA, pid, meta["original"])
        frames = pipeline.csrt_track_forward(orig, start, box, max_frames=span)
        how = f"auto-tracked (CSRT) for {len(frames)} frame(s)"
    else:
        frames = {f: box for f in range(start, min(start + span, n_total))}
        how = f"static box held for {len(frames)} frame(s)"

    tracks = load_json(pid, "tracks.json", [])
    tid = max([t["id"] for t in tracks], default=0) + 1
    keys = sorted(frames)
    tracks.append({"id": tid, "label": label, "source": "manual",
                   "redacted": True, "conf": 1.0,
                   "start": keys[0], "end": keys[-1],
                   "frames": {str(k): frames[k] for k in keys}})
    save_json(pid, "tracks.json", tracks)
    audit(pid, "reviewer", "manual-add",
          f"Added manual {label} #{tid}, {how}, frames {keys[0]}-{keys[-1]}.")
    return jsonify(tracks[-1])


@app.get("/api/projects/<pid>/audit")
def get_audit(pid):
    pdir(pid)
    return jsonify(load_json(pid, "audit.json", []))


@app.post("/api/projects/<pid>/export")
def export(pid):
    d = pdir(pid)
    style = request.get_json(force=True).get("style", "pixelate")
    meta = load_json(pid, "meta.json", {})
    tracks = load_json(pid, "tracks.json", [])
    n_on = sum(1 for t in tracks if t.get("redacted", True))
    n_off = len(tracks) - n_on
    set_job(pid, stage="exporting", progress=0.0)

    def go():
        try:
            pipeline.render_export(
                os.path.join(d, meta["original"]),
                os.path.join(d, "export.mp4"), tracks, style,
                progress_cb=lambda p: set_job(pid, progress=p))
            audit(pid, "reviewer", "export",
                  f"Disclosure copy rendered ({style}): {n_on} region(s) redacted, "
                  f"{n_off} restored by reviewer. Original footage untouched.")
            set_job(pid, stage="ready", progress=1.0)
        except Exception as e:
            set_job(pid, stage="error", error=str(e))
            audit(pid, "system", "error", f"Export failed: {e}")

    threading.Thread(target=go, daemon=True).start()
    return jsonify({"ok": True})


@app.get("/media/<pid>/<name>")
def media(pid, name):
    d = pdir(pid)
    if name not in ("proxy.mp4", "export.mp4"):
        abort(404)
    return send_from_directory(d, name, conditional=True)


@app.get("/download/<pid>/export.mp4")
def download(pid):
    d = pdir(pid)
    return send_from_directory(d, "export.mp4", as_attachment=True,
                               download_name="redacted_export.mp4")


if __name__ == "__main__":
    print("\n  Redaction Review prototype")
    print("  Open http://localhost:5000 in your browser\n")
    app.run(host="127.0.0.1", port=5000, threaded=True)
