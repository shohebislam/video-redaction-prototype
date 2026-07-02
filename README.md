# Redaction Review — working prototype

AI-assisted body-camera footage redaction with a human in the loop.
Built for the MSE 401 capstone (Team 9, WRPS video redaction project).

Everything runs **locally** — no footage ever leaves your machine.

## What it does

1. **Upload** a video → an automatic detection pass finds faces, licence
   plates, screens (and optionally full people) in every frame and links them
   into continuous *tracks* using an IoU tracker with gap interpolation.
2. **Redact by default** — every detected region starts redacted.
3. **Review** in the browser: scrub the video with live blur previews, toggle
   any region between *redacted* and *restored*, delete false detections, or
   draw a missed region by hand (static, or auto-tracked forward with CSRT).
4. **Export** a disclosure copy — pixelation / blur / black box is baked into
   the pixels only at export. The original file is never modified.
5. **Audit trail** — every AI decision and every human action is logged with
   a timestamp (ingest, auto-detect summary, each toggle, manual adds,
   deletions, exports).

Nothing is "un-blurred," ever: redactions live as metadata (a list of
frame-ranges + boxes with on/off flags) until export, which is why restoring
a region is non-destructive and the workflow is chain-of-custody friendly.

## Setup (one time)

Requires **Python 3.10+** and **ffmpeg** on your PATH.

```bash
# ffmpeg: macOS -> brew install ffmpeg | Ubuntu -> sudo apt install ffmpeg
# Windows -> winget install ffmpeg  (or download from ffmpeg.org)

pip install -r requirements.txt
python download_models.py     # fetches the two detection models (~34 MB)
```

## Run

```bash
python app.py
# open http://localhost:5000
```

A short synthetic clip (`sample.mp4`) is included so you can try the full
flow immediately. Real body-cam-style test footage works much better with
the face detector — any MP4/MOV will do.

### Keyboard shortcuts in the review screen

space = play/pause · left/right arrows = step one frame · R = toggle the
selected region · click a box in the video or a row in the ledger to select.

## Architecture

```
Browser (static/index.html)          Flask server (app.py)
 ├ video player + canvas overlay      ├ POST /api/projects        upload + kick off job
 │  (live pixelation preview)         ├ GET  /api/projects/<id>   job status / meta
 ├ region ledger (toggle/delete)      ├ GET/POST tracks           list, toggle, add, delete
 ├ region timeline + playhead         ├ GET  audit                audit trail
 ├ draw-a-box manual regions          ├ POST export               bake redactions (background)
 └ audit trail panel                  └ /media, /download         proxy + export files

Pipeline (pipeline.py)
 ingest (ffmpeg proxy) → detect per frame → IoU track + interpolate
 → tracks.json (normalised boxes, redacted flags) → export render (ffmpeg,
   audio passed through from the original)
```

Per-project storage on disk (`data/<id>/`): `original.*` (untouched),
`proxy.mp4` (browser preview), `tracks.json`, `audit.json`, `export.mp4`.

### Detection models (all CPU, via OpenCV)

| Target            | Model                                   |
|-------------------|-----------------------------------------|
| Faces             | ResNet-10 SSD + Haar cascade (union)    |
| People / vehicles / screens | MobileNet-SSD (VOC)           |
| Licence plates    | Haar cascade                            |

These were chosen so the prototype runs anywhere with no GPU. They are
noticeably weaker than modern YOLO-class detectors — the clean upgrade path
is swapping the `Detectors` class in `pipeline.py` for an Ultralytics YOLOv8
face + plate model (the tracker, review UI, audit log, and export pipeline
all stay identical, since detections are just normalised boxes).

## Prototype limitations (be upfront about these in the report)

- **Detection accuracy** is prototype-grade: the Haar plate cascade misses
  angled/low-light plates and the face SSD struggles with profiles and small
  faces. Commercial tools get >95% by using much larger models + human review.
- **Speed**: CPU-only, roughly real-time-ish for short 720p clips at
  stride 2. Long footage needs a GPU or a queue.
- **No security layer**: no auth, encryption, CJIS-style controls, or user
  accounts — the audit log records "reviewer" rather than a named user. Those
  belong to the production design, not this demo.
- **Audit log is JSON on disk** — tamper-*evident* storage (append-only DB,
  hashing) is the production upgrade.

## Repo map

```
app.py               Flask server + API + audit logging
pipeline.py          detection, tracking, CSRT manual tracking, export render
static/index.html    the whole review UI (no build step, no external assets)
download_models.py   fetches the two model files into models/
sample.mp4           synthetic demo clip
requirements.txt
```
