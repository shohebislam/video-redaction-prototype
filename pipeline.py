"""
Redaction pipeline: detection, tracking, and export rendering.

Detection stack (all CPU, via OpenCV DNN / cascades):
  - Faces:  ResNet-10 SSD (Caffe) + Haar frontal-face as a supplementary pass
  - People / vehicles / screens: MobileNet-SSD (VOC 20-class)
  - Licence plates: Haar cascade (russian_plate_number - generic rectangular plates)

Tracks are built with a simple IoU tracker with gap tolerance and linear
interpolation, so a detection that flickers off for a few frames stays one
continuous redaction region.

All coordinates are stored normalised (0..1) relative to frame size, so the
same track data works on the browser proxy and the full-resolution original.
"""

import json
import os
import subprocess
import threading

import cv2
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

VOC_CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat", "bottle",
               "bus", "car", "cat", "chair", "cow", "diningtable", "dog",
               "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
               "train", "tvmonitor"]

# VOC class -> our track label
VOC_MAP = {"person": "person", "car": "vehicle", "bus": "vehicle",
           "motorbike": "vehicle", "tvmonitor": "screen"}

CONF = {"face": 0.5, "person": 0.45, "vehicle": 0.5, "screen": 0.5}


# ---------------------------------------------------------------- detection

class Detectors:
    def __init__(self):
        self.face_net = cv2.dnn.readNetFromCaffe(
            os.path.join(MODEL_DIR, "face_res10.prototxt"),
            os.path.join(MODEL_DIR, "face_res10.caffemodel"))
        self.obj_net = cv2.dnn.readNetFromCaffe(
            os.path.join(MODEL_DIR, "mobilenet_ssd.prototxt"),
            os.path.join(MODEL_DIR, "mobilenet_ssd.caffemodel"))
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.plate_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_russian_plate_number.xml")

    def detect(self, frame_bgr, enabled):
        """Return list of dicts: {label, box:[x,y,w,h] normalised, conf}."""
        H, W = frame_bgr.shape[:2]
        out = []

        if "face" in enabled:
            blob = cv2.dnn.blobFromImage(cv2.resize(frame_bgr, (300, 300)),
                                         1.0, (300, 300), (104, 177, 123))
            self.face_net.setInput(blob)
            det = self.face_net.forward()
            for i in range(det.shape[2]):
                conf = float(det[0, 0, i, 2])
                if conf < CONF["face"]:
                    continue
                x1, y1, x2, y2 = det[0, 0, i, 3:7]
                out.append(_norm_box("face", x1, y1, x2, y2, conf))
            # supplementary Haar pass (helps recall on small/frontal faces)
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            for (x, y, w, h) in self.face_cascade.detectMultiScale(
                    gray, 1.15, 5, minSize=(24, 24)):
                out.append({"label": "face", "conf": 0.5,
                            "box": [x / W, y / H, w / W, h / H]})

        wanted_voc = {v for v in ("person", "vehicle", "screen") if v in enabled}
        if wanted_voc:
            blob = cv2.dnn.blobFromImage(cv2.resize(frame_bgr, (300, 300)),
                                         0.007843, (300, 300), 127.5)
            self.obj_net.setInput(blob)
            det = self.obj_net.forward()
            for i in range(det.shape[2]):
                conf = float(det[0, 0, i, 2])
                cls = VOC_CLASSES[int(det[0, 0, i, 1])]
                label = VOC_MAP.get(cls)
                if not label or label not in wanted_voc or conf < CONF[label]:
                    continue
                x1, y1, x2, y2 = det[0, 0, i, 3:7]
                out.append(_norm_box(label, x1, y1, x2, y2, conf))

        if "plate" in enabled:
            gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
            for (x, y, w, h) in self.plate_cascade.detectMultiScale(
                    gray, 1.1, 4, minSize=(30, 10)):
                out.append({"label": "plate", "conf": 0.5,
                            "box": [x / W, y / H, w / W, h / H]})

        return _dedupe(out)


def _norm_box(label, x1, y1, x2, y2, conf):
    x1, y1 = max(0.0, float(x1)), max(0.0, float(y1))
    x2, y2 = min(1.0, float(x2)), min(1.0, float(y2))
    return {"label": label, "conf": conf,
            "box": [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]}


def _iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _dedupe(dets, thr=0.45):
    """Merge overlapping detections of the same label (keep higher conf)."""
    dets = sorted(dets, key=lambda d: -d["conf"])
    kept = []
    for d in dets:
        if any(k["label"] == d["label"] and _iou(k["box"], d["box"]) > thr
               for k in kept):
            continue
        kept.append(d)
    return kept


# ----------------------------------------------------------------- tracking

class IoUTracker:
    """Greedy IoU tracker with gap tolerance + linear interpolation."""

    def __init__(self, iou_thr=0.25, max_gap=12, min_len=2):
        self.iou_thr = iou_thr
        self.max_gap = max_gap      # frames a track survives with no match
        self.min_len = min_len      # drop tracks with fewer real hits
        self.active, self.done = [], []
        self._next_id = 1

    def update(self, frame_idx, detections):
        unmatched = list(detections)
        for tr in self.active:
            best, best_iou = None, self.iou_thr
            for d in unmatched:
                if d["label"] != tr["label"]:
                    continue
                iou = _iou(tr["last_box"], d["box"])
                if iou > best_iou:
                    best, best_iou = d, iou
            if best is not None:
                unmatched.remove(best)
                tr["frames"][frame_idx] = best["box"]
                tr["last_box"], tr["last_seen"] = best["box"], frame_idx
                tr["hits"] += 1
                tr["confs"].append(best.get("conf", 0.5))
        for d in unmatched:
            self.active.append({"id": self._next_id, "label": d["label"],
                                "frames": {frame_idx: d["box"]},
                                "last_box": d["box"], "last_seen": frame_idx,
                                "hits": 1, "confs": [d.get("conf", 0.5)]})
            self._next_id += 1
        still = []
        for tr in self.active:
            if frame_idx - tr["last_seen"] > self.max_gap:
                self.done.append(tr)
            else:
                still.append(tr)
        self.active = still

    def finish(self):
        self.done.extend(self.active)
        self.active = []
        tracks = []
        for tr in self.done:
            if tr["hits"] < self.min_len:
                continue
            frames = _interpolate(tr["frames"])
            keys = sorted(frames)
            confs = tr.get("confs", [])
            avg_conf = round(sum(confs) / len(confs), 2) if confs else 0.5
            tracks.append({
                "id": tr["id"], "label": tr["label"], "source": "auto",
                "redacted": True, "conf": avg_conf,
                "start": keys[0], "end": keys[-1],
                "frames": {str(k): frames[k] for k in keys},
            })
        tracks.sort(key=lambda t: (t["start"], t["id"]))
        for i, t in enumerate(tracks, 1):   # stable, human-friendly ids
            t["id"] = i
        return tracks


def _interpolate(frames):
    """Fill gaps between observed frames with linear interpolation."""
    keys = sorted(frames)
    full = dict(frames)
    for a, b in zip(keys, keys[1:]):
        if b - a <= 1:
            continue
        ba, bb = np.array(frames[a], float), np.array(frames[b], float)
        for f in range(a + 1, b):
            t = (f - a) / (b - a)
            full[f] = list(np.round(ba + (bb - ba) * t, 5))
    return full


# --------------------------------------------------------------- processing

def probe_video(path):
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError("Could not open video: " + path)
    info = {"fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
            "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT))}
    cap.release()
    if info["fps"] <= 1 or info["fps"] > 240:
        info["fps"] = 30.0
    return info


def make_proxy(src, dst, max_h=720):
    """Browser-playable H.264 proxy (keeps audio)."""
    vf = f"scale=-2:'min({max_h},ih)'"
    subprocess.run(["ffmpeg", "-y", "-i", src, "-vf", vf,
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    "-c:a", "aac", "-b:a", "96k", dst],
                   check=True, capture_output=True)


def run_detection(video_path, enabled, stride, detect_width,
                  progress_cb=None, cancel_flag=None):
    """Full detection+tracking pass. Returns (tracks, info)."""
    det = Detectors()
    info = probe_video(video_path)
    cap = cv2.VideoCapture(video_path)
    tracker = IoUTracker(max_gap=max(6, 3 * stride))
    idx = 0
    total = max(1, info["frame_count"])
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if cancel_flag is not None and cancel_flag.is_set():
            break
        if idx % stride == 0:
            h, w = frame.shape[:2]
            if w > detect_width:
                frame_s = cv2.resize(
                    frame, (detect_width, int(h * detect_width / w)))
            else:
                frame_s = frame
            tracker.update(idx, det.detect(frame_s, enabled))
            if progress_cb:
                progress_cb(min(0.99, idx / total))
        idx += 1
    cap.release()
    info["frame_count"] = max(info["frame_count"], idx)
    return tracker.finish(), info


def csrt_track_forward(video_path, start_frame, box_norm, max_frames=150):
    """Track a manually drawn box forward with CSRT. Returns {frame: box}."""
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    ok, frame = cap.read()
    if not ok:
        cap.release()
        return {}
    H, W = frame.shape[:2]
    x, y, w, h = box_norm
    roi = (int(x * W), int(y * H), max(4, int(w * W)), max(4, int(h * H)))
    tracker = (cv2.TrackerCSRT_create() if hasattr(cv2, "TrackerCSRT_create")
               else cv2.TrackerMIL_create())
    tracker.init(frame, roi)
    frames = {start_frame: box_norm}
    f = start_frame
    for _ in range(max_frames):
        ok, frame = cap.read()
        if not ok:
            break
        f += 1
        ok, bb = tracker.update(frame)
        if not ok:
            break
        bx, by, bw, bh = bb
        frames[f] = [max(0, bx / W), max(0, by / H),
                     min(1, bw / W), min(1, bh / H)]
    cap.release()
    return frames


# ------------------------------------------------------------------- export

def _apply_redaction(frame, box_norm, style, strength=18):
    H, W = frame.shape[:2]
    x, y, w, h = box_norm
    # small padding so hair/edges are covered
    px, py = 0.15 * w, 0.15 * h
    x1 = max(0, int((x - px / 2) * W)); y1 = max(0, int((y - py / 2) * H))
    x2 = min(W, int((x + w + px / 2) * W)); y2 = min(H, int((y + h + py / 2) * H))
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = frame[y1:y2, x1:x2]
    if style == "black":
        frame[y1:y2, x1:x2] = 0
    elif style == "blur":
        k = max(3, (min(roi.shape[:2]) // 4) | 1)
        frame[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (k, k), 0)
    else:  # pixelate (default) - irreversible downsample
        ph = max(1, roi.shape[0] // strength)
        pw = max(1, roi.shape[1] // strength)
        small = cv2.resize(roi, (pw, ph), interpolation=cv2.INTER_LINEAR)
        frame[y1:y2, x1:x2] = cv2.resize(
            small, (roi.shape[1], roi.shape[0]),
            interpolation=cv2.INTER_NEAREST)


def render_export(original, out_path, tracks, style="pixelate",
                  progress_cb=None):
    """Bake active redactions into a new H.264 file, audio passed through."""
    info = probe_video(original)
    W, H, fps = info["width"], info["height"], info["fps"]

    # frame -> list of boxes, only for tracks still flagged redacted
    per_frame = {}
    for t in tracks:
        if not t.get("redacted", True):
            continue
        for k, box in t["frames"].items():
            per_frame.setdefault(int(k), []).append(box)

    cap = cv2.VideoCapture(original)
    tmp = out_path + ".video.mp4"
    ff = subprocess.Popen(
        ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
         "-pix_fmt", "yuv420p", tmp],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
    idx, total = 0, max(1, info["frame_count"])
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        for box in per_frame.get(idx, []):
            _apply_redaction(frame, box, style)
        ff.stdin.write(frame.tobytes())
        if progress_cb and idx % 20 == 0:
            progress_cb(idx / total)
        idx += 1
    cap.release()
    ff.stdin.close()
    ff.wait()

    # mux original audio back in (if any); fall back to video-only
    r = subprocess.run(["ffmpeg", "-y", "-i", tmp, "-i", original,
                        "-map", "0:v:0", "-map", "1:a:0?",
                        "-c:v", "copy", "-c:a", "aac", "-shortest",
                        "-movflags", "+faststart", out_path],
                       capture_output=True)
    if r.returncode != 0 or not os.path.exists(out_path):
        os.replace(tmp, out_path)
    else:
        os.remove(tmp)
    if progress_cb:
        progress_cb(1.0)
