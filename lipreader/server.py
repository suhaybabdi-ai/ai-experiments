"""Local practice UI. Run with the lipreader venv: python -B server.py."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import secrets
import tempfile
import threading
import time

import av
import cv2
import numpy as np

import crop
from visibility import hidden_reasons, verdict, LIPS_STILL, UNSURE_WORD, MIN_FACE_FOUND
from lip_motion import lip_motion
import run_model

LIMIT = 60 * 1024 * 1024
FILES = ("g01.mpg", "g02.mpg") + tuple(f"p{i:02}.mp4" for i in range(1, 11))
PAGE = Path(__file__).with_name("index.html")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").digest()


def duration(path):
    with av.open(str(path)) as c:
        if c.duration:
            return round(c.duration / av.time_base, 2)
    return round(len(crop.load_frames(path)[0]) / 25, 2)


def measure(crops):
    grey = np.stack([cv2.cvtColor(x[4:92,4:92], cv2.COLOR_RGB2GRAY) for x in crops])
    if len(grey) < 2:
        return 0.
    return float(np.median(np.abs(np.diff(grey.astype(np.int16), axis=0)).mean(axis=(1,2))))


def preview(crops):
    indices = np.linspace(0, len(crops)-1, 8, dtype=int)
    strip = np.concatenate(crops[indices], axis=1)
    ok, data = cv2.imencode(".png", cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("preview failed")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


class Practice:
    def __init__(self, clips=crop.ROOT/"clips", reader=run_model, vision=crop, tmp=None):
        self.paths = {Path(n).stem: clips/n for n in FILES if (clips/n).is_file() and not (clips/n).is_symlink()}
        self.blocked = {digest(p) for p in clips.iterdir() if p.is_file() and p.name not in FILES}
        self.listing = []
        for key, path in self.paths.items():
            if digest(path) not in self.blocked:
                self.listing.append(dict(id=key, seconds=duration(path)))
        self.reader, self.vision, self.tmp = reader, vision, tmp
        self.lock = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.model = self.job = None
        self.busy = False
        self.data = {}

    def reserve(self):
        with self.lock:
            if self.busy:
                return False
            self.busy = True
            return True

    def release(self):
        with self.lock:
            self.busy = False

    def start(self, path, temporary):
        with self.lock:
            self.job = secrets.token_hex(16)
            self.data = dict(state="queued", found=0, warnings=[], preview="", text="", verdict="", words=[], guess_hidden=False,
                             per_token=None, motion=0, readable=False, reason="", seconds=0, error="")
        self.pool.submit(self.process, path, temporary)
        return self.job

    def update(self, **fields):
        with self.lock:
            self.data.update(fields)

    def process(self, path, temporary):
        start = time.monotonic()
        result = dict(state="error", error="Could not read video. Check the file, face and 30 second limit.")
        try:
            self.update(state="finding face")
            if temporary:
                with path.open("rb") as source:
                    with av.open(source, options={"format_whitelist":"mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,mpeg,mpegts"}) as media:
                        if not media.streams.video:
                            raise ValueError("no video in this file")
            frames, _ = self.vision.load_frames(path)
            detections = self.vision.detect(frames)
            self.update(state="cropping")
            mouths, report = self.vision.crop_mouths(frames, detections)
            del frames
            motion = measure(mouths)
            self.update(motion=motion, preview=preview(mouths),
                        found=report["found"], warnings=report["warnings"])
            if self.model is None:
                self.update(state="loading model")
                self.model = self.reader.load()
            self.update(state="reading")
            answer = self.reader.read(self.model, mouths)
            score = float(answer["per_token"])
            if not math.isfinite(score):
                raise ValueError("invalid score")
            words = []
            for item in answer.get("words", []):
                low = item["low"]
                if isinstance(low, bool) or not math.isfinite(low) or not isinstance(item["w"], str):
                    raise ValueError("invalid word")
                words.append(dict(w=item["w"], unsure=low < UNSURE_WORD))
            reasons = hidden_reasons(score, motion)
            decision = verdict(score, motion)
            if decision == "read" and report["found"] < MIN_FACE_FOUND:
                decision = "unsure"
            suppress = False
            if decision == "unreadable":
                busy = lip_motion(mouths)["busy"]
                if not math.isfinite(busy):
                    raise ValueError("invalid lip motion")
                suppress = busy < LIPS_STILL
            result = dict(state="done", text="" if suppress else answer["text"],
                          words=[] if suppress else words, per_token=score,
                          guess_hidden=suppress, verdict=decision,
                          readable=not reasons, reason=". ".join(reasons))
        except Exception as exc:
            if str(exc) == "no face found in this clip":
                result["error"] = "No face found in this clip."
            elif type(exc) is ValueError and str(exc).startswith(("clip is longer than ", "no video in this file", "no frames in this video", "face points are unusable")):
                result["error"] = str(exc)
            elif self.data["state"] in ("loading model", "reading"):
                result["error"] = "Local model failed. Check the installation."
        finally:
            if temporary:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    result = dict(state="error", error="Temporary file cleanup failed.")
            with self.lock:
                if result["state"] == "error":
                    result["step"] = self.data["state"]
                self.data.update(result, seconds=round(time.monotonic()-start, 2))
                self.busy = False


class Refused(Exception):
    pass


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, obj):
        html = isinstance(obj, bytes)
        body = obj if html else json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json")+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        port = self.server.server_port
        hosts = (f"localhost:{port}", f"127.0.0.1:{port}")
        host = self.headers.get("Host")
        return host in hosts and self.headers.get("Origin", "http://"+host) == "http://"+host

    def do_GET(self):
        app = self.server.app
        if not self.local():
            return self.reply(403, {"error":"local only"})
        if self.path == "/" and PAGE.is_file():
            return self.reply(200, PAGE.read_bytes())
        if self.path == "/api/clips":
            return self.reply(200, app.listing)
        with app.lock:
            if app.job and self.path == "/api/job/"+app.job:
                data = app.data.copy()
            else:
                data = None
        return self.reply(200, data) if data else self.reply(404, {"error":"not found"})

    def do_POST(self):
        app = self.server.app
        if not self.local():
            return self.reply(403, {"error":"local only"})
        if self.path != "/api/run":
            return self.reply(404, {"error":"not found"})
        sizes = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(sizes)!=1 or not sizes[0].isascii() or not sizes[0].isdigit() or len(sizes[0])>18:
            return self.reply(400, {"error":"invalid length"})
        size = int(sizes[0])
        upload = "X-Filename" in self.headers
        if size > LIMIT or (not upload and size > 4096):
            return self.reply(413, {"error":"too large"})
        if not upload and self.headers.get_content_type()!="application/json":
            return self.reply(415, {"error":"expected JSON or X-Filename"})
        if not app.reserve():
            return self.reply(409, {"error":"busy"})
        temporary = None
        handed = False
        try:
            self.connection.settimeout(30)
            if upload:
                with tempfile.NamedTemporaryFile(dir=app.tmp, suffix=".video", delete=False) as f:
                    temporary = path = Path(f.name)
                    while size:
                        block = self.rfile.read(min(size, 1024*1024))
                        if not block:
                            raise ValueError()
                        f.write(block)
                        size -= len(block)
            else:
                data = json.loads(self.rfile.read(size))
                if not isinstance(data,dict) or not isinstance(data.get("clip"),str) or data["clip"] not in app.paths:
                    raise Refused("practice clips only")
                path = app.paths[data["clip"]]
            if digest(path) in app.blocked:
                raise Refused("test clip")
            job = app.start(path, upload)
            handed = True
        except Refused as exc:
            failure = (403, {"error":str(exc)})
        except (ValueError, OSError, RecursionError):
            failure = (400, {"error":"invalid request"})
        finally:
            if not handed:
                try:
                    if temporary:
                        temporary.unlink(missing_ok=True)
                finally:
                    app.release()
        if not handed:
            return self.reply(*failure)
        self.reply(200, {"job":job})


def serve(port=8765, **kwargs):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.app = Practice(**kwargs)
    return server


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    with serve(parser.parse_args().port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            httpd.app.pool.shutdown()



