"""Loopback dashboard API for the virtual production line."""
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
from threading import Lock
from uuid import uuid4
import argparse
import base64
import json
import math
import secrets
import time

from flask import Flask, abort, g, jsonify, request, send_file, session
import numpy as np
from PIL import Image
from werkzeug.exceptions import HTTPException

from ml.data import DATA, ROOT, TYPES, camera
from ml.fixed import MACS, MODEL, REAL_MODEL, load_model
from simulation.line import Line, SORT_BINS
from simulation.rtl_runner import CLOCK_HZ, tool
from verification.check import REPORT, verify

RESULTS = ROOT / "results"
WEB = Path(__file__).with_name("web")
MODELS = {
    "synthetic": ("Synthetic defects", MODEL),
    "shotblast": ("Shot-blast quality", REAL_MODEL),
}
REPORTS = {
    "verification": REPORT, "synthesis": RESULTS / "synthesis.json",
    "metrics": RESULTS / "metrics.json", "real": RESULTS / "real-trained.json",
    "audit": RESULTS / "real-audit.json", "heldout": RESULTS / "heldout-rtl.json",
}
DOWNLOADS = {
    "waveform": RESULTS / "inspection.vcd", "verification": REPORT,
    "report": ROOT / "reports" / "FINAL_REPORT.md",
}


def read_report(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def load_catalog():
    catalog = {name: {} for name in MODELS}
    if DATA.is_file() and MODEL.is_file():
        with np.load(DATA) as dataset:
            images = dataset["test_images"]
            labels = dataset["test_labels"]
        for kind in ("clean", "scratch", "pitting", "scale"):
            i = next((i for i, row in enumerate(labels)
                      if (TYPES[int(row.max())] if row.any() else "clean") == kind), None)
            if i is not None:
                catalog["synthetic"][kind] = (f"Sheet {i+1:03} · {kind.title()}", images[i])
    if REAL_MODEL.is_file():
        manifest = read_report(RESULTS / "real-trained-splits.json") or {}
        for label in ("good", "not-good"):
            rows = [row for row in manifest.get("test", []) if row["label"] == label][:2]
            for row in rows:
                path = ROOT / "data" / "steelblastqc" / f"{row['file_id']}.png"
                if path.is_file():
                    with Image.open(path) as image:
                        catalog["shotblast"][str(row["file_id"])] = (f"{row['file']} · {label}", camera(image))
    return catalog


def encode_frame(image):
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@dataclass
class Run:
    line: Line
    model: str
    mode: str
    selected: list
    speed: float = 1.5
    accept: int = 35
    reject: int = 65
    upload: tuple | None = None
    lock: Lock = field(default_factory=Lock)
    elapsed: float = 0
    flagged: int = 0
    scored: int = 0

    def sources(self, catalog):
        sources = dict(catalog[self.model])
        if self.upload is not None:
            sources = {"upload": self.upload, **sources}
        return sources

    def feed(self, catalog):
        return [source for key, source in self.sources(catalog).items() if key in self.selected]

    def snapshot(self, catalog):
        line = self.line
        counts = line.counts
        events = line.events
        event = events[-1] if events else None
        sources = self.sources(catalog)
        feed = self.feed(catalog)
        preview = feed[0] if feed else next(iter(sources.values()), (None, None))
        label, image = (event.source, line.current_image) if event else preview
        latest = ({**asdict(event), "peak": event.peak_score, "cycles": event.cycles,
                   "sort_bin": SORT_BINS[event.decision]} if event else None)
        history = [{"sheet_id": e.sheet_id, "source": e.source, "decision": e.decision,
                    "mode": e.mode, "timestamp": e.timestamp, "cycles": e.cycles,
                    "model_name": e.model_name, "sort_bin": SORT_BINS[e.decision]}
                   for e in reversed(events[-200:])]
        return {
            "run_id": line.run_id, "running": line.running, "total": len(events), "counts": dict(counts),
            "latest": latest, "history": history, "frame": encode_frame(image) if image is not None else None,
            "frame_label": label, "sources": [{"id": key, "name": name} for key, (name, _) in sources.items()],
            "settings": {"model": self.model, "mode": self.mode, "speed": self.speed, "accept": self.accept,
                         "reject": self.reject, "selected": self.selected},
            "next_ms": round(max(0, line.due_at - time.monotonic()) * 1000),
            "flag_rate": self.flagged / self.scored if self.scored else None,
            "host_capacity": 60 * len(events) / self.elapsed if self.elapsed else None,
        }


def create_app(output_dir=RESULTS / "inspections"):
    app = Flask(__name__, static_folder=str(WEB), static_url_path="/assets")
    app.config.update(SECRET_KEY=secrets.token_bytes(32), MAX_CONTENT_LENGTH=12 * 1024 * 1024,
                      SESSION_COOKIE_SAMESITE="Strict", TRUSTED_HOSTS=["127.0.0.1", "localhost"])
    catalog = load_catalog()
    available = {key: name for key, (name, path) in MODELS.items() if path.is_file()}
    rtl = bool(tool("iverilog") and tool("vvp"))
    runs = {}
    runs_lock = Lock()
    verify_lock = Lock()

    def current_run():
        if not available:
            abort(503, description="Run the setup script to train and export the inspection model.")
        with runs_lock:
            key = session.get("run")
            if key not in runs:
                key = uuid4().hex
                session["run"] = key
                model = next(iter(available))
                runs[key] = Run(Line(output_dir=output_dir), model, "RTL" if rtl else "Software",
                                list(catalog[model]))
            return runs[key]

    @app.before_request
    def guard_writes():
        if request.method == "POST" and request.headers.get("X-SteelVision") != "dashboard":
            abort(403, description="Open the local SteelVision dashboard to operate the line.")
        if request.path.startswith("/api/"):
            g.api = True

    @app.after_request
    def response_headers(response):
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
        )
        if getattr(g, "api", False):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/state")
    def state():
        run = current_run()
        with run.lock:
            return jsonify(**run.snapshot(catalog), modes=["RTL", "Software"] if rtl else ["Software"],
                           models=available, clock_hz=CLOCK_HZ, macs=MACS)

    @app.post("/api/control")
    def control():
        run = current_run()
        data = request.get_json()
        if not isinstance(data, dict):
            abort(400, description="Invalid line command.")
        action = data.get("action")
        with run.lock:
            if action == "settings":
                model = data.get("model")
                mode = data.get("mode")
                speed, accept, reject = (data.get(key) for key in ("speed", "accept", "reject"))
                valid_numbers = all(type(value) in (int, float) and math.isfinite(value)
                                    for value in (speed, accept, reject))
                if (not isinstance(model, str) or model not in available or mode not in ("Software", "RTL")
                        or (mode == "RTL" and not rtl) or not valid_numbers or
                        not (0.5 <= speed <= 5 and 5 <= accept <= 49 and 51 <= reject <= 95)):
                    abort(400, description="Check the model, execution mode, and quality limits.")
                if model != run.model:
                    run.selected = list(catalog[model]) + (["upload"] if run.upload is not None else [])
                    run.line.cursor = 0
                run.model, run.mode, run.speed, run.accept, run.reject = model, mode, speed, accept, reject
            elif action == "sources":
                selected = data.get("selected")
                if not isinstance(selected, list) or any(
                    not isinstance(key, str) or key not in run.sources(catalog) for key in selected
                ):
                    abort(400, description="The selected camera sources are unavailable.")
                run.selected = list(dict.fromkeys(selected))
                run.line.cursor = 0
            elif action == "start":
                if not run.feed(catalog):
                    abort(400, description="Select a camera source before starting.")
                run.line.resume()
            elif action == "pause":
                run.line.pause()
            elif action == "reset":
                run.line = Line(output_dir=output_dir)
                run.elapsed = run.flagged = run.scored = 0
            else:
                abort(400, description="Unknown line command.")
            if not run.feed(catalog):
                run.line.pause()
            return jsonify(run.snapshot(catalog))

    @app.post("/api/tick")
    def tick():
        run = current_run()
        with run.lock:
            if not run.line.running:
                return jsonify(run.snapshot(catalog))
            if time.monotonic() < run.line.due_at:
                return "", 204
            name, path = MODELS[run.model]
            event = run.line.step(run.feed(catalog), run.mode, run.accept / 100, run.reject / 100,
                                  run.speed, model=load_model(path), model_name=name)
            if event:
                run.elapsed += event.wall_seconds
                peak = event.peak_score
                if peak is not None:
                    run.scored += 1
                    run.flagged += peak >= .5
            return jsonify(run.snapshot(catalog))

    @app.post("/api/upload")
    def upload():
        run = current_run()
        file = request.files.get("image")
        if not file or not file.filename:
            abort(400, description="Choose an image.")
        try:
            with Image.open(file.stream, formats=["PNG", "JPEG", "BMP", "WEBP"]) as image:
                if image.width * image.height > 24_000_000:
                    abort(400, description="Choose an image under 24 megapixels.")
                frame = camera(image)
        except (OSError, ValueError, Image.DecompressionBombError):
            abort(400, description="Choose a valid PNG, JPEG, BMP or WebP image.")
        label = file.filename.replace(chr(92), "/").rsplit("/", 1)[-1][:120]
        with run.lock:
            run.upload = (f"Upload · {label}", frame)
            run.selected = ["upload", *(key for key in run.selected if key != "upload")]
            run.line.cursor = 0
            return jsonify(run.snapshot(catalog))

    @app.get("/api/reports")
    def reports():
        with verify_lock:
            return jsonify(**{key: read_report(path) for key, path in REPORTS.items()},
                           downloads={key: path.is_file() for key, path in DOWNLOADS.items()})

    @app.post("/api/verify")
    def run_verification():
        if not rtl:
            abort(503, description="Icarus Verilog is unavailable.")
        if not verify_lock.acquire(blocking=False):
            abort(409, description="RTL verification is already running.")
        try:
            return jsonify(verify())
        except (AssertionError, OSError, RuntimeError) as exc:
            abort(500, description=str(exc))
        finally:
            verify_lock.release()

    @app.get("/api/download/<name>")
    def download(name):
        if name == "history":
            run = current_run()
            with run.lock:
                return send_file(BytesIO(run.line.csv().encode("utf-8")), mimetype="text/csv",
                                 as_attachment=True, download_name=f"steelvision-{run.line.run_id}.csv")
        path = DOWNLOADS.get(name)
        if not path or not path.is_file():
            abort(404, description="This report is unavailable.")
        return send_file(path, as_attachment=True)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8501)
    options = parser.parse_args()
    create_app().run(host="127.0.0.1", port=options.port, threaded=True)
