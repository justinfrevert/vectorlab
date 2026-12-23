"""Run with 'uv run lab'. Only the local browser can access this server."""

import argparse
import csv
import json
import mimetypes
import re
import threading
import traceback
from dataclasses import asdict
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from . import nlupp
from .config import DEFAULT_CONFIG, Config, load_config
from .data import parse_csv, validation_counts
from .lab import check_settings, history, train

STATIC = Path(__file__).parent / "static"
MAX_CSV_BYTES = 1024 * 1024


class Cancelled(Exception):
    pass


class Workbench:
    """One background training job, one complete session, one version at a time."""

    def __init__(self, defaults, runs=Path("runs"), models=Path("models")):
        self.defaults = defaults
        self.runs = runs
        self.models = models
        self.upload = None
        self.upload_info = None
        self.lock = threading.Lock()
        self.cancel = threading.Event()
        self.session = None
        self.version = 0
        self.job = {"busy": False}

    def select_csv(self, data):
        content = data.get("csv")
        title = data.get("name")
        if not isinstance(content, str) or len(content.encode()) > MAX_CSV_BYTES:
            raise ValueError("Choose a UTF-8 CSV of at most 1 MiB, or use the command line.")
        if not isinstance(title, str) or not title.strip() or len(title) > 255:
            raise ValueError("Expected a CSV filename.")
        dataset = parse_csv(content, Path(title).name)
        if len(dataset.names) > 50 or max(map(len, dataset.names)) > 100:
            raise ValueError("The map supports up to 50 labels of at most 100 characters each.")
        if max(map(len, dataset.texts)) > 500:
            raise ValueError("The browser supports messages up to 500 characters. Try the CLI.")
        config = dataset.settings(self.defaults, interactive=True)
        counts = dataset.counts
        # Send legal slider limits for each interactive validation size. The browser
        # uses the same allocation as the actual split, including imbalanced labels.
        limits = {
            size: min(75, 500 // len(counts), int((counts - validation_counts(counts, size)).min()))
            for size in range(len(counts), min(200, len(dataset.texts) - len(counts)) + 1)
        }
        info = {
            "config": asdict(config),
            "title": dataset.title,
            "total": len(dataset.texts),
            "labels": dataset.names,
            "limits": limits,
        }
        with self.lock:
            if self.job["busy"]:
                raise RuntimeError("Wait for the experiment to finish.")
            self.upload, self.upload_info = dataset, info
        return info

    def start(self, config, *, save=True):
        check_settings(config)
        with self.lock:
            if self.job["busy"]:
                raise RuntimeError("An experiment is already running.")
            dataset = None
            if config.dataset_id != "banking":
                dataset = self.upload
                if dataset is None or dataset.id != config.dataset_id:
                    raise ValueError("Select the original CSV again to use these settings.")
            self.cancel.clear()
            self.job = {
                "busy": True,
                "stage": "Starting",
                "percent": 0,
                "losses": [],
                "settings": asdict(config),
            }
        threading.Thread(target=self.worker, args=(config, save, dataset), daemon=True).start()

    def progress(self, stage, percent, loss=None):
        if self.cancel.is_set():
            raise Cancelled
        with self.lock:
            self.job.update(stage=stage, percent=percent)
            if loss is not None:
                self.job["losses"].append(loss)

    def worker(self, config, save, dataset=None):
        try:
            session = train(
                config, self.progress, output_dir=self.runs if save else None, dataset=dataset
            )
            with self.lock:
                self.session = session
                self.version += 1
                self.job = {"busy": False}
        except Cancelled:
            with self.lock:
                self.job = {"busy": False, "error": "Experiment stopped."}
        except Exception as exc:  # noqa: BLE001 - a worker failure must always release the UI
            traceback.print_exc()
            with self.lock:
                self.job = {"busy": False, "error": str(exc)[:400] or "Training failed."}

    def status(self):
        with self.lock:
            return {
                "version": self.version,
                "defaults": asdict(self.defaults),
                "banking_labels": nlupp.NAMES,
                "upload": self.upload_info,
                **self.job,
            }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_bytes(self, status, data, mime):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        )
        self.end_headers()
        self.wfile.write(data)

    def reply(self, status, value):
        self.send_bytes(status, json.dumps(value, allow_nan=False).encode(), "application/json")

    def local(self):
        port = self.server.server_port
        hosts = (f"localhost:{port}", f"127.0.0.1:{port}")
        host = self.headers.get("Host")
        return host in hosts and self.headers.get("Origin") in (None, f"http://{host}")

    def do_GET(self):
        if not self.local():
            return self.reply(403, {"error": "Local access only."})
        path = urlsplit(self.path).path
        lab = self.server.lab
        if path == "/api/status":
            return self.reply(200, lab.status())
        if path == "/api/result":
            with lab.lock:
                current, version = lab.session, lab.version
            if not current:
                return self.reply(409, {"error": "Model is loading."})
            return self.reply(200, {"version": version, **current.result})
        if path == "/api/history":
            return self.reply(200, history(lab.runs))
        if match := re.fullmatch(r"/api/history/(\d{8}T\d{6}\.\d{6}Z)", path):
            folder = lab.runs / match.group(1)
            if folder.is_dir() and not folder.is_symlink():
                try:
                    with (folder / "predictions.csv").open(encoding="utf8", newline="") as file:
                        return self.reply(200, list(csv.DictReader(file)))
                except FileNotFoundError:
                    pass
        if path == "/":
            path = "/index.html"
        if re.fullmatch(r"/[a-zA-Z0-9._-]+\.(html|css|js|svg|woff2)", path):
            file = STATIC / path[1:]
            if file.is_file():
                return self.send_bytes(200, file.read_bytes(), mimetypes.guess_type(path)[0])
        self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if not self.local() or self.headers.get_content_type() != "application/json":
            return self.reply(403, {"error": "Local JSON requests only."})
        lab = self.server.lab
        try:
            size = int(self.headers.get("Content-Length", 0))
            limit = 6 * MAX_CSV_BYTES + 1024 if self.path == "/api/dataset" else 8192
            if not 0 < size <= limit:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise TypeError("Expected a JSON object.")
            if self.path == "/api/dataset":
                return self.reply(200, lab.select_csv(data))
            if self.path == "/api/train":
                lab.start(Config(**data))
                return self.reply(202, lab.status())
            if self.path == "/api/cancel":
                lab.cancel.set()
                return self.reply(200, lab.status())
            if self.path in ("/api/predict", "/api/export"):
                text = data.get("text")
                if self.path == "/api/predict" and (
                    not isinstance(text, str) or not 1 <= len(text.strip()) <= 500
                ):
                    raise ValueError("Enter a message up to 500 characters long.")
                with lab.lock:
                    session, version = lab.session, lab.version
                if not session or version != data.get("version"):
                    raise RuntimeError("The model changed. Try your message again.")
                if self.path == "/api/export":
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
                    path = session.export(data.get("model"), lab.models / stamp)
                    return self.reply(201, {"path": str(path)})
                return self.reply(200, session.predict(text.strip()))
            self.reply(404, {"error": "Not found"})
        except (ValueError, TypeError) as exc:
            self.reply(400, {"error": str(exc)})
        except RuntimeError as exc:
            self.reply(409, {"error": str(exc)})
        except OSError as exc:
            self.reply(500, {"error": str(exc)})


def main():
    parser = argparse.ArgumentParser(description="Local intent classification lab")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    lab = Workbench(load_config(DEFAULT_CONFIG))
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.lab = lab
        print(f"Vector Lab at http://127.0.0.1:{server.server_port}", flush=True)
        lab.start(lab.defaults, save=False)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            lab.cancel.set()
