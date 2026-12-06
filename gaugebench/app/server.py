from __future__ import annotations

import json
import mimetypes
import tempfile
import time
from email.parser import BytesParser
from email.policy import default as email_policy
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

from gaugebench.analysis.taxonomy import classify_error
from gaugebench.gen.tasks import (
    generate_t1_item,
    generate_t2_item,
    generate_t3_item,
    generate_t4_item,
    generate_t5_item,
)
from gaugebench.solver.hybrid_cv import solve_item_from_pixels

_GENERATORS = {
    "T1": generate_t1_item,
    "T2": generate_t2_item,
    "T3": generate_t3_item,
    "T4": generate_t4_item,
    "T5": generate_t5_item,
}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _safe_under(base: Path, rel: str) -> Path | None:
    clean = unquote(rel).lstrip("/\\")
    if not clean:
        return None
    base_resolved = base.resolve()
    target = (base_resolved / clean).resolve()
    try:
        if not target.is_relative_to(base_resolved):
            return None
    except ValueError:
        return None
    return target if target.is_file() else None


def _resolve_sample_image(samples_dir: Path, raw_path: str) -> Path | None:
    rel = raw_path.strip()
    for prefix in ("/static/", "static/", "/samples/", "samples/"):
        if rel.startswith(prefix):
            rel = rel[len(prefix) :]
            break
    return _safe_under(samples_dir, rel)


def _parse_multipart(
    content_type: str, body: bytes
) -> tuple[dict[str, str], list[tuple[str, bytes]]]:
    header = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = BytesParser(policy=email_policy).parsebytes(header + body)
    fields: dict[str, str] = {}
    files: list[tuple[str, bytes]] = []
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename:
            files.append((Path(filename).name or "upload.png", payload))
        elif name:
            fields[str(name)] = payload.decode("utf-8", errors="replace")
    return fields, files


def _build_tasks_payload(samples_dir: Path) -> list[dict[str, Any]]:
    return _read_jsonl(samples_dir / "tasks.jsonl")


def _build_predictions_payload(samples_dir: Path) -> list[dict[str, Any]]:
    tasks = _read_jsonl(samples_dir / "tasks.jsonl")
    items_by_id = {it["id"]: it for it in tasks}
    preds = _read_jsonl(samples_dir / "predictions.jsonl")
    enriched: list[dict[str, Any]] = []
    for rec in preds:
        row = dict(rec)
        if row.get("correct") is False and not row.get("error_tag"):
            it = items_by_id.get(row.get("id", ""))
            if it is not None:
                tag = classify_error(it, row)
                if tag:
                    row["error_tag"] = tag
        enriched.append(row)
    return enriched


def _build_validation_payload(samples_dir: Path) -> dict[str, Any]:
    path = samples_dir / "validation_report.json"
    if not path.exists():
        return {}
    report = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(report.get("rejected_examples"), list):
        norm_rejected: list[dict[str, Any]] = []
        for entry in report["rejected_examples"]:
            if isinstance(entry, dict):
                copy = dict(entry)
                raw_p = str(copy.get("image_path") or copy.get("path") or "")
                if raw_p:
                    copy["image_path"] = f"rejected/{Path(raw_p).name}"
                norm_rejected.append(copy)
        report["rejected_examples"] = norm_rejected
    return report


class GaugeBenchHTTPHandler(BaseHTTPRequestHandler):
    """Serves the React frontend bundle, /static dataset files, and /api endpoints."""

    def __init__(
        self,
        *args: Any,
        samples_dir: Path,
        frontend_dist_dir: Path,
        **kwargs: Any,
    ) -> None:
        self.samples_dir = samples_dir
        self.frontend_dist_dir = frontend_dist_dir
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_cors(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path) -> None:
        ctype, _ = mimetypes.guess_type(str(file_path))
        if not ctype:
            ctype = "application/octet-stream"
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self._send_cors()
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_cors()
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path

        if path == "/api/health":
            self._send_json({"status": "ok"})
            return
        if path == "/api/tasks":
            self._send_json(_build_tasks_payload(self.samples_dir))
            return
        if path == "/api/predictions":
            self._send_json(_build_predictions_payload(self.samples_dir))
            return
        if path == "/api/validation":
            payload = _build_validation_payload(self.samples_dir)
            if not payload:
                self._send_json({"error": "validation_report.json not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_json(payload)
            return

        if path.startswith("/static/"):
            target = _safe_under(self.samples_dir, path[len("/static/") :])
            if target is None:
                self._send_json({"error": "static file not found"}, HTTPStatus.NOT_FOUND)
                return
            self._send_file(target)
            return

        if not self.frontend_dist_dir.exists():
            self._send_json(
                {
                    "error": (
                        "Frontend build not found in frontend/dist. "
                        "Run `npm install` and `npm run build` inside frontend/."
                    )
                },
                HTTPStatus.NOT_FOUND,
            )
            return

        rel = path.lstrip("/") or "index.html"
        target = _safe_under(self.frontend_dist_dir, rel)
        if target is None:
            target = _safe_under(self.frontend_dist_dir, "index.html")
        if target is None:
            self._send_json({"error": "index.html not found"}, HTTPStatus.NOT_FOUND)
            return
        self._send_file(target)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length") or "0")
        except ValueError:
            self._send_json({"error": "invalid Content-Length"}, HTTPStatus.BAD_REQUEST)
            return
        raw_body = self.rfile.read(length) if length > 0 else b""

        if path == "/api/generate":
            self._handle_generate(raw_body)
            return
        if path == "/api/predict":
            self._handle_predict(raw_body)
            return
        self._send_json({"error": f"unknown endpoint {path}"}, HTTPStatus.NOT_FOUND)

    def _handle_generate(self, raw_body: bytes) -> None:
        try:
            req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
        except json.JSONDecodeError:
            self._send_json({"error": "invalid JSON body"}, HTTPStatus.BAD_REQUEST)
            return

        task_type = str(req.get("task_type", "T1")).upper()
        gen_fn = _GENERATORS.get(task_type)
        if gen_fn is None:
            self._send_json(
                {"error": f"live generation supports T1-T5, got {task_type}"},
                HTTPStatus.BAD_REQUEST,
            )
            return

        difficulty = max(1, min(5, int(req.get("difficulty", 3))))
        seed = int(req.get("seed", 42))
        occluded_tip = bool(req.get("occluded_tip", False))

        live_dir = self.samples_dir / "live_generated"
        item_id = f"LIVE_{task_type}_d{difficulty}_s{seed}_{'occ' if occluded_tip else 'vis'}"
        item = gen_fn(item_id, difficulty, seed, live_dir, occluded_tip=occluded_tip)
        rel_paths = [f"live_generated/{rel}" for rel in item["image_paths"]]
        self._send_json(
            {
                "id": item["id"],
                "task_type": item["task_type"],
                "difficulty": item["difficulty"],
                "question": item["question"],
                "image_paths": rel_paths,
                "image_path": rel_paths[0],
                "image_url": f"/static/{rel_paths[0]}",
                "answer": item["answer"],
                "ground_truth": item["answer"],
                "tolerance": item.get("tolerance"),
            }
        )

    def _handle_predict(self, raw_body: bytes) -> None:
        ctype = self.headers.get("Content-Type", "")
        t0 = time.perf_counter()

        if "multipart/form-data" in ctype:
            fields, uploaded = _parse_multipart(ctype, raw_body)
            task_type = str(fields.get("task_type", "T1")).upper()
            question = str(fields.get("question", "")).strip()
            if not uploaded:
                self._send_json({"error": "no image file uploaded"}, HTTPStatus.BAD_REQUEST)
                return
            if task_type == "T6" and len(uploaded) != 2:
                self._send_json(
                    {"error": "T6 requires two timestamp-ordered images"},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            with tempfile.TemporaryDirectory() as tmp:
                tmp_dir = Path(tmp)
                img_paths: list[Path] = []
                for idx, (fname, data) in enumerate(uploaded):
                    suffix = Path(fname).suffix or ".png"
                    p = tmp_dir / f"input_{idx}{suffix}"
                    p.write_bytes(data)
                    img_paths.append(p)
                res = solve_item_from_pixels(img_paths, question, task_type)
        else:
            try:
                req = json.loads(raw_body.decode("utf-8")) if raw_body else {}
            except json.JSONDecodeError:
                self._send_json({"error": "invalid JSON body"}, HTTPStatus.BAD_REQUEST)
                return
            task_type = str(req.get("task_type", "T1")).upper()
            question = str(req.get("question", "")).strip()
            raw_list = req.get("image_paths") or (
                [req["image_path"]] if req.get("image_path") else []
            )
            img_paths = []
            for p_str in raw_list:
                resolved = _resolve_sample_image(self.samples_dir, str(p_str))
                if resolved is None:
                    self._send_json(
                        {"error": f"image not found: {p_str}"},
                        HTTPStatus.NOT_FOUND,
                    )
                    return
                img_paths.append(resolved)
            if not img_paths:
                self._send_json({"error": "missing image_paths"}, HTTPStatus.BAD_REQUEST)
                return
            res = solve_item_from_pixels(img_paths, question, task_type)

        latency_s = round(time.perf_counter() - t0, 4)
        self._send_json(
            {
                "answer": res["answer"],
                "confidence": res.get("confidence", 0.85),
                "latency_s": latency_s,
                "reason": "Solved from raw image pixels via ellipse rectification and annulus OCR.",
            }
        )


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    samples_dir: Path | None = None,
    frontend_dist_dir: Path | None = None,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for GaugeBench web UI and API."""
    root = Path(__file__).resolve().parent.parent.parent
    s_dir = (samples_dir or (root / "samples")).resolve()
    f_dir = (frontend_dist_dir or (root / "frontend" / "dist")).resolve()
    handler = partial(GaugeBenchHTTPHandler, samples_dir=s_dir, frontend_dist_dir=f_dir)
    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), handler)


def serve_web(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the blocking GaugeBench web API and frontend server."""
    server = create_server(host=host, port=port)
    try:
        server.serve_forever()
    finally:
        server.server_close()
