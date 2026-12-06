import json
import threading
import urllib.request
from pathlib import Path

from gaugebench.app.server import create_server


def _post_json(url: str, body: dict) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def _post_multipart(
    url: str, fields: dict[str, str], files: list[tuple[str, bytes]]
) -> tuple[int, dict]:
    boundary = "----GaugeBenchBoundary7f8e9a"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        )
    for fname, raw in files:
        chunks.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="files"; filename="{fname}"\r\n'
            f"Content-Type: image/png\r\n\r\n".encode()
            + raw
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode())
    payload = b"".join(chunks)
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status, json.loads(resp.read().decode("utf-8"))


def test_web_server_api_and_live_inference(tmp_path: Path) -> None:
    samples = tmp_path / "samples"
    (samples / "rejected").mkdir(parents=True)
    (samples / "rejected" / "rej.png").write_bytes(b"png")
    (samples / "tasks.jsonl").write_text(
        json.dumps(
            {
                "id": "T1_0000",
                "task_type": "T1",
                "difficulty": 1,
                "answer": 20.0,
                "tolerance": 5.0,
                "image_paths": [],
                "factors": {"occluded_tip": False, "minor_tick": 10.0},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (samples / "predictions.jsonl").write_text(
        json.dumps(
            {
                "id": "T1_0000",
                "task_type": "T1",
                "difficulty": 1,
                "model": "hybrid_cv",
                "condition": "standard",
                "reference": 20.0,
                "raw_answer": 99.0,
                "parsed_answer": 99.0,
                "correct": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (samples / "validation_report.json").write_text(
        json.dumps(
            {
                "passed": True,
                "total_items": 1,
                "rejected_examples": [{"image_path": "C:\\tmp\\rej.png", "reason": "low ocr"}],
            }
        ),
        encoding="utf-8",
    )

    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<html><body>GaugeBench</body></html>", encoding="utf-8")

    server = create_server(host="127.0.0.1", port=0, samples_dir=samples, frontend_dist_dir=dist)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/") as r:
            assert r.status == 200
            assert "GaugeBench" in r.read().decode("utf-8")

        with urllib.request.urlopen(f"{base}/api/validation") as r:
            val = json.loads(r.read().decode("utf-8"))
            assert val["rejected_examples"][0]["image_path"] == "rejected/rej.png"

        with urllib.request.urlopen(f"{base}/api/predictions") as r:
            preds = json.loads(r.read().decode("utf-8"))
            assert len(preds) == 1
            assert preds[0]["error_tag"] == "major_minor_confusion"

        st, gen = _post_json(
            f"{base}/api/generate",
            {"task_type": "T1", "difficulty": 1, "seed": 42, "occluded_tip": False},
        )
        assert st == 200
        assert gen["image_url"].startswith("/static/live_generated/")

        st_p, pred_json = _post_json(
            f"{base}/api/predict",
            {
                "image_paths": gen["image_paths"],
                "question": gen["question"],
                "task_type": "T1",
            },
        )
        assert st_p == 200
        assert abs(float(pred_json["answer"]) - float(gen["answer"])) <= float(gen["tolerance"])

        gen_file = samples / gen["image_paths"][0]
        st_m, pred_up = _post_multipart(
            f"{base}/api/predict",
            {"question": gen["question"], "task_type": "T1"},
            [("gauge.png", gen_file.read_bytes())],
        )
        assert st_m == 200
        assert abs(float(pred_up["answer"]) - float(gen["answer"])) <= float(gen["tolerance"])
    finally:
        server.shutdown()
        server.server_close()
