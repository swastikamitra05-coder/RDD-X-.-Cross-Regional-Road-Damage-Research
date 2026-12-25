"""Regression tests for the security review (H1-H3, M1, M2, M4)."""
import asyncio
import json
import struct
import sys
import time
import types
import zlib

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import detector, limits, main, provenance, store
from app.config import DEMO_DIR, MAX_UPLOAD_BYTES, SAMPLES_DIR
from app.imageinfo import image_size

client = TestClient(main.app)


def encode(ext, w=200, h=150, params=()):
    img = np.full((h, w, 3), 120, np.uint8)
    return cv2.imencode(ext, img, list(params))[1].tobytes()


def png_claiming(w, h):
    """A valid-looking PNG of a few bytes that claims to be w x h."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\0" * 1000)) + chunk(b"IEND", b""))


def detect(data, name="a.png", mime="image/png", **form):
    return client.post("/api/detect", files={"file": (name, data, mime)}, data=form)


# ------------------------------------------------------------------ H1 image size
@pytest.mark.parametrize("ext,params", [
    (".png", ()), (".jpg", ()), (".jpg", (cv2.IMWRITE_JPEG_PROGRESSIVE, 1)),
    (".webp", (cv2.IMWRITE_WEBP_QUALITY, 80)), (".webp", (cv2.IMWRITE_WEBP_QUALITY, 101)),
])
def test_header_size_matches_real_size(ext, params):
    assert image_size(encode(ext, 321, 123, params)) == (321, 123)


def test_bundled_samples_have_readable_headers():
    for path in SAMPLES_DIR.glob("*.jpg"):
        assert image_size(path.read_bytes()) == (960, 600), path.name


@pytest.mark.parametrize("w,h", [(60000, 60000), (6001, 100), (5900, 5900), (2**31 - 1, 2**31 - 1)])
@pytest.mark.parametrize("url", ["/api/detect", "/api/compare"])
def test_decompression_bomb_is_never_decoded(monkeypatch, url, w, h):
    def must_not_run(*_):
        raise AssertionError("image was decoded")
    monkeypatch.setattr(main.cv2, "imdecode", must_not_run)
    r = client.post(url, files={"file": ("a.png", png_claiming(w, h), "image/png")})
    assert r.status_code == 400 and f"{w}x{h}" in r.json()["detail"]


@pytest.mark.parametrize("data", [
    b"", b"not an image", b"\xff\xd8", b"\xff\xd8\xff", b"\xff\xd8\xff\xc0\x00", b"\xff" * 5000,
    b"\xff\xd8\xff\xe0\x00\x00" * 50, b"\x89PNG\r\n\x1a\n", b"RIFF\0\0\0\0WEBPVP8X",
    b"RIFF\0\0\0\0WEBP" + b"\0" * 40, png_claiming(0, 0), png_claiming(200, 200),
    encode(".jpg")[:150], encode(".bmp"),
])
def test_malformed_images_are_refused_cleanly(data):
    r = detect(data)
    assert r.status_code == 400 and isinstance(r.json()["detail"], str)


def test_ordinary_large_photo_still_works():
    assert detect(encode(".jpg", 4000, 3000), "a.jpg", "image/jpeg").status_code == 200


# ------------------------------------------------------------------ H2 misuse limits
def test_rate_limit_applies_to_image_requests_only(monkeypatch):
    monkeypatch.setattr(main.rate_limiter, "limit", 3)
    assert [detect(encode(".png")).status_code for _ in range(4)] == [200, 200, 200, 429]
    r = client.post("/api/compare", files={"file": ("a.png", encode(".png"), "image/png")},
                    headers={"origin": "http://localhost:5173"})
    assert r.status_code == 429 and "Too many requests" in r.json()["detail"]
    assert 1 <= int(r.headers["retry-after"]) <= 60
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/data/samples").status_code == 200


def test_rate_limiter_window_clients_and_memory():
    lim = limits.RateLimiter(2, window=60, max_clients=3)
    assert [lim.retry_after("a", t) for t in (0, 10, 20)] == [0, 0, 40]
    assert lim.retry_after("b", 20) == 0          # other visitors are unaffected
    assert lim.retry_after("a", 60.5) == 0        # allowed again once the window has passed
    for i in range(50):
        lim.retry_after(f"c{i}", 61)
    assert len(lim._hits) <= 3
    assert all(limits.RateLimiter(0).retry_after("a") == 0 for _ in range(100))


def test_forwarded_address_is_ignored_unless_configured():
    scope = {"type": "http", "client": ("10.0.0.1", 1), "headers": [(b"x-forwarded-for", b"1.1.1.1, 2.2.2.2")]}
    assert limits.client_key(scope) == "10.0.0.1"
    assert limits.client_key(scope, "x-forwarded-for") == "2.2.2.2"
    first, second = ({"client": (f"2001:db8::{i}", 1), "headers": []} for i in (1, 2))
    assert limits.client_key(first) == limits.client_key(second)


def test_health_stays_fast_and_queue_is_bounded(monkeypatch):
    monkeypatch.setattr(main, "jobs", limits.JobPool(workers=1, queued=1))
    real = main.decode_image

    def slow(data):
        time.sleep(1.0)
        return real(data)
    monkeypatch.setattr(main, "decode_image", slow)

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            await c.get("/api/health")
            started = time.perf_counter()
            posts = [asyncio.create_task(c.post("/api/detect", files={
                "file": ("a.png", encode(".png"), "image/png")})) for _ in range(3)]
            await asyncio.sleep(0.2)
            health = await c.get("/api/health")
            waited = time.perf_counter() - started
            codes = sorted([r.status_code for r in await asyncio.gather(*posts)])
            again = await c.post("/api/detect", files={"file": ("a.png", encode(".png"), "image/png")})
            return health.status_code, waited, codes, again.status_code

    status, waited, codes, again = asyncio.run(scenario())
    assert status == 200 and waited < 0.8, waited   # the analysis itself takes at least 1 s
    assert codes == [200, 200, 503]                 # one running, one queued, one refused
    assert again == 200                             # places are given back afterwards


# ------------------------------------------------------------------ H3 honest labels
@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "RESULTS_DIR", tmp_path)
    store._load_cached.cache_clear()
    yield lambda name, payload: (tmp_path / f"{name}.json").write_text(
        payload if isinstance(payload, str) else json.dumps(payload), encoding="utf-8")
    store._load_cached.cache_clear()


def demo(name):
    return json.loads((DEMO_DIR / f"{name}.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(store.DATASETS))
@pytest.mark.parametrize("meta", [None, {}, {"source": "demo"}, {"source": "Demo"},
                                  {"source": "experimental"}, {"source": "dataset"}])
def test_demo_data_in_results_is_never_experimental(results, name, meta):
    payload = demo(name)
    if meta is not None:
        payload["meta"] = meta      # even when the label has been changed
    results(name, payload)
    assert client.get(f"/api/data/{name}").json()["source"] == "demo"
    assert client.get("/api/status").json()["data_sources"][name] == "demo"


def test_demo_entries_mixed_into_real_results_are_refused(results):
    real = {"id": "EVAL-baseline", "status": "completed", "metrics": {}}
    results("experiments", {"meta": {"source": "experimental"}, "data": [real, demo("experiments")["data"][0]]})
    assert client.get("/api/data/experiments").json()["source"] == "demo"


def test_genuine_results_are_still_shown(results):
    entry = {"id": "EVAL-baseline", "status": "completed",
             "metrics": {"precision": .1, "recall": .1, "map50": .1}}
    stats = {"countries": [{"name": "India", "images": 1, "by_class": {"D00": 1}}]}
    for name, source, data in (("experiments", "experimental", [entry]), ("dataset_stats", "dataset", stats)):
        results(name, {"meta": {"source": source, "provenance": provenance.record(name, data, {"t": 1})},
                       "data": data})
    body = client.get("/api/data/experiments").json()
    assert body["source"] == "experimental" and body["data"] == [entry]
    assert client.get("/api/data/dataset_stats").json()["source"] == "dataset"


@pytest.mark.parametrize("text", ["{bad", "[1]", '{"meta": 5}'])
def test_broken_results_do_not_break_status(results, text):
    results("countries", text)
    r = client.get("/api/data/countries")
    assert r.status_code == 500 and r.json()["detail"] == "Dataset 'countries' is not valid JSON."
    status = client.get("/api/status")
    assert status.status_code == 200 and status.json()["data_sources"]["countries"] == "invalid"


# ------------------------------------------------------------------ M1 early size limit
def test_declared_oversize_is_refused_without_reading_the_form(monkeypatch):
    async def must_not_run(_):
        raise AssertionError("upload was processed")
    monkeypatch.setattr(main, "read_upload", must_not_run)
    r = detect(b"\0" * (MAX_UPLOAD_BYTES + 200_000))
    assert r.status_code == 413 and r.json()["detail"] == "File is larger than 10 MB."


def test_undeclared_oversize_stops_part_way():
    head = (b'--b\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\n'
            b"Content-Type: image/jpeg\r\n\r\n")
    chunks, sent = 0, []

    async def receive():
        nonlocal chunks
        chunks += 1
        body = (head if chunks == 1 else b"") + b"\0" * 1_000_000
        return {"type": "http.request", "body": body, "more_body": chunks < 100}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": "/api/detect", "raw_path": b"/api/detect", "query_string": b"",
             "root_path": "", "client": ("1.2.3.4", 1), "server": ("test", 80),
             "headers": [(b"content-type", b"multipart/form-data; boundary=b")]}
    asyncio.run(main.app(scope, receive, send))
    assert sent[0]["status"] == 413
    assert chunks <= 12          # stopped at about 10 MB of the 100 MB on offer


def test_file_just_over_the_limit_is_refused():
    assert detect(b"\0" * (MAX_UPLOAD_BYTES + 1)).status_code == 413


# ------------------------------------------------------------------ M2 sample boxes
URBAN = (SAMPLES_DIR / "sample_urban.jpg").read_bytes()


@pytest.mark.parametrize("data,sample_id", [
    (encode(".jpg"), "urban"),       # unrelated image
    (URBAN, "highway"),              # a different sample's id
    (URBAN + b"\0", "urban"),        # altered file
    (URBAN, "no-such-sample"), (URBAN, "../../x"), (URBAN, ""),
])
def test_sample_boxes_need_the_matching_image(data, sample_id):
    form = {"files": {"file": ("a.jpg", data, "image/jpeg")}, "data": {"sample_id": sample_id}}
    d = client.post("/api/detect", **form).json()
    assert d["detections"] == [] and d["ground_truth"] is None and d["illustrative"] is False
    c = client.post("/api/compare", **form).json()
    assert c["runs"] is None and c["ground_truth"] is None and c["illustrative"] is False


@pytest.mark.parametrize("sample_id", ["urban", "highway", "shadow", "hairline"])
def test_every_sample_still_works(sample_id):
    data = (SAMPLES_DIR / f"sample_{sample_id}.jpg").read_bytes()
    d = detect(data, "a.jpg", "image/jpeg", sample_id=sample_id).json()
    assert d["illustrative"] is True and d["ground_truth"]


# ------------------------------------------------------------------ M4 model status
class FakeYOLO:
    """Stands in for ultralytics.YOLO: returns no boxes, or fails on request."""
    loads = 0

    def __init__(self, path):
        FakeYOLO.loads += 1
        self.content = open(path, "rb").read()
        if self.content == b"corrupt":
            raise RuntimeError(f"cannot read C:/private/{path}")
        self.names = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}

    def predict(self, *_, **__):
        if self.content == b"loads but cannot run":
            raise RuntimeError("bad layer")
        return [types.SimpleNamespace(names={}, boxes=None)]


@pytest.fixture
def weights(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(detector, "ultralytics_installed", lambda: True)
    path = tmp_path / "baseline.pt"
    monkeypatch.setitem(detector.MODEL_REGISTRY["baseline"], "weights", path)
    monkeypatch.setitem(detector.MODEL_REGISTRY["improved"], "weights", tmp_path / "improved.pt")
    monkeypatch.setitem(detector.MODEL_REGISTRY["improved"], "fallback_weights", path)
    detector._loaded.clear()
    detector._failed.clear()
    FakeYOLO.loads = 0
    yield path
    detector._loaded.clear()
    detector._failed.clear()


@pytest.mark.parametrize("content", [b"corrupt", b"loads but cannot run"])
def test_unusable_weights_are_never_reported_as_connected(weights, content):
    weights.write_bytes(content)
    for _ in range(2):              # the same answer before and after a request
        s = client.get("/api/status").json()
        assert s["mode"] == "demo" and not any(m["ready"] for m in s["models"])
        assert "could not be loaded" in s["models"][0]["reason"]
        assert "private" not in json.dumps(s) and str(weights.parent) not in json.dumps(s)
        r = detect(encode(".png"), model_id="baseline")
        assert r.status_code == 200 and r.json()["mode"] == "demo" and r.json()["detections"] == []
    assert FakeYOLO.loads == 1      # a broken file is not retried on every request


def test_working_weights_are_loaded_once_and_replacements_are_noticed(weights):
    weights.write_bytes(b"corrupt")
    assert client.get("/api/status").json()["mode"] == "demo"
    weights.write_bytes(b"a good model")
    s = client.get("/api/status").json()
    assert s["mode"] == "model" and all(m["ready"] for m in s["models"])
    assert detect(encode(".png"), model_id="baseline").json()["mode"] == "model"
    assert FakeYOLO.loads == 2
    weights.unlink()
    assert client.get("/api/status").json()["mode"] == "demo"


def test_missing_weights_reason(weights):
    s = client.get("/api/status").json()
    assert s["mode"] == "demo" and "Weights not found" in s["models"][0]["reason"]


def test_inference_errors_hide_internal_details(weights, monkeypatch):
    weights.write_bytes(b"a good model")

    def broken(*_, **__):
        raise RuntimeError("C:/private/path")
    monkeypatch.setattr(detector, "run_inference", broken)
    r = detect(encode(".png"), model_id="baseline")
    assert r.status_code == 500 and "private" not in r.text
