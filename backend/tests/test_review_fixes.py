"""Regression tests for the second security review. Every input is small or time-bounded."""
import asyncio
import json
import pickle
import sys
import time
import types

import cv2
import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import detector, imageinfo, limits, main, provenance, store
from app.config import MODEL_REGISTRY
from cv.classes import CLASSES
from scripts import dataset_stats, evaluate

client = TestClient(main.app)
MB = 1024 * 1024


def detect(data, name="a.jpg", mime="image/jpeg", **form):
    return client.post("/api/detect", files={"file": (name, data, mime)}, data=form)


def photo(w=200, h=150, progressive=False):
    img = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_PROGRESSIVE, int(progressive)])[1].tobytes()


def with_scans(extra, hide=b""):
    """A small progressive JPEG with its last scan repeated `extra` times."""
    data = photo(progressive=True)
    scan = data[data.rfind(b"\xff\xda"):-2]
    return data[:-2] + hide + scan * extra + b"\xff\xd9"


# ---------------------------------------------------------------- 1. slow images
@pytest.mark.parametrize("hide", [
    b"", b"\xff\xfe\x00\x04\xff\xd9",   # a comment containing a fake "end of image"
    b"\xff\xfe\x00\x00", b"\xff\xe1\x00\x01",   # segments with an impossible length
    b"\xff\x02\xff\xff", b"\xff\xd0", b"\xff" * 50, b"junk",
])
def test_scan_bomb_is_refused_without_decoding(monkeypatch, hide):
    bomb = with_scans(500, hide)
    monkeypatch.setattr(main.cv2, "imdecode", lambda *_: pytest.fail("image was decoded"))
    r = detect(bomb)
    assert r.status_code == 400 and "complex" in r.json()["detail"]


def test_ordinary_progressive_photos_still_work():
    assert detect(photo(progressive=True)).status_code == 200
    # Markers inside a comment or an embedded thumbnail are not scans of this picture.
    data = photo()
    note = b"\xff\xda" * 200
    data = data[:2] + b"\xff\xfe" + (len(note) + 2).to_bytes(2, "big") + note + data[2:]
    assert imageinfo.image_size(data) == (200, 150) and detect(data).status_code == 200


JUNK = [b"\xff\x00", b"\xff\xff", b"\xff\xe0\x00\x02", b"\xff\xd0", b"\x00\x01", b"\xff\xe0\x00\x00"]


@pytest.mark.parametrize("unit", JUNK)
def test_junk_headers_are_judged_quickly(unit):
    data = b"\xff\xd8" + unit * (10 * MB // len(unit))
    start = time.perf_counter()
    try:
        assert imageinfo.image_size(data) is None
    except imageinfo.TooComplexError:
        pass
    assert time.perf_counter() - start < 0.5   # took up to 2 s before the fix


def test_header_is_not_read_on_the_event_loop(monkeypatch):
    real = main.image_size

    def slow(data):
        time.sleep(0.6)
        return real(data)
    monkeypatch.setattr(main, "image_size", slow)
    bad = [b"\xff\xd8" + u * (MB // len(u)) for u in JUNK[:3]] + [with_scans(500)]

    async def scenario():
        transport = httpx.ASGITransport(app=main.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
            posts = [asyncio.create_task(c.post("/api/detect", files={"file": ("a.jpg", d, "image/jpeg")}))
                     for d in bad]
            slowest = 0.0
            while not all(p.done() for p in posts):
                start = time.perf_counter()
                assert (await c.get("/api/health")).status_code == 200
                slowest = max(slowest, time.perf_counter() - start)
                await asyncio.sleep(0.01)
            return [p.result().status_code for p in posts], slowest

    codes, slowest = asyncio.run(scenario())
    assert codes == [400] * 4
    assert slowest < 0.5, slowest


# ---------------------------------------------------------------- 2. visitor addresses
def scope(client="10.0.0.1", **headers):
    raw = [(k.replace("_", "-").encode(), v.encode())
           for k, vs in headers.items() for v in ([vs] if isinstance(vs, str) else vs)]
    return {"type": "http", "client": (client, 1), "headers": raw}


@pytest.mark.parametrize("text,expected", [
    ("192.0.2.1", "192.0.2.1"), (" 192.0.2.1:443 ", "192.0.2.1"),
    ("::ffff:192.0.2.1", "192.0.2.1"), ("[::ffff:192.0.2.1]:443", "192.0.2.1"),
    ("2001:db8::1", "2001:db8::/64"), ("[2001:db8::2]:443", "2001:db8::/64"),
    ("[2001:DB8:0:0::3]", "2001:db8::/64"), ("fe80::1%eth0", "fe80::/64"),
    ("", None), ("unknown", None), ("192.0.2.1:x", None), ("[::1]x", None), ("999.1.1.1", None),
])
def test_addresses_have_one_spelling(text, expected):
    assert limits.normalise_ip(text) == expected


def test_forwarding_headers_are_not_trusted_by_default():
    assert limits.client_key(scope(x_forwarded_for="6.6.6.6", x_real_ip="7.7.7.7")) == "10.0.0.1"
    # Uvicorn has already replaced the peer address with the forged one:
    keys = {limits.client_key(scope(f"5.5.5.{i}", x_forwarded_for=f"5.5.5.{i}")) for i in range(9)}
    assert keys == {"forwarded"}


def test_configured_header():
    key = lambda **h: limits.client_key(scope(**h), "x-real-ip")  # noqa: E731
    assert key(x_real_ip="9.9.9.9:1") == key(x_real_ip="::ffff:9.9.9.9") == "9.9.9.9"
    assert key() == key(x_real_ip="made-up") == key(x_forwarded_for="1.1.1.1") == "10.0.0.1"
    with pytest.raises(limits.AmbiguousAddress):
        key(x_real_ip=["6.6.6.6", "9.9.9.9"])


def test_duplicate_address_headers_are_refused_by_the_api():
    async def never(*_):
        pytest.fail("request was processed")
    guard = limits.RequestGuard(never, limits.RateLimiter(5), 10, "x-real-ip")
    sent = []

    async def send(message):
        sent.append(message)
    asyncio.run(guard({**scope(x_real_ip=["1.1.1.1", "2.2.2.2"]), "method": "POST"}, never, send))
    assert sent[0]["status"] == 400


# ---------------------------------------------------------------- model stand-in
RDD = {c["id"]: c["code"] for c in CLASSES}


class FakeYOLO:
    names, load_error, predict_error, loads = RDD, None, None, 0

    def __init__(self, _path):
        FakeYOLO.loads += 1
        if FakeYOLO.load_error:
            raise FakeYOLO.load_error
        self.names = FakeYOLO.names

    def predict(self, *_, **__):
        if FakeYOLO.predict_error:
            raise FakeYOLO.predict_error
        arr = lambda v: types.SimpleNamespace(cpu=lambda: types.SimpleNamespace(numpy=lambda: np.array(v)))  # noqa: E731
        boxes = types.SimpleNamespace(xyxy=arr([[10., 10., 60., 60.]]), conf=arr([.9]), cls=arr([0]))
        return [types.SimpleNamespace(names=self.names, boxes=boxes)]


@pytest.fixture
def yolo(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    monkeypatch.setattr(detector, "ultralytics_installed", lambda: True)
    path = tmp_path / "baseline.pt"
    path.write_bytes(b"stand-in weights")
    monkeypatch.setitem(MODEL_REGISTRY["baseline"], "weights", path)
    monkeypatch.setitem(MODEL_REGISTRY["improved"], "weights", tmp_path / "improved.pt")
    monkeypatch.setitem(MODEL_REGISTRY["improved"], "fallback_weights", path)
    for k, v in (("names", RDD), ("load_error", None), ("predict_error", None), ("loads", 0)):
        monkeypatch.setattr(FakeYOLO, k, v)
    detector._loaded.clear(), detector._failed.clear()
    yield FakeYOLO
    detector._loaded.clear(), detector._failed.clear()


def baseline():
    return client.get("/api/status").json()["models"][0]


# ---------------------------------------------------------------- 4. model classes
@pytest.mark.parametrize("names", [
    {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle"},
    {i: f"class{i}" for i in range(80)},
    {0: "D00", 1: "D10", 2: "D40", 3: "D20"},          # right classes, wrong order
    {0: "D00", 1: "D10", 2: "D20"}, {**RDD, 4: "D43"}, {}, None, list(RDD.values()), {"a": "D00"},
])
def test_unrelated_model_is_never_ready(yolo, names):
    yolo.names = names
    m = baseline()
    assert m["ready"] is False and "RDD2022" in m["reason"]
    body = detect(photo(), model_id="baseline").json()
    assert body["mode"] == "demo" and body["detections"] == []
    assert yolo.loads == 1          # permanent: not loaded again for the same file


@pytest.mark.parametrize("names", [RDD, {c["id"]: c["label"] for c in CLASSES},
                                   {0: "longitudinal_crack", 1: "d10", 2: "Alligator-Crack", 3: "pothole"}])
def test_rdd2022_model_is_ready(yolo, names):
    yolo.names = names
    assert baseline()["ready"] is True


# ---------------------------------------------------------------- 5. failure recovery
@pytest.mark.parametrize("error,delay", [
    (MemoryError(), "RETRY_RESOURCE_S"), (OSError("file is busy"), "RETRY_RESOURCE_S"),
    (RuntimeError("CUDA out of memory"), "RETRY_RESOURCE_S"), (RuntimeError("unclear"), "RETRY_UNKNOWN_S"),
])
def test_temporary_load_failure_recovers_by_itself(yolo, monkeypatch, error, delay):
    monkeypatch.setattr(detector, delay, 0.3)
    yolo.load_error = error
    assert baseline()["ready"] is False
    yolo.load_error = None
    assert baseline()["ready"] is False and yolo.loads == 1     # not hammered on every request
    time.sleep(0.35)
    assert baseline()["ready"] is True


@pytest.mark.parametrize("error", [pickle.UnpicklingError("bad"), EOFError()])
def test_corrupt_file_is_not_retried_until_replaced(yolo, monkeypatch, error):
    monkeypatch.setattr(detector, "RETRY_RESOURCE_S", 0)
    monkeypatch.setattr(detector, "RETRY_UNKNOWN_S", 0)
    yolo.load_error = error
    assert not baseline()["ready"] and not baseline()["ready"] and yolo.loads == 1
    yolo.load_error = None
    MODEL_REGISTRY["baseline"]["weights"].write_bytes(b"a replacement file")
    assert baseline()["ready"] is True


@pytest.mark.parametrize("error,code", [(MemoryError(), 503), (RuntimeError("out of memory"), 503),
                                        (RuntimeError("C:/private"), 500)])
def test_failed_prediction_does_not_disable_the_model(yolo, error, code):
    assert baseline()["ready"] is True
    yolo.predict_error = error
    for url in ("/api/detect", "/api/compare"):
        r = client.post(url, files={"file": ("a.jpg", photo(), "image/jpeg")})
        assert r.status_code == code and "private" not in r.text
        assert ("retry-after" in r.headers) == (code == 503)
    assert baseline()["ready"] is True
    yolo.predict_error = None
    assert detect(photo()).json()["mode"] == "model" and yolo.loads == 1


# ---------------------------------------------------------------- 3. provenance
@pytest.fixture
def results(tmp_path, monkeypatch):
    folder = tmp_path / "results"
    folder.mkdir()
    for mod in (store, evaluate):
        monkeypatch.setattr(mod, "RESULTS_DIR", folder)
    monkeypatch.setattr(evaluate, "SAMPLES_DIR", tmp_path / "samples")
    store._load_cached.cache_clear()
    yield folder
    store._load_cached.cache_clear()


def source(name):
    store._load_cached.cache_clear()
    return client.get(f"/api/data/{name}").json()["source"]


def edit(folder, name, change):
    path = folder / f"{name}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    change(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")


@pytest.fixture
def evaluated(yolo, results, tmp_path, monkeypatch):
    """Runs the real scripts/evaluate.py on two tiny made-up images with the stand-in model."""
    monkeypatch.setattr(evaluate, "RUN", {})
    for i in range(2):
        for kind in ("images", "labels"):
            (tmp_path / "data" / "India" / kind / "val").mkdir(parents=True, exist_ok=True)
        (tmp_path / "data/India/images/val" / f"{i}.jpg").write_bytes(photo())
        label = "0 0.175 0.2333 0.25 0.3333\n3 0.8 0.8 0.1 0.1\n"
        (tmp_path / "data/India/labels/val" / f"{i}.txt").write_text(label)

    def run(experiment_id):
        monkeypatch.setattr(sys, "argv", ["evaluate.py", "--data", str(tmp_path / "data"), "--train-countries",
                                          "India", "--export-failures", "2", "--experiment-id", experiment_id])
        evaluate.main()
    run("A")
    return run


EVALUATED = ("countries", "size_analysis", "experiments", "failures")


def test_evaluation_output_is_shown_and_traceable(evaluated, results):
    assert {n: source(n) for n in EVALUATED} == dict.fromkeys(EVALUATED, "experimental")
    prov = client.get("/api/data/countries").json()["meta"]["provenance"]
    assert prov["generator"] == "scripts/evaluate.py" and prov["run"]["split"] == "val"
    assert len(prov["run"]["models"]["baseline"]["sha256"]) == 64


def test_team_notes_and_deleted_cases_are_allowed(evaluated, results):
    edit(results, "experiments", lambda p: p["data"][0].update(summary="Our notes", epochs=100, batch=16))
    edit(results, "failures", lambda p: (p["data"].pop(), p["data"][0].update(
        cause="shadow", explanation="dark", suggested_fix="more data")))
    assert source("experiments") == source("failures") == "experimental"
    first = json.loads((results / "experiments.json").read_text())["meta"]["provenance"]["items"]["A-baseline"]
    evaluated("B")                  # a second run keeps the first one, its notes and its record
    after = json.loads((results / "experiments.json").read_text())
    assert [e["id"] for e in after["data"]] == ["A-baseline", "A-improved", "B-baseline", "B-improved"]
    assert after["data"][0]["summary"] == "Our notes"
    assert after["meta"]["provenance"]["items"]["A-baseline"] == first
    assert source("experiments") == "experimental"


@pytest.mark.parametrize("name,change", [
    ("experiments", lambda p: p["data"][0]["metrics"].update(map50=0.99)),
    ("experiments", lambda p: p["data"].append({**p["data"][0], "id": "typed-by-hand"})),
    ("experiments", lambda p: p["data"].append(p["data"][0])),
    ("failures", lambda p: p["data"][0].update(predictions=[])),
    ("countries", lambda p: p["data"]["countries"][0]["metrics"]["baseline"].update(recall=0.99)),
    ("countries", lambda p: p["meta"]["provenance"].update(generator="notepad")),
    ("countries", lambda p: p["meta"]["provenance"].pop("run")),
    ("size_analysis", lambda p: p["meta"].pop("provenance")),
    ("size_analysis", lambda p: p["data"].pop("models")),
    ("size_analysis", lambda p: p["meta"].update(source="dataset")),
])
def test_changed_or_untraceable_results_are_refused(evaluated, results, name, change):
    edit(results, name, change)
    assert source(name) == "demo"


def demo(name):
    return json.loads((store.DEMO_DIR / f"{name}.json").read_text(encoding="utf-8"))["data"]


def without_status(rows):
    return [{k: v for k, v in e.items() if k != "status"} for e in rows]


@pytest.mark.parametrize("name,data", [
    ("countries", None), ("countries", {}), ("experiments", []), ("dataset_stats", {"countries": []}),
    ("countries", {**demo("countries"), "note": "x"}),
    ("experiments", without_status(demo("experiments"))), ("failures", demo("failures")[:3]),
    ("samples", demo("samples")[:1]),
])
def test_empty_partial_or_demo_derived_files_are_refused(results, name, data):
    meta = {"source": "dataset" if name == "dataset_stats" else "experimental"}
    for prov in (False, True):      # even if the measurements had been fingerprinted
        if prov and name in provenance.WRITERS:
            meta["provenance"] = provenance.record(name, data, {"t": 1})
        (results / f"{name}.json").write_text(json.dumps({"meta": meta, "data": data}), encoding="utf-8")
        assert source(name) == "demo"


def test_evaluation_will_not_extend_an_untrusted_file(evaluated, results):
    edit(results, "experiments", lambda p: p["data"][0]["metrics"].update(map50=0.99))
    before = (results / "experiments.json").read_bytes()
    with pytest.raises(SystemExit, match="changed after it was generated"):
        evaluated("B")
    assert (results / "experiments.json").read_bytes() == before     # nothing overwritten


def test_dataset_statistics_script_output_is_shown(results, tmp_path, monkeypatch):
    xmls = tmp_path / "raw/India/train/annotations/xmls"
    xmls.mkdir(parents=True)
    (xmls / "a.xml").write_text(
        "<annotation><filename>a.jpg</filename><size><width>100</width><height>100</height><depth>3</depth></size>"
        "<object><name>D00</name><bndbox><xmin>1</xmin><ymin>1</ymin><xmax>50</xmax><ymax>50</ymax></bndbox>"
        "</object></annotation>")
    monkeypatch.setattr(sys, "argv", ["x", "--rdd-root", str(tmp_path / "raw"), "--out",
                                      str(results / "dataset_stats.json")])
    dataset_stats.main()
    assert source("dataset_stats") == "dataset"
