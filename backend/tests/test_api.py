import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import SAMPLES_DIR
from app.main import app

client = TestClient(app)


def _jpeg(w=200, h=150):
    img = np.full((h, w, 3), 120, np.uint8)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_status():
    r = client.get("/api/status")
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] in {"demo", "model"}
    assert {m["id"] for m in body["models"]} == {"baseline", "improved"}
    assert len(body["countries"]) == 6


def test_datasets_have_source_labels():
    for name in ["countries", "size_analysis", "experiments", "failures", "samples", "dataset_stats"]:
        r = client.get(f"/api/data/{name}")
        assert r.status_code == 200, name
        assert r.json()["source"] in {"demo", "experimental", "dataset"}


def test_unknown_dataset():
    assert client.get("/api/data/secrets").status_code == 404


def test_rejects_bad_extension():
    r = client.post("/api/detect", files={"file": ("x.gif", b"GIF89a", "image/gif")})
    assert r.status_code == 415


def test_rejects_non_image_content():
    r = client.post("/api/detect", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


def test_rejects_unknown_step():
    r = client.post("/api/detect", files={"file": ("a.jpg", _jpeg(), "image/jpeg")},
                    data={"preprocessing": "magic"})
    assert r.status_code == 422


def test_detect_upload_demo_mode_has_no_invented_predictions():
    r = client.post("/api/detect", files={"file": ("a.jpg", _jpeg(), "image/jpeg")},
                    data={"preprocessing": "clahe,sharpen"})
    assert r.status_code == 200
    body = r.json()
    if body["mode"] == "demo":
        assert body["detections"] == [] and body["illustrative"] is False
    assert [s["name"] for s in body["preprocessing"]["steps"]] == ["clahe", "sharpen"]
    assert body["preprocessing"]["preview"].startswith("data:image/jpeg;base64,")


def test_detect_sample_demo_is_flagged_illustrative():
    data = (SAMPLES_DIR / "sample_urban.jpg").read_bytes()
    r = client.post("/api/detect", files={"file": ("sample_urban.jpg", data, "image/jpeg")},
                    data={"sample_id": "urban", "model_id": "baseline"})
    body = r.json()
    if body["mode"] == "demo":
        assert body["illustrative"] is True and len(body["detections"]) > 0


def test_compare_sample():
    data = (SAMPLES_DIR / "sample_hairline.jpg").read_bytes()
    r = client.post("/api/compare", files={"file": ("s.jpg", data, "image/jpeg")},
                    data={"sample_id": "hairline"})
    assert r.status_code == 200
    assert set(r.json()["runs"]) == {"baseline", "improved"}
