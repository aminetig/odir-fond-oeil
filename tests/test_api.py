import io
from pathlib import Path

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "models" / "odir.onnx").exists(),
                                reason="lancer d'abord python -m odir.export_onnx")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from app.main import app
    with TestClient(app) as c:
        yield c


def jpeg_bytes() -> bytes:
    images = ROOT / "data" / "images" / "preprocessed_images"
    if images.exists():
        return (images / "0_right.jpg").read_bytes()
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), (120, 40, 20)).save(buf, "JPEG")
    return buf.getvalue()


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_predict_returns_a_coherent_decision(client):
    r = client.post("/predict", files={"file": ("eye.jpg", jpeg_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert body["probabilities"][body["label"]] == max(body["probabilities"].values())
    assert abs(body["abnormal_score"] - (1 - body["probabilities"]["N"])) < 1e-3
    assert isinstance(body["refer"], bool) and body["latency_ms"] > 0


def test_same_image_same_answer(client):
    data = jpeg_bytes()
    a = client.post("/predict", files={"file": ("a.jpg", data, "image/jpeg")}).json()
    b = client.post("/predict", files={"file": ("b.jpg", data, "image/jpeg")}).json()
    assert a["probabilities"] == b["probabilities"]


def test_not_an_image_is_a_400(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"pas une image", "image/jpeg")})
    assert r.status_code == 400


def test_too_large_is_a_413(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"0" * (10 * 2**20 + 1), "image/jpeg")})
    assert r.status_code == 413
