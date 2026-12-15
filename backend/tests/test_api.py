import io

import cv2
import numpy as np
import pytest

from app import app


@pytest.fixture
def client():
    app.config["TESTING"] = True
    return app.test_client()


def jpeg_bytes() -> bytes:
    img = np.full((240, 240, 3), 245, np.uint8)
    cv2.circle(img, (120, 120), 90, (30, 140, 240), -1)
    cv2.circle(img, (100, 110), 22, (20, 40, 70), -1)
    return cv2.imencode(".jpg", img)[1].tobytes()


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.get_json()["mode"] in {"model", "heuristic"}


def test_analyze_returns_a_label(client):
    r = client.post("/api/analyze", data={"image": (io.BytesIO(jpeg_bytes()), "fruit.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 200
    body = r.get_json()
    assert body["label"] in {"Fresh", "Aging", "Spoiled"}
    assert abs(sum(body["probabilities"].values()) - 1) < 0.01
    assert body["dark_spots"]["count"] >= 1
    assert body["overlay"].startswith("data:image/jpeg;base64,")


def test_missing_file(client):
    assert client.post("/api/analyze").status_code == 400


def test_not_an_image(client):
    r = client.post("/api/analyze", data={"image": (io.BytesIO(b"hello"), "notes.txt")},
                    content_type="multipart/form-data")
    assert r.status_code == 400


def test_cors_only_allows_configured_origin(client):
    ok = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
    bad = client.get("/api/health", headers={"Origin": "https://evil.example"})
    assert ok.headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    assert "Access-Control-Allow-Origin" not in bad.headers
