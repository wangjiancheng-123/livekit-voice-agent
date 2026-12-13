from fastapi.testclient import TestClient

from voice.app import create_app
from voice.config import Settings


def test_origin_access_limits_and_health():
    with TestClient(create_app(Settings(access_key="local-test")), base_url="http://localhost:8000") as client:
        origin = {"origin": "http://localhost:8000"}
        authenticated = {**origin, "authorization": "Bearer local-test"}
        assert client.get("/healthz").status_code == 200
        assert client.post("/api/session", json={}).status_code == 403
        assert client.post("/api/session", json={}, headers=origin).status_code == 401
        fail = client.post("/api/session", json={"session_id": "fake", "resume_token": "wrong"},
                           headers=authenticated)
        assert fail.status_code == 403
        assert client.post("/api/session", json={"padding": "x" * 3000}, headers=authenticated).status_code == 413
        assert client.get("/api/metrics", headers=authenticated).json()["counters"]["invalid_resume"] == 1
