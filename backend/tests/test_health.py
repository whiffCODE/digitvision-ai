from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["name"] == settings.app_name


def test_health_endpoint():
    response = client.get("/api/v1/health")

    assert response.status_code == 200

    assert response.json() == {
        "status": "ok",
        "version": settings.app_version,
    }


def test_invalid_endpoint():
    response = client.get("/api/v1/invalid")

    assert response.status_code == 404


def test_allowed_cors_origin():
    response = client.get(
        "/api/v1/health",
        headers={
            "Origin": settings.frontend_origin,
        },
    )

    assert (
        response.headers.get("access-control-allow-origin") == settings.frontend_origin
    )


def test_disallowed_cors_origin():
    response = client.get(
        "/api/v1/health",
        headers={
            "Origin": "https://untrusted.example",
        },
    )

    assert "access-control-allow-origin" not in response.headers
