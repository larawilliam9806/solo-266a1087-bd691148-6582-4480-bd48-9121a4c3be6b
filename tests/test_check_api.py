"""HTTP API tests for the difference-check endpoint and the demo page."""

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.sources import SampleSource


@pytest.fixture
def client():
    # Default demo posture: primary on real time, secondary 2 s slow.
    primary = SampleSource("127.0.0.1", 0, skew_seconds=0.0)
    secondary = SampleSource("127.0.0.1", 0, skew_seconds=-2.0)
    primary.start()
    secondary.start()
    app = create_app(
        primary_source=primary,
        secondary_source=secondary,
        start_probing=False,
    )
    with TestClient(app) as test_client:
        yield test_client


def test_page_contains_difference_check_ui(client):
    html = client.get("/").text
    assert client.get("/").status_code == 200
    assert "时差核查" in html
    assert "容许最大时差" in html
    assert "/api/difference-check" in html
    assert "发起核查" in html


def test_check_endpoint_default_posture_reports_exceeded(client):
    res = client.post("/api/difference-check", json={"tolerance_seconds": 1.0})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "exceeded"
    assert data["label"] == "两源时差超限"
    assert data["delta_high"] < -1.0
    assert data["primary"]["ok"] is True
    assert data["secondary"]["ok"] is True
    # Monotonic send/receive moments and NTP stamps are exposed.
    assert data["primary"]["sent_mono"] is not None
    assert data["primary"]["recv_mono"] is not None
    assert data["primary"]["ntp_timestamps"]["t2_server_receive"] is not None
    assert "两源时差超限" in data["message"]


def test_check_alias_route_is_accepted(client):
    res = client.post("/api/check/difference", json={"tolerance_seconds": 1.0})
    assert res.status_code == 200
    assert res.json()["status"] == "exceeded"


def test_check_pass_after_aligning_secondary(client):
    cfg = client.post(
        "/api/source/secondary",
        json={"skew_seconds": 0.0, "delay_seconds": 0.0, "stopped": False},
    )
    assert cfg.status_code == 200
    res = client.post("/api/difference-check", json={"tolerance_seconds": 0.2})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "pass", data["message"]
    assert data["delta_low"] >= -0.2
    assert data["delta_high"] <= 0.2
    assert "达标" in data["label"]


def test_check_retry_when_primary_stopped(client):
    assert client.post("/api/source/primary", json={"stopped": True}).status_code == 200
    res = client.post("/api/difference-check", json={"tolerance_seconds": 1.0})
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "retry"
    assert data["label"] == "请重测"
    assert data["delta_low"] is None
    assert data["primary"]["ok"] is False
    assert any("超时" in reason for reason in data["reasons"])


@pytest.mark.parametrize(
    "body",
    [
        {"tolerance_seconds": 0},
        {"tolerance_seconds": -0.5},
        {"tolerance_seconds": 61},
        {"tolerance_seconds": "wide"},
        {},
    ],
)
def test_check_validates_tolerance(client, body):
    res = client.post("/api/difference-check", json=body)
    assert res.status_code == 422


def test_check_does_not_disturb_gateway_state(client):
    before = client.get("/api/state").json()["gateway"]
    res = client.post("/api/difference-check", json={"tolerance_seconds": 3.0})
    assert res.status_code == 200
    assert res.json()["status"] == "pass"
    after = client.get("/api/state").json()["gateway"]
    # No calibration happened as part of the check: calibration count and
    # completed-round count are unchanged (no background prober in this fixture).
    assert after["calibrations"] == before["calibrations"]
    assert after["rounds_completed"] == before["rounds_completed"]
    # Issuance still works.
    stamp = client.get("/api/time")
    # The fixture never ran a round and start_probing=False, so the gateway is
    # uncalibrated and /api/time is 503; the check itself must not calibrate.
    assert stamp.status_code == 503
