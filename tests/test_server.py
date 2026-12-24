import pytest
from fastapi.testclient import TestClient

from kirinuki.models import Project, Scene
from kirinuki.server import create_app

H = {"X-Kirinuki": "1"}


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(tmp_path, start_worker=False), base_url="http://127.0.0.1:8790")


def talent(client, **k):
    return client.post("/api/talents", json={"name": "配信者", **k}, headers=H).json()["id"]


def test_other_sites_cannot_call_the_app(client):
    assert client.post("/api/talents", json={"name": "x"}).status_code == 403
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/").status_code == 200


def test_unconfirmed_talent_is_refused(client, tmp_path):
    video = tmp_path / "v.mp4"
    video.write_bytes(b"x")
    r = client.post("/api/projects", json={"talent_id": talent(client), "path": str(video)}, headers=H)
    assert r.status_code == 400 and "許可" in r.json()["error"]


def test_upload_and_create(client):
    assert client.put("/api/upload?name=a.txt", content=b"x", headers=H).status_code == 400
    up = client.put("/api/upload?name=配信 {1}.mp4", content=b"abc", headers=H).json()["upload"]
    tid = talent(client, ai="yes", source="yes")
    r = client.post("/api/projects", json={"talent_id": tid, "upload": up}, headers=H)
    p = client.get("/api/projects/" + r.json()["id"]).json()
    assert p["status"] == "queued" and "video_path" not in p
    bad = client.post("/api/projects", json={"talent_id": tid, "upload": "../talents.json"}, headers=H)
    assert bad.status_code == 400


def test_key_is_never_returned(client):
    client.post("/api/settings", json={"api_key": "sk-secret"}, headers=H)
    client.post("/api/settings", json={"api_key": " "}, headers=H)  # 空で保存しても消えない
    r = client.get("/api/state")
    assert r.json()["has_key"] and "sk-secret" not in r.text


def test_edit_after_review_needs_new_review_and_delete_keeps_original(client, tmp_path):
    video = tmp_path / "original.mp4"
    video.write_bytes(b"x")
    tid = talent(client, ai="yes", source="yes", clips="yes", monetize="yes")
    p = Project(id="a" * 12, talent_id=tid, video_path=str(video), created_at="1", duration=100, status="ready",
                rendered="draft", reviewed=True, scenes=[Scene(id="s", start=0, end=20, title="t", enabled=True)])
    client.app.state.store.save(p)
    body = dict(scenes=[dict(id="s", start=0, end=30, title="t", commentary="", enabled=True)], short=None, title="",
                captions={}, source_url="", source_title="", ended_at="", reviewed=True, rev=0)
    got = client.put("/api/projects/" + p.id, json=body, headers=H).json()
    assert got["reviewed"] is False and got["stale"] is True and got["rev"] == 1
    stale = client.put("/api/projects/" + p.id, json=body, headers=H)
    assert stale.status_code == 400 and "古く" in stale.json()["error"]
    body["rev"] = 1
    body["scenes"][0]["end"] = 500
    assert client.put("/api/projects/" + p.id, json=body, headers=H).status_code == 400
    assert client.post(f"/api/projects/{p.id}/final", headers=H).status_code == 400
    assert client.delete("/api/projects/" + p.id, headers=H).status_code == 200
    assert video.exists() and client.get("/api/projects/" + p.id).status_code == 400
