"""フォルダの見張り。入れかけの動画を使わないこと、同じ動画を二度作らないことを確かめる。"""
import pytest
from fastapi.testclient import TestClient

from kirinuki import watch
from kirinuki.models import Talent
from kirinuki.server import create_app

H = {"X-Kirinuki": "1"}


@pytest.fixture
def app(tmp_path):
    return create_app(tmp_path / "data", start_worker=False)


@pytest.fixture
def client(app):
    return TestClient(app, base_url="http://127.0.0.1:8790")


def on(client, folder, **k):
    return client.post("/api/watch", json={"on": True, "path": str(folder), **k}, headers=H)


def names(client):
    return sorted(p["title"] for p in client.get("/api/state").json()["projects"])


def test_new_video_becomes_one_draft(app, client, tmp_path):
    for t in (Talent(id="a" * 12, name="甲/乙"), Talent(id="b" * 12, name="丙")):
        app.state.store.save_talent(t)
    box, w = tmp_path / "箱", app.state.watcher
    assert on(client, box).status_code == 200
    video = box / "甲_乙" / "雑談 {1}.mp4"
    video.write_bytes(b"a")
    w.tick(0)
    video.write_bytes(b"ab")  # まだ書き込み中
    w.tick(70)
    assert names(client) == [] and w.waiting == ["雑談 {1}.mp4"]
    w.tick(131)
    w.tick(300)
    assert names(client) == ["雑談 {1}"]
    p = app.state.store.projects()[0]
    assert p.talent_id == "a" * 12 and p.video_path == str(video.resolve()) and p.status == "queued"
    app.state.store.update(p.id, lambda q: setattr(q, "status", "ready"))
    assert client.delete(f"/api/projects/{p.id}", headers=H).status_code == 200
    again = create_app(tmp_path / "data", start_worker=False).state.watcher  # 消しても、開き直しても、作り直さない
    again.tick(0)
    again.tick(500)
    assert names(client) == [] and video.exists()


def test_daily_limit_and_problems_are_shown(app, client, tmp_path):
    for t in (Talent(id="a" * 12, name="甲"), Talent(id="b" * 12, name="乙", ai="no")):
        app.state.store.save_talent(t)
    box, w = tmp_path / "箱", app.state.watcher
    on(client, box, per_day=2)
    for i in range(3):
        (box / "甲" / f"{i}.mp4").write_bytes(b"x")
    (box / "甲" / "メモ.txt").write_bytes(b"x")
    (box / "だれ.mp4").write_bytes(b"x")
    (box / "乙" / "だめ.mp4").write_bytes(b"x")
    w.tick(0)
    w.tick(100)
    w.tick(200)
    assert names(client) == ["0"]  # 作り終わるまで次を頼まない
    p = app.state.store.projects()[0]
    app.state.store.update(p.id, lambda q: setattr(q, "status", "ready"))
    w.tick(300)
    app.state.store.update(app.state.store.projects()[0].id, lambda q: setattr(q, "status", "ready"))
    w.tick(400)
    state = client.get("/api/state").json()["watch"]
    assert names(client) == ["0", "1"] and state["today"] == 2 and state["waiting"] == ["2.mp4"]
    assert "名前のフォルダ" in state["problems"][0] and "不可" in state["problems"][1]


def test_no_repeat_when_record_fails_or_file_moves(app, client, tmp_path, monkeypatch):
    store, box, w = app.state.store, tmp_path / "箱", app.state.watcher
    store.save_talent(Talent(id="a" * 12, name="甲"))
    on(client, box)
    (box / "甲" / "1.mp4").write_bytes(b"x")
    write = store.write

    def broken(path, *a, **k):
        if path.name == "watch.json":
            raise PermissionError
        write(path, *a, **k)

    monkeypatch.setattr(store, "write", broken)
    for t in (0, 100, 200, 300):
        w.tick(t)
    assert names(client) == [] and "記録" in w.problems[0]
    monkeypatch.setattr(store, "write", write)
    w.tick(400)
    w.tick(500)
    assert names(client) == ["1"]
    store.update(store.projects()[0].id, lambda q: setattr(q, "status", "ready"))
    (box / "甲" / "1.mp4").rename(box / "甲" / "改名.mp4")
    (box / "甲" / "中").mkdir()
    (box / "甲" / "中" / "2.mp4").write_bytes(b"x")
    (box / "知らない人").mkdir()
    (box / "知らない人" / "3.mp4").write_bytes(b"x")
    w.tick(600)
    w.tick(700)
    assert names(client) == ["1"] and len(w.problems) == 2


def test_off_or_missing_folder_does_nothing(app, client, tmp_path):
    app.state.store.save_talent(Talent(id="a" * 12, name="甲"))
    w = app.state.watcher
    w.tick(0)
    assert not w.home.exists()  # 使わない人のパソコンにフォルダを作らない
    assert on(client, tmp_path / "data" / "x").status_code == 400
    assert on(client, "箱").status_code == 400
    assert on(client, tmp_path / "箱", per_day=0).status_code == 422
    on(client, tmp_path / "箱")
    (tmp_path / "箱" / "甲").rmdir()
    (tmp_path / "箱").rmdir()
    w.tick(0)
    assert "見つかりません" in w.problems[0] and not (tmp_path / "箱").exists()


def test_folder_names_are_safe():
    assert [watch.folder_name(n) for n in ("..", "a:b?", "CON", "名前. ")] == ["_", "a_b_", "_CON", "名前"]
    same = [Talent(id="1" * 12, name="A"), Talent(id="2" * 12, name="a")]
    assert list(watch.folders(same)) == ["A", "a-2222"]
