from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from . import learn, rights
from .models import Permission, Piece, Project, Talent, Telop, UserError
from .pipeline import DEFAULT_WHISPER, Worker
from .store import Store, new_id
from .watch import VIDEO_TYPES, Watcher

HERE = Path(__file__).parent
LOCAL_HOST = re.compile(r"(127\.0\.0\.1|localhost)(:\d+)?")


class TalentIn(BaseModel):
    id: str = ""
    name: str = Field(min_length=1, max_length=100)
    channel_url: str = ""
    clips: Permission = "unknown"
    monetize: Permission = "unknown"
    ai: Permission = "unknown"
    source: Permission = "unknown"
    embargo_hours: float = Field(0, ge=0, le=24 * 365)
    permit_number: str = ""
    credit: str = ""
    rule_url: str = ""
    notes: str = ""


class NewProject(BaseModel):
    talent_id: str
    upload: str = ""
    path: str = ""
    source_url: str = ""
    source_title: str = ""
    ended_at: str = ""
    use_ai: bool = True


class SceneEdit(BaseModel):
    id: str
    start: float
    end: float
    title: str = Field(max_length=80)
    commentary: str = Field(max_length=200)
    enabled: bool


class ShortEdit(BaseModel):
    id: str
    enabled: bool
    dark: bool
    red: list[str] = Field(max_length=6)
    pieces: list[Piece] = Field(min_length=1, max_length=200)
    telops: list[Telop] = Field(max_length=300)


class Edit(BaseModel):
    scenes: list[SceneEdit]
    shorts: list[ShortEdit]
    title: str = Field(max_length=100)
    captions: dict[str, str]
    source_url: str
    source_title: str
    ended_at: str
    reviewed: bool
    note: str = Field(max_length=1000)
    rev: int


class Settings(BaseModel):
    api_key: str | None = None
    whisper: str | None = None


class Watch(BaseModel):
    on: bool
    path: str = ""
    use_ai: bool = True
    per_day: int = Field(3, ge=1, le=20)


class Switch(BaseModel):
    on: bool


def remove(path: Path) -> None:
    """Windowsでは再生中の動画を消せないので、閉じられるまで少し待つ。"""
    for _ in range(10):
        try:
            shutil.rmtree(path) if path.is_dir() else path.unlink(missing_ok=True)
            return
        except PermissionError:
            time.sleep(0.3)
    raise UserError("動画を開いているため消せませんでした。再生を止めて、少し待ってからもう一度押してください。")


def create_app(root: Path, start_worker: bool = True) -> FastAPI:
    store = Store(root)
    store.recover()
    worker = Worker(store)

    def start(talent_id: str, video: Path, title: str, use_ai: bool, url: str = "", ended_at: str = "") -> str:
        p = Project(id=new_id(), talent_id=talent_id, source_url=url, source_title=title, ended_at=ended_at,
                    video_path=str(video.resolve()), use_ai=use_ai, status="error",
                    created_at=datetime.now(timezone.utc).isoformat())
        store.save(p)
        worker.add(p.id, "make")
        return p.id

    watcher = Watcher(store, start, store.root.resolve().parent / "ここに動画を入れる")
    if start_worker:
        worker.start()
        watcher.start()
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.state.store, app.state.worker, app.state.watcher = store, worker, watcher

    @app.middleware("http")
    async def only_this_page(request: Request, call_next):
        # 開いている別のサイトから、このアプリを操作されるのを防ぐ
        if not LOCAL_HOST.fullmatch(request.headers.get("host", "")):
            return JSONResponse({"error": "このパソコンの画面から開いてください。"}, 403)
        if request.method not in ("GET", "HEAD") and request.headers.get("x-kirinuki") != "1":
            return JSONResponse({"error": "この操作は受け付けられません。"}, 403)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    @app.exception_handler(UserError)
    async def user_error(_: Request, e: UserError):
        return JSONResponse({"error": str(e)}, 400)

    def view(p: Project) -> dict:
        talent = store.talent(p.talent_id)
        folder = store.dir(p.id)
        size = lambda n: (folder / n).stat().st_mtime_ns if (folder / n).exists() else 0
        return {**p.model_dump(exclude={"video_path"}), "talent": talent.name,
                "blockers": rights.export_blockers(talent, p), "description": rights.description(talent, p),
                "files": {f"{a}-{b}": size(f"{a}-{b}.mp4") for a in ["long", *(f"short-{s.id}" for s in p.shorts)]
                          for b in ("draft", "final")}}

    @app.get("/")
    def page():
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/api/state")
    def state():
        settings = store.settings()
        learned = store.read(store.root / "learned.json", {})
        return {
            "talents": [{**t.model_dump(), "blocked": rights.start_blockers(t)} for t in store.talents()],
            "projects": [{"id": p.id, "title": p.source_title or "題名なし", "status": p.status, "step": p.step,
                          "progress": p.progress, "rendered": p.rendered, "created_at": p.created_at} for p in store.projects()],
            "rules": learned.get("rules", []), "learned_at": learned.get("at", ""), "learn_error": worker.learn_error,
            "notes": learn.notes(store), "watch": watcher.view(),
            "has_key": bool(settings.get("api_key")), "whisper": settings.get("whisper", DEFAULT_WHISPER),
        }

    @app.post("/api/talents")
    def save_talent(t: TalentIn):
        for url in (t.channel_url, t.rule_url):
            if url and not rights.is_url(url):
                raise UserError("URLは https:// から入れてください。")
        if t.id:
            store.talent(t.id)
        talent = Talent(**{**t.model_dump(), "id": t.id or new_id()})
        store.save_talent(talent)
        return talent

    @app.put("/api/upload")
    async def upload(name: str, request: Request):
        ext = Path(name).suffix.lower()
        if ext not in VIDEO_TYPES:
            raise UserError("動画ファイル（MP4、MOV、MKVなど）を選んでください。")
        size = int(request.headers.get("content-length") or 0)
        if shutil.disk_usage(store.root).free < size + 500e6:
            raise UserError("空き容量が足りません。不要なファイルを消してからやり直してください。")
        target = store.root / "uploads" / (new_id() + ext)
        try:
            with open(target, "wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return {"upload": target.name}

    @app.post("/api/projects")
    def create(n: NewProject):
        if blocked := rights.start_blockers(store.talent(n.talent_id)):
            raise UserError(" ".join(blocked))
        if n.upload:
            if not re.fullmatch(r"[0-9a-f]{12}\.\w+", n.upload):
                raise UserError("動画ファイルを選び直してください。")
            video = store.root / "uploads" / n.upload
        else:
            video = Path(n.path.strip().strip("\"'")).expanduser()
        if not n.upload and not n.path.strip() or not video.is_file():
            raise UserError("動画ファイルが見つかりません。")
        return {"id": start(n.talent_id, video, n.source_title, n.use_ai, n.source_url, n.ended_at)}

    @app.post("/api/watch")
    def watch(w: Watch):
        watcher.set(w.on, w.path, w.use_ai, w.per_day)
        return watcher.view()

    @app.post("/api/watch/open")
    def open_folder():
        folder = Path(watcher.options()["path"])
        if not folder.is_dir():
            raise UserError("フォルダが見つかりません。")
        if os.name == "nt":
            os.startfile(folder)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(folder)])
        return {"ok": True}

    @app.get("/api/projects/{pid}")
    def show(pid: str):
        return view(store.project(pid))

    @app.get("/api/projects/{pid}/lines")
    def lines(pid: str):
        return [{"id": s.id, "start": s.start, "end": s.end, "text": s.text} for s in store.segments(pid)]

    @app.put("/api/projects/{pid}")
    def edit(pid: str, e: Edit):
        def change(p: Project) -> None:
            if p.status in ("queued", "running"):
                raise UserError("いま作業中です。終わるまでお待ちください。")
            known = {s.id: s for s in p.scenes}
            clips = {s.id: s for s in p.shorts}
            if e.rev != p.rev or {s.id for s in e.scenes} != set(known) or len(e.scenes) != len(known) \
                    or [s.id for s in e.shorts] != list(clips):
                raise UserError("画面が古くなっています。読み込み直してください。")
            for s in e.scenes:
                if not 0 <= s.start < s.end <= p.duration + 1 or s.end - s.start < 1:
                    raise UserError(f"「{s.title}」の始まりと終わりの時刻を確かめてください。")
            for s in e.shorts:
                times = [t for x in s.pieces for t in (x.start, x.end)]
                if times != sorted(times) or times[0] < 0 or times[-1] > p.duration + 1 or any(t.end <= t.start for t in s.telops):
                    raise UserError("ショートの時刻が正しくありません。読み込み直してください。")
            p.rev += 1
            before = p.model_dump()
            p.scenes = [known[s.id].model_copy(update=s.model_dump()) for s in e.scenes]
            p.shorts = [clips[s.id].model_copy(update={k: getattr(s, k) for k in ("enabled", "dark", "red", "pieces", "telops")}) for s in e.shorts]
            p.title, p.captions = e.title, e.captions
            p.note = e.note
            p.source_url, p.source_title, p.ended_at = e.source_url, e.source_title, e.ended_at
            changed = any(before[k] != p.model_dump()[k] for k in ("scenes", "shorts", "captions"))
            # 中身を変えたら、確認のやり直しを求める
            p.reviewed = e.reviewed and not (changed and before["reviewed"])
            p.stale = p.stale or (changed and bool(p.rendered))
            p.judged = p.judged or p.reviewed or before["scenes"] != p.model_dump()["scenes"]

        saved = store.update(pid, change)
        learn.record(store, saved, store.segments(pid))
        return view(saved)

    @app.post("/api/projects/{pid}/{kind}")
    def run(pid: str, kind: str):
        p = store.project(pid)
        if kind not in ("make", "draft", "final", "repick"):
            raise UserError("その操作はできません。")
        if kind == "final" and (blocked := rights.export_blockers(store.talent(p.talent_id), p)):
            raise UserError(" ".join(blocked))
        if p.status in ("queued", "running"):
            raise UserError("いま作業中です。終わるまでお待ちください。")
        worker.add(pid, kind)
        return {"ok": True}

    @app.delete("/api/projects/{pid}")
    def delete(pid: str):
        p = store.project(pid)
        if p.status in ("queued", "running"):
            raise UserError("いま作業中です。終わるまでお待ちください。")
        folder, video = store.dir(pid), Path(p.video_path)
        # 消すのはアプリが写した動画だけ。場所を指定した元のファイルには触らない
        files = [f for f in folder.iterdir() if f.name != "project.json"]
        if video.parent == (store.root / "uploads").resolve():
            files.append(video)
        # 途中で止まっても一覧に残り、もう一度消せるよう、project.jsonは最後にする
        for f in [*files, folder / "project.json"]:
            remove(f)
        shutil.rmtree(folder, ignore_errors=True)
        return {"ok": True}

    @app.get("/api/projects/{pid}/video/{name}")
    def video(pid: str, name: str, download: bool = False):
        path = store.dir(pid) / f"{name}.mp4"
        if not re.fullmatch(r"(long|short-[0-9a-z]+)-(draft|final)", name) or not path.exists():
            raise UserError("動画がまだありません。")
        return FileResponse(path, media_type="video/mp4", filename=f"{name}.mp4" if download else None)

    @app.post("/api/settings")
    def settings(s: Settings):
        if s.api_key and s.api_key.strip():
            store.save_settings(api_key=s.api_key.strip())
        if s.whisper is not None:
            if s.whisper not in ("small", "medium", "large-v3-turbo"):
                raise UserError("文字起こしの種類を選び直してください。")
            store.save_settings(whisper=s.whisper)
        return {"ok": True}

    @app.delete("/api/notes/{rid}")
    def forget(rid: str):
        learn.forget_note(store, rid)
        return {"ok": True}

    @app.post("/api/rules/{rid}")
    def switch(rid: str, s: Switch):
        path = store.root / "learned.json"
        with store.lock:
            data = store.read(path, {})
            for r in data.get("rules", []):
                if r["id"] == rid:
                    r["on"] = s.on
            store.write(path, data)
        return {"ok": True}

    return app
