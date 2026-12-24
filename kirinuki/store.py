from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Callable

from .models import Project, Segment, Talent, UserError

ID = re.compile(r"[0-9a-f]{12}")


def new_id() -> str:
    return uuid.uuid4().hex[:12]


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.lock = threading.RLock()
        (self.root / "projects").mkdir(parents=True, exist_ok=True)
        (self.root / "uploads").mkdir(exist_ok=True)

    # 途中で電源が切れても壊れないよう、別名で書いてから置きかえる
    def write(self, path: Path, value: Any, private: bool = False) -> None:
        with self.lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600 if private else 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(value, f, ensure_ascii=False, indent=1)
            os.replace(tmp, path)

    def read(self, path: Path, default: Any) -> Any:
        with self.lock:
            if not path.exists():
                return default
            return json.loads(path.read_text(encoding="utf-8"))

    def dir(self, pid: str) -> Path:
        if not ID.fullmatch(pid):
            raise UserError("その切り抜きは見つかりません。")
        return self.root / "projects" / pid

    def project(self, pid: str) -> Project:
        data = self.read(self.dir(pid) / "project.json", None)
        if data is None:
            raise UserError("その切り抜きは見つかりません。")
        return Project(**data)

    def save(self, p: Project) -> None:
        self.write(self.dir(p.id) / "project.json", p.model_dump())

    def update(self, pid: str, change: Callable[[Project], None]) -> Project:
        with self.lock:
            p = self.project(pid)
            change(p)
            self.save(p)
            return p

    def projects(self) -> list[Project]:
        found = [Project(**self.read(f, None)) for f in (self.root / "projects").glob("*/project.json")]
        return sorted(found, key=lambda p: p.created_at, reverse=True)

    def recover(self) -> None:
        """前回の終了で止まった作業を「中断」にする。"""
        for p in self.projects():
            if p.status in ("queued", "running"):
                p.status, p.error = "error", "アプリが閉じられたため中断しました。「やり直す」で続きから始められます。"
                self.save(p)
        # 作業中に閉じると、作りかけの動画や、写し途中のファイルが残る
        for d in (self.root / "projects").glob("*/tmp*"):
            if d.is_dir():
                shutil.rmtree(d, ignore_errors=True)
        used = {Path(p.video_path).name for p in self.projects()}
        for f in (self.root / "uploads").iterdir():
            if f.name not in used:
                try:
                    f.unlink()
                except OSError:
                    pass

    def segments(self, pid: str) -> list[Segment]:
        return [Segment(**s) for s in self.read(self.dir(pid) / "transcript.json", [])]

    def talents(self) -> list[Talent]:
        return [Talent(**t) for t in self.read(self.root / "talents.json", [])]

    def talent(self, tid: str) -> Talent:
        for t in self.talents():
            if t.id == tid:
                return t
        raise UserError("配信者が登録されていません。")

    def save_talent(self, talent: Talent) -> None:
        with self.lock:
            rest = [t for t in self.talents() if t.id != talent.id]
            self.write(self.root / "talents.json", [t.model_dump() for t in [*rest, talent]])

    def settings(self) -> dict:
        return self.read(self.root / "settings.json", {})

    def save_settings(self, **values: Any) -> None:
        with self.lock:
            self.write(self.root / "settings.json", {**self.settings(), **values}, private=True)
