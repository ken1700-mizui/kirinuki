"""決めたフォルダを見張り、動画が入ったら自動で下書きを作る。

フォルダの中に配信者ごとのフォルダを用意し、どこに入れたかで配信者を見分ける。
"""
from __future__ import annotations

import logging
import os
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable

from .models import Talent, UserError
from .rights import start_blockers
from .store import Store

log = logging.getLogger("kirinuki")
VIDEO_TYPES = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".ts", ".flv", ".avi"}
QUIET = 60  # この秒数、大きさが変わらなければ、入れ終わったとみなす
EVERY = 15
RESERVED = re.compile(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", re.IGNORECASE)


def folder_name(name: str) -> str:
    """配信者の名前を、Windowsでも使えるフォルダ名にする。"""
    safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .") or "_"
    return f"_{safe}" if RESERVED.fullmatch(safe) else safe


def folders(talents: list[Talent]) -> dict[str, Talent]:
    out: dict[str, Talent] = {}
    used: set[str] = set()
    for t in talents:
        name = folder_name(t.name)
        if name.casefold() in used:
            name = f"{name}-{t.id[:4]}"
        used.add(name.casefold())
        out[name] = t
    return out


def in_use(path: Path) -> bool:
    try:
        with open(path, "rb"):
            pass
        if os.name == "nt":
            os.replace(path, path)  # ほかのソフトが書き込み中なら失敗する
        return False
    except OSError:
        return True


class Watcher:
    def __init__(self, store: Store, create: Callable[[str, Path, str, bool], str], home: Path):
        self.store, self.create, self.home = store, create, home
        self.lock = threading.Lock()
        self.sizes: dict[str, tuple[int, int, float]] = {}
        self.waiting: list[str] = []
        self.problems: list[str] = []
        self.failed: list[str] = []

    def options(self) -> dict:
        return {"on": False, "path": str(self.home), "use_ai": True, "per_day": 3, **self.store.settings().get("watch", {})}

    def view(self) -> dict:
        return {**self.options(), "today": self.today(), "waiting": self.waiting, "problems": [*self.problems, *self.failed]}

    def today(self) -> int:
        day = datetime.now().astimezone().date().isoformat()
        return sum(d == day for d in self.record().get("days", []))

    def record(self) -> dict:
        return self.store.read(self.store.root / "watch.json", {})

    def set(self, on: bool, path: str, use_ai: bool, per_day: int) -> None:
        folder = Path(path.strip().strip("\"'") or self.home).expanduser()
        if on:
            if not folder.is_absolute():
                raise UserError("フォルダの場所は、C:\\ などから始まる形で入れてください。")
            data = self.store.root.resolve()
            if folder.resolve() == data or data in folder.resolve().parents:
                raise UserError("アプリの data フォルダは使えません。別のフォルダにしてください。")
            try:
                folder.mkdir(parents=True, exist_ok=True)
                self.prepare(folder)
            except OSError as e:
                raise UserError("そのフォルダを使えません。場所を確かめてください。") from e
        self.store.save_settings(watch={"on": on, "path": str(folder), "use_ai": use_ai, "per_day": per_day})
        with self.lock:
            self.sizes, self.waiting, self.problems = {}, [], []

    def prepare(self, folder: Path) -> dict[str, Talent]:
        names = folders(self.store.talents())
        for name in names:
            (folder / name).mkdir(exist_ok=True)
        return names

    def start(self) -> None:
        threading.Thread(target=self.loop, daemon=True).start()

    def loop(self) -> None:
        while True:
            try:
                self.tick(time.monotonic())
            except Exception:
                log.exception("watch")
            time.sleep(EVERY)

    def tick(self, now: float) -> None:
        with self.lock:
            self.look(now)

    def look(self, now: float) -> None:
        opt = self.options()
        waiting: list[str] = []
        problems: list[str] = []
        if opt["on"]:
            root = Path(opt["path"])
            if root.is_dir():
                try:
                    self.scan(root, opt, now, waiting, problems)
                except OSError:
                    log.exception("watch")
                    problems.append("フォルダの中を読めませんでした。")
            else:
                problems.append("見張るフォルダが見つかりません。場所を確かめてください。")
        self.waiting, self.problems = waiting, problems

    def scan(self, root: Path, opt: dict, now: float, waiting: list[str], problems: list[str]) -> None:
        names = self.prepare(root)
        only = next(iter(names.values())) if len(names) == 1 else None
        found = [(f, only) for f in self.videos(root)]
        for name, talent in names.items():
            found += [(f, talent) for f in self.videos(root / name)]
        self.misplaced(root, names, problems)
        record = self.record()
        seen = record.get("seen", {})
        # 1本ずつ頼む。止めたときや閉じたときに、頼みすぎた分の料金や、やり残しを出さない
        busy = any(p.status in ("queued", "running") for p in self.store.projects())
        sizes: dict[str, tuple[int, int, float]] = {}
        for path, talent in found:
            try:
                info = path.stat()
            except OSError:
                continue
            key = f"{info.st_size}|{info.st_mtime_ns}"  # 名前や場所を変えても、同じ動画とわかる
            if key in seen:
                continue
            if talent is None:
                problems.append(f"「{path.name}」は、配信者の名前のフォルダに入れてください。")
                continue
            if blocked := start_blockers(talent):
                problems.append(f"「{path.name}」は作れません。{' '.join(blocked)}")
                continue
            last = self.sizes.get(key)
            since = last[2] if last and last[:2] == (info.st_size, info.st_mtime_ns) else now
            sizes[key] = (info.st_size, info.st_mtime_ns, since)
            if not info.st_size or now - since < QUIET or busy or self.today() >= opt["per_day"] or in_use(path):
                waiting.append(path.name)
                continue
            seen[key] = path.name
            days = [*record.get("days", []), datetime.now().astimezone().date().isoformat()][-100:]
            record = {"seen": seen, "days": days}
            busy = True
            # 記録できないまま始めると、同じ動画に何度も料金がかかる。必ず先に書く
            try:
                self.store.write(self.store.root / "watch.json", record)
            except OSError:
                log.exception("watch")
                problems.append("記録を保存できないため、作り始めていません。空き容量を確かめてください。")
                break
            try:
                self.create(talent.id, path, path.stem, opt["use_ai"])
            except Exception:
                log.exception("watch")
                self.failed.append(f"「{path.name}」を始められませんでした。「動画を入れる」から作ってください。")
        self.sizes = sizes

    def misplaced(self, root: Path, names: dict[str, Talent], problems: list[str]) -> None:
        known = {n.casefold() for n in names}
        for d in sorted(f for f in root.iterdir() if f.is_dir() and not f.name.startswith(".")):
            if d.name.casefold() not in known:
                if self.videos(d):
                    problems.append(f"「{d.name}」は登録した配信者の名前と違うので、中の動画を見ていません。")
                continue
            for inner in sorted(f for f in d.iterdir() if f.is_dir() and not f.name.startswith(".")):
                if self.videos(inner):
                    problems.append(f"「{d.name}」の中の「{inner.name}」にある動画は見ていません。「{d.name}」に直接入れてください。")

    @staticmethod
    def videos(folder: Path) -> list[Path]:
        return sorted(f for f in folder.iterdir()
                      if f.suffix.lower() in VIDEO_TYPES and not f.name.startswith(".") and f.is_file())
