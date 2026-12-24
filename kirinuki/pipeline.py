from __future__ import annotations

import logging
import queue
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from . import learn, media, render, rights, selector, shorts, signals, timeline, transcribe
from .models import Project, Segment, Short, UserError
from .store import Store, new_id

log = logging.getLogger("kirinuki")
DEFAULT_WHISPER = "large-v3-turbo"


class Worker:
    """重い作業を1つずつ順番に行う。"""

    def __init__(self, store: Store):
        self.store = store
        self.jobs: queue.Queue[tuple[str, str]] = queue.Queue()
        self.learn_error = ""

    def start(self) -> None:
        threading.Thread(target=self.loop, daemon=True).start()
        threading.Thread(target=self.daily, daemon=True).start()

    def add(self, pid: str, kind: str) -> None:
        def mark(p: Project) -> None:
            if p.status in ("queued", "running"):
                raise UserError("いま作業中です。終わるまでお待ちください。")
            p.job = kind
            p.status, p.step, p.progress, p.error = "queued", "順番待ち", 0, ""

        self.store.update(pid, mark)
        self.jobs.put((pid, kind))

    def loop(self) -> None:
        while True:
            self.run(*self.jobs.get())

    def daily(self) -> None:
        while True:
            try:
                if learn.due(self.store):
                    self.jobs.put(("", "learn"))
            except Exception:
                log.exception("daily")
            time.sleep(3600)

    def run(self, pid: str, kind: str) -> None:
        if kind == "learn":
            try:
                if learn.due(self.store):
                    learn.study(self.store, self.key())
                self.learn_error = ""
            except Exception as e:
                log.exception("learn")
                self.learn_error = str(e) if isinstance(e, UserError) else "見直しに失敗しました。"
            return
        try:
            self.step(pid, "準備しています", 0)
            if kind in ("make", "repick"):
                self.make(pid, again=kind == "repick")
            self.export(pid, draft=kind != "final", base=0.88 if kind in ("make", "repick") else 0.0)
        except Exception as e:
            log.exception("job %s", pid)
            text = str(e) if isinstance(e, UserError) else f"思わぬエラーで止まりました。「やり直す」を押してください。（{str(e)[-300:]}）"
            self.store.update(pid, lambda p: self.fail(p, text))

    @staticmethod
    def fail(p: Project, text: str) -> None:
        p.status, p.error = "error", text

    def key(self) -> str:
        return self.store.settings().get("api_key", "")

    def step(self, pid: str, text: str, progress: float) -> None:
        def change(p: Project) -> None:
            p.status, p.step, p.progress = "running", text, round(progress, 3)

        self.store.update(pid, change)

    def data(self, pid: str) -> tuple[list[Segment], np.ndarray]:
        path = self.store.dir(pid) / "loudness.npy"
        if not path.exists():
            raise UserError("文字起こしがまだ終わっていません。")
        return self.store.segments(pid), np.load(path)

    def make(self, pid: str, again: bool = False) -> None:
        store, p = self.store, self.store.project(pid)
        talent, folder = store.talent(p.talent_id), store.dir(pid)
        if blocked := rights.start_blockers(talent):
            raise UserError(" ".join(blocked))
        video = Path(p.video_path)
        if not video.is_file():
            raise UserError("動画ファイルが見つかりません。移動か削除をしていないか確かめてください。")
        duration = media.probe(video)

        def set_duration(q: Project) -> None:
            q.duration = duration

        store.update(pid, set_duration)

        if not (folder / "transcript.json").exists():  # やり直しでは終わった所を使い回す
            need = duration * 32000 + 500e6
            if shutil.disk_usage(folder).free < need:
                raise UserError(f"空き容量が足りません。{need / 1e9:.1f}GB以上あけてください。")
            self.step(pid, "音声を取り出しています", 0.02)
            wav = folder / "audio.wav"
            media.extract_wav(video, wav)
            db = signals.loudness(wav)
            np.save(folder / "loudness.npy", db)
            self.step(pid, "文字起こしをしています（初回は部品の準備に時間がかかります）", 0.05)
            last = [0.0]

            def tick(x: float) -> None:
                if x - last[0] >= 0.01:
                    last[0] = x
                    self.step(pid, "文字起こしをしています", 0.05 + 0.6 * x)

            model = store.settings().get("whisper", DEFAULT_WHISPER)
            hints = [talent.name, *learn.vocabulary(store, talent.id)]
            found = transcribe.transcribe(wav, db, duration, model, hints, tick)
            store.write(folder / "transcript.json", [s.model_dump() for s in found])
            wav.unlink(missing_ok=True)

        segments, db = self.data(pid)
        if again or not (p.scenes or p.shorts):
            self.step(pid, "見どころを選んでいます", 0.67)
            quiet, _, _ = signals.levels(db)

            def long_size(a: float, b: float) -> float:
                return timeline.length(timeline.tighten(a, b, segments, db, quiet))

            def short_size(a: float, b: float) -> float:
                return timeline.length(timeline.tighten(a, b, segments, db, quiet, 0.7, 0.2))

            made: list[Short] = []
            if again or p.use_ai:
                notes = [n["text"] for n in learn.notes(store)]
                got = selector.with_claude(segments, db, p.source_title, talent.name, learn.rules(store), notes, self.key())
                made, paid = self.shorts(pid, p, segments, db, talent.name, notes)
                got.cost += paid
            else:
                got, made = selector.without_ai(segments, db, p.source_title or talent.name, short_size)
            if not got.scenes and not made:
                store.update(pid, lambda q: setattr(q, "cost_usd", q.cost_usd + got.cost))
                raise UserError("使えそうな場面が見つかりませんでした。別の動画で試してください。")
            selector.choose_draft(got.scenes, long_size)

            def fill(q: Project) -> None:
                q.scenes, q.shorts, q.titles = got.scenes, made, got.titles
                q.title = got.titles[0] if got.titles else ""
                q.cost_usd += got.cost
                q.use_ai = q.use_ai or again
                q.round, q.note, q.judged, q.reviewed = new_id(), "", False, False
                q.job = "draft"  # この後で止まっても、やり直しでは選び直さず、動画だけを作る

            store.update(pid, fill)

    def shorts(self, pid: str, p: Project, segments: list[Segment], db: np.ndarray, talent: str,
               notes: list[str]) -> tuple[list[Short], float]:
        """候補を探し、1本ずつ組み立てて審査する。落ちたものも、理由がわかるように残す。"""
        src = shorts.Source(Path(p.video_path).resolve(), segments, db, p.source_title, talent, self.key(),
                            self.store.root / "models")
        self.step(pid, "ショートにする場面を探しています", 0.69)
        found, cost = shorts.find(src, selector.script(segments, db), notes)
        made: list[tuple[int, Short]] = []

        def draw(s: Short, out: Path) -> None:
            render.render_short(src.video, s, segments, db, out, False)

        with ThreadPoolExecutor(3) as pool:
            jobs = {pool.submit(shorts.produce, src, c, draw): i for i, c in enumerate(found)}
            failed: Exception | None = None
            for n, job in enumerate(as_completed(jobs), 1):
                try:
                    short, paid = job.result()
                    cost += paid
                    if short:
                        made.append((jobs[job], short))
                except Exception as e:  # 1本の失敗で、できたものまで捨てない
                    log.exception("short")
                    failed = e
                good = sum(bool(s.verdict and s.verdict.passed) for _, s in made)
                self.step(pid, f"ショートを作って審査しています（{n}/{len(found)}本目、合格{good}本）", 0.7 + 0.18 * n / len(found))
            if failed and not made:
                raise failed
        return [s for _, s in sorted(made, key=lambda x: (not x[1].enabled, x[0]))], cost

    def export(self, pid: str, draft: bool, base: float) -> None:
        store, p = self.store, self.store.project(pid)
        talent = store.talent(p.talent_id)
        blocked = rights.start_blockers(talent) if draft else rights.export_blockers(talent, p)
        if blocked:
            raise UserError(" ".join(blocked))
        if not draft and not any(s.enabled for s in [*p.scenes, *p.shorts]):
            raise UserError("使うショートか場面を1つ以上選んでください。")
        if not Path(p.video_path).is_file():
            raise UserError("動画ファイルが見つかりません。移動か削除をしていないか確かめてください。")
        segments, db = self.data(pid)
        text = "下書きの動画を作っています" if draft else "完成版の動画を作っています"
        self.step(pid, text, base)
        for x in p.shorts:
            if not draft and x.enabled and shorts.size(x, segments, db) > shorts.SHORT_MAX + 0.5:
                raise UserError(f"ショート「{''.join(x.pieces[0].headline)}」が60秒を超えています。範囲を短くしてください。")
        render.render(p, segments, db, store.dir(pid), draft, lambda x: self.step(pid, text, base + (1 - base) * x))
        def done(q: Project) -> None:
            q.status, q.step, q.progress = "ready", "できました", 1
            q.rendered, q.stale = "draft" if draft else "final", False

        store.update(pid, done)
