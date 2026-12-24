from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from . import subtitles as sub
from .media import ffmpeg
from .models import Project, Segment
from .signals import levels
from .timeline import FPS, Cut, length, tighten

FONTS = Path(__file__).parent / "fonts"
LONG_MIN, LONG_MAX, SHORT_MAX = 600.0, 1200.0, 60.0


def picture(vertical: bool, layout: str) -> str:
    if not vertical:
        return "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2"
    if layout == "fit":
        return ("split[bg][fg];[bg]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,"
                "boxblur=24:2,eq=brightness=-0.15[bg];"
                "[fg]scale=1080:1200:force_original_aspect_ratio=decrease[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2")
    x = {"left": "0", "center": "(iw-1080)/2", "right": "iw-1080"}[layout]
    return f"scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920:{x}:(ih-1920)/2"


def render_scene(video: Path, work: Path, name: str, cuts: list[Cut], ass_text: str, vertical: bool, layout: str) -> None:
    """1場面を書き出す。音声は継ぎ目で音がずれないよう、いったん無圧縮で持つ。"""
    (work / f"{name}.ass").write_text(ass_text, encoding="utf-8")
    base, n = cuts[0][0], len(cuts)
    total = cuts[-1][1] - base
    # 途中から読むと、映像は次の区切りのコマまで出てこない。少し手前から読み、時刻を保ったまま切りそろえる。
    # 映像や音声が足りない分は先に埋め、継ぎ目がずれないようにする
    pre = min(base, 10.0)
    graph = [f"[0:v:0]fps={FPS}:start_time=0,trim=start={max(0, pre - 0.001):.4f},setpts=PTS-STARTPTS,"
             f"tpad=stop_mode=clone:stop_duration={total + 2:.4f},setsar=1,split={n}"
             + "".join(f"[v{i}]" for i in range(n)),
             f"[0:a:0]aresample=48000:async=1:first_pts=0,atrim=start={pre:.4f},asetpts=PTS-STARTPTS,"
             f"aformat=channel_layouts=stereo,apad=whole_dur={total + 2:.4f},asplit={n}"
             + "".join(f"[a{i}]" for i in range(n))]
    for i, (a, b) in enumerate(cuts):
        s, e = a - base, b - base
        # 境目をコマの直前に置き、丸め誤差でコマが前後の場面に入るのを防ぐ
        graph.append(f"[v{i}]trim={max(0, s - 0.001):.4f}:{e - 0.001:.4f},setpts=PTS-STARTPTS[w{i}]")
        graph.append(f"[a{i}]atrim={s:.4f}:{e:.4f},asetpts=PTS-STARTPTS[b{i}]")
    graph.append("".join(f"[w{i}][b{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[cv][ca]")
    graph.append(f"[cv]{picture(vertical, layout)},setsar=1,ass={name}.ass:fontsdir=fonts,format=yuv420p[v]")
    ffmpeg("-ss", f"{base - pre:.4f}", "-t", f"{total + 1 + pre:.4f}", "-i", str(video),
           "-filter_complex", ";".join(graph), "-map", "[v]", "-map", "[ca]",
           "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
           "-c:a", "pcm_s16le", f"{name}.mkv", cwd=work)


def join(work: Path, names: list[str], out: Path) -> None:
    (work / "list.txt").write_text("".join(f"file '{n}.mkv'\n" for n in names), encoding="utf-8")
    def run(*volume: str) -> None:
        ffmpeg("-f", "concat", "-safe", "0", "-i", "list.txt", "-c:v", "copy", *volume,
               "-ar", "48000", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", "joined.mp4", cwd=work)

    try:
        run("-af", "loudnorm=I=-14:TP=-1.5:LRA=11")
    except RuntimeError:  # ほとんど無音だと、音量の自動調整が計算できずに止まる
        run()
    shutil.move(work / "joined.mp4", out)


def render(p: Project, segments: list[Segment], db: np.ndarray, folder: Path, draft: bool,
           on_progress: Callable[[float], None]) -> None:
    quiet, _, _ = levels(db)
    video = Path(p.video_path).resolve()
    kind = "draft" if draft else "final"
    chosen = [s for s in p.scenes if s.enabled]
    steps = len(chosen) + (1 if p.short else 0) + 1
    with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        # 日本語や記号を含むフォルダ名をffmpegの命令に書かずに済むよう、字体もここに置く
        shutil.copytree(FONTS, work / "fonts")
        names = []
        for i, s in enumerate(chosen):
            cuts = tighten(s.start, s.end, segments, db, quiet)
            lines = sub.captions(segments, p.captions, cuts, sub.LONG.chars)
            text = sub.ass(sub.LONG, lines, length(cuts), s.title, s.commentary, draft)
            render_scene(video, work, f"s{i}", cuts, text, False, "fit")
            names.append(f"s{i}")
            on_progress((i + 1) / steps)
        join(work, names, folder / f"long-{kind}.mp4")
        target = folder / f"short-{kind}.mp4"
        if p.short:
            cuts = tighten(p.short.start, p.short.end, segments, db, quiet, longest_gap=0.7, keep=0.2)
            lines = sub.captions(segments, p.captions, cuts, sub.SHORT.chars)
            text = sub.ass(sub.SHORT, lines, length(cuts), p.short.headline, "", draft)
            render_scene(video, work, "short", cuts, text, True, p.short.layout)
            join(work, ["short"], target)
        else:
            target.unlink(missing_ok=True)
    on_progress(1)
