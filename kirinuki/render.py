from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np

from . import card, subtitles as sub
from .shorts import SHORT_MAX, cuts_of
from .media import ffmpeg
from .models import Project, Segment, Short, Telop
from .signals import levels
from .timeline import FPS, Cut, length, tighten

FONTS = Path(__file__).parent / "fonts"
LONG_MIN, LONG_MAX = 600.0, 1200.0


WIDE = "scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2,setsar=1"


def render_scene(video: Path, work: Path, name: str, cuts: list[Cut], ass_text: str,
                 views: list[str] | None = None, after: str = WIDE, sound: Path | None = None) -> None:
    """1場面を書き出す。音声は継ぎ目で音がずれないよう、いったん無圧縮で持つ。

    views は区間ごとの映し方、after はつないだ後の画面の形、sound は重ねる効果音。
    """
    (work / f"{name}.ass").write_text(ass_text, encoding="utf-8")
    n = len(cuts)
    groups: list[list[int]] = []  # 離れた場面を1本にするとき、間の映像を読まずに済むよう、近いものごとに読む
    for i, (a, _) in enumerate(cuts):
        if groups and a - cuts[groups[-1][-1]][1] < 20:
            groups[-1].append(i)
        else:
            groups.append([i])
    graph, reads = [], []
    for g, own in enumerate(groups):
        base = cuts[own[0]][0]
        total = cuts[own[-1]][1] - base
        # 途中から読むと、映像は次の区切りのコマまで出てこない。少し手前から読み、時刻を保ったまま切りそろえる。
        # 映像や音声が足りない分は先に埋め、継ぎ目がずれないようにする
        pre = min(base, 10.0)
        reads += ["-ss", f"{base - pre:.4f}", "-t", f"{total + 1 + pre:.4f}", "-i", str(video)]
        graph += [f"[{g}:v:0]fps={FPS}:start_time=0,trim=start={max(0, pre - 0.001):.4f},setpts=PTS-STARTPTS,"
                  f"tpad=stop_mode=clone:stop_duration={total + 2:.4f},setsar=1,split={len(own)}"
                  + "".join(f"[v{i}]" for i in own),
                  f"[{g}:a:0]aresample=48000:async=1:first_pts=0,atrim=start={pre:.4f},asetpts=PTS-STARTPTS,"
                  f"aformat=channel_layouts=stereo,apad=whole_dur={total + 2:.4f},asplit={len(own)}"
                  + "".join(f"[a{i}]" for i in own)]
        for i in own:
            s, e = cuts[i][0] - base, cuts[i][1] - base
            # 境目をコマの直前に置き、丸め誤差でコマが前後の場面に入るのを防ぐ
            graph.append(f"[v{i}]trim={max(0, s - 0.001):.4f}:{e - 0.001:.4f},setpts=PTS-STARTPTS{',' + views[i] if views else ''}[w{i}]")
            graph.append(f"[a{i}]atrim={s:.4f}:{e:.4f},asetpts=PTS-STARTPTS[b{i}]")
    graph.append("".join(f"[w{i}][b{i}]" for i in range(n)) + f"concat=n={n}:v=1:a=1[cv][ca]")
    graph.append(f"[cv]{after},ass={name}.ass:fontsdir=fonts,format=yuv420p[v]")
    extra: list[str] = []
    voice = "ca"
    if sound:
        extra, voice = ["-i", str(sound)], "mix"
        # 声の大きさを先にそろえ、効果音がどの配信でも同じ大きさに聞こえるようにする
        graph.append("[ca]dynaudnorm=f=300:g=15:p=0.7:m=6[lv];" + f"[{len(groups)}:a:0]" + "aformat=channel_layouts=stereo[se];"
                     "[lv][se]amix=inputs=2:duration=first:normalize=0[mix]")
    ffmpeg(*reads, *extra,
           "-filter_complex", ";".join(graph), "-map", "[v]", "-map", f"[{voice}]",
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


def render_short(video: Path, short: Short, segments: list[Segment], db: np.ndarray, out: Path, draft: bool) -> None:
    made = cuts_of(short, segments, db)
    cuts = [c for c, _ in made]
    total = length(cuts)
    telops = short.telops or [Telop(start=a, end=b, text=t[:80]) for a, b, t in sub.captions(segments, {}, cuts, 11, source_time=True)]
    paper = "black" if short.dark else "white"
    with tempfile.TemporaryDirectory(dir=out.parent, ignore_cleanup_errors=True) as tmp:
        work = Path(tmp)
        shutil.copytree(FONTS, work / "fonts")
        card.sounds(telops, cuts, total, work / "sound.wav")
        render_scene(video.resolve(), work, "short", cuts, card.ass(short, telops, cuts, total, draft),
                     [card.picture(p) for _, p in made], f"pad={card.W}:{card.H}:0:{card.BOX_TOP}:{paper},setsar=1", work / "sound.wav")
        join(work, ["short"], out)


def render(p: Project, segments: list[Segment], db: np.ndarray, folder: Path, draft: bool,
           on_progress: Callable[[float], None]) -> None:
    quiet, _, _ = levels(db)
    video = Path(p.video_path).resolve()
    kind = "draft" if draft else "final"
    chosen = [s for s in p.scenes if s.enabled]
    shorts = [s for s in p.shorts if s.enabled or draft]
    steps = len(chosen) + len(shorts) + 1
    done = 0
    for s in shorts:
        render_short(video, s, segments, db, folder / f"short-{s.id}-{kind}.mp4", draft)
        done += 1
        on_progress(done / steps)
    keep = {f"short-{s.id}-{kind}.mp4" for s in shorts}
    for old in folder.glob(f"short-*-{kind}.mp4"):
        if old.name not in keep:
            old.unlink(missing_ok=True)
    if chosen:
        with tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True) as tmp:
            work = Path(tmp)
            # 日本語や記号を含むフォルダ名をffmpegの命令に書かずに済むよう、字体もここに置く
            shutil.copytree(FONTS, work / "fonts")
            names = []
            for i, s in enumerate(chosen):
                cuts = tighten(s.start, s.end, segments, db, quiet)
                lines = sub.captions(segments, p.captions, cuts, sub.LONG.chars)
                render_scene(video, work, f"s{i}", cuts, sub.ass(sub.LONG, lines, length(cuts), s.title, s.commentary, draft))
                names.append(f"s{i}")
                done += 1
                on_progress(done / steps)
            join(work, names, folder / f"long-{kind}.mp4")
    on_progress(1)
