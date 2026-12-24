"""ショートの画面。上に題名、真ん中に映像、その下端に大きな字幕を置く。

100万回以上再生されたにじさんじの切り抜きで、いちばん多かった形に合わせている。
"""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from .media import ffmpeg
from .models import Piece, Short, Telop
from .subtitles import safe, stamp, wrap
from .timeline import FPS, Cut, to_output

W, H = 1080, 1920
BOX_TOP, BOX_H = 600, 690
ASPECT = W / BOX_H
RATE = 48000
RED = "&H001414DC&"
# 話者ごとのふち取りの色（青緑赤の順）。白い字が映像の上でも白地の上でも読める濃さにする
EDGES = ["&H00402414", "&H002A0F9E", "&H00285A0A", "&H008A1E5A", "&H00084A9A", "&H006A5A00"]


def picture(p: Piece) -> str:
    w = f"min(iw\\,ih*{ASPECT:.5f})/{p.zoom:.3f}"
    return (f"crop=w={w}:h={w}/{ASPECT:.5f}:x=clip(iw*{p.x:.3f}-ow/2\\,0\\,iw-ow):y=clip(ih*{p.y:.3f}-oh/2\\,0\\,ih-oh),"
            f"scale={W}:{BOX_H}:flags=lanczos,setsar=1")


def rows(text: str, chars: int) -> list[str]:
    """「／」は改行の指定。長すぎる行だけ、さらに折り返す。"""
    return [r for part in text.split("／") if part.strip() for r in wrap(part, chars).split(r"\N")]


def headline_at(pieces: list[Piece], cuts: list[Cut], total: float) -> list[tuple[float, float, list[str]]]:
    out: list[tuple[float, float, list[str]]] = []
    for p in pieces:
        if any(line.strip() for line in p.headline):
            at = to_output(p.start, cuts)
            if out:
                out[-1] = (out[-1][0], at, out[-1][2])
            out.append((at if out else 0.0, total, [line for line in p.headline if line.strip()]))
    return [h for h in out if h[1] > h[0]]


def ass(short: Short, telops: list[Telop], cuts: list[Cut], total: float, draft: bool) -> str:
    ink, paper = ("&H00FFFFFF", "&H00000000") if short.dark else ("&H00181818", "&H00FFFFFF")
    red = "&H004B4BFF&" if short.dark else RED

    def style(name: str, size: int, color: str, edge: str, outline: float, border: int = 1) -> str:
        return (f"Style: {name},Noto Sans JP Black,{size},{color},&H000000FF,{edge},{edge},0,0,0,0,100,100,0,0,"
                f"{border},{outline},0,8,20,20,0,1")

    out = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 2",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,"
        "StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        style("Head", 100, ink, paper, 0), style("Back", 100, "&H00FFFFFF", "&H00FFFFFF", 17),
        style("Say", 100, "&H00FFFFFF", EDGES[0], 10), style("Aside", 84, red, paper, 8),
        style("Note", 50, "&H00181818", "&H0050E6FF", 12, 3), style("Draft", 40, "&H60FFFFFF", "&H00201814", 3),
        "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]

    def put(layer: int, a: float, b: float, name: str, x: float, y: float, text: str, tags: str = "", align: int = 8) -> None:
        out.append(f"Dialogue: {layer},{stamp(a)},{stamp(b)},{name},,0,0,0,,{{\\an{align}\\pos({x:.0f},{y:.0f}){tags}}}{text}")

    for a, b, lines in headline_at(short.pieces, cuts, total):
        lines = [r for line in lines for r in wrap(line, 13).split(r"\N")]
        size = min(112, int(1010 / max(len(line) for line in lines)), int(400 / len(lines)))
        for i, line in enumerate(lines):
            text = safe(line)
            for word in sorted({safe(w) for w in short.red if w.strip()}, key=len, reverse=True):
                if word in text and "{" not in text:
                    text = text.replace(word, f"{{\\c{red}}}{word}{{\\c{ink}&}}", 1)
            put(1, a, b, "Head", W / 2, BOX_TOP - 22 - (len(lines) - 1 - i) * size * 1.2, text, f"\\fs{size * 1.35:.0f}", 2)

    for t in telops:
        a, b = to_output(t.start, cuts), to_output(t.end, cuts)
        if b - a < 0.05 or not t.text.strip():
            continue
        if t.style == "note":
            put(6, a, b, "Note", 36, BOX_TOP + 26, r"\N".join(rows(t.text, 18)), align=7)
            continue
        if t.style == "aside":
            lines = rows(t.text, 12)
            pop = r"\fscx70\fscy70\t(0,80,\fscx106\fscy106)\t(80,140,\fscx100\fscy100)"
            for i, line in enumerate(lines):
                put(6, a, b, "Aside", W / 2, 1470 + i * 124, line, "\\fs140" + pop)
            continue
        big = t.style == "big"
        lines = rows(t.text, 8 if big else 11)
        size = min(136 if big else 98, int(1000 / max(len(line) for line in lines)))
        # 1行なら映像の下端にかぶせ、行が増えても映像の大事な所を隠しすぎないようにする
        top = BOX_TOP + BOX_H - size * (0.75 if len(lines) == 1 else 1.0)
        pop = r"\fscx60\fscy60\t(0,70,\fscx112\fscy112)\t(70,130,\fscx100\fscy100)" if big else ""
        edge = EDGES[t.speaker % len(EDGES)]
        for i, line in enumerate(lines):
            y = top + i * size * 1.16
            put(3, a, b, "Back", W / 2, y, line, f"\\fs{size * 1.35:.0f}{pop}")
            put(4, a, b, "Say", W / 2, y, line, f"\\fs{size * 1.35:.0f}\\3c{edge}&{pop}" + (r"\c&H0096F5FF&" if big else ""))
    if draft:
        put(7, 0, total, "Draft", W - 24, 24, "下書き", align=9)
    return "\n".join(out) + "\n"


def sounds(telops: list[Telop], cuts: list[Cut], total: float, path: Path) -> None:
    """強いせりふと編集者の一言に付ける、小さな効果音。他人の素材を使わないよう、計算で作る。"""
    track = np.zeros(int((total + 1) * RATE), np.float32)

    def add(at: float, tone: np.ndarray) -> None:
        i = int(at * RATE)
        n = min(len(tone), len(track) - i)
        if n > 0:
            track[i:i + n] += tone[:n]

    t = np.arange(int(0.35 * RATE)) / RATE
    thump = 0.34 * np.sin(2 * np.pi * (52 * t + 9 * (1 - np.exp(-t * 22)))) * np.exp(-t * 13)
    t = np.arange(int(0.16 * RATE)) / RATE
    blip = 0.10 * (np.sin(2 * np.pi * 880 * t) * (t < 0.06) + np.sin(2 * np.pi * 1320 * t) * (t >= 0.06)) * np.exp(-t * 16)
    last = -9.0
    for x in sorted(telops, key=lambda x: x.start):
        at = to_output(x.start, cuts)
        if x.style in ("big", "aside") and at - last > 0.6:
            add(at, thump if x.style == "big" else blip)
            last = at
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())


def frames(video: Path, times: list[float], work: Path, width: int) -> list[bytes]:
    """AIに見せる静止画。読めなかった時刻は飛ばさず、空のまま返す。"""
    out = []
    for i, t in enumerate(times):
        name = work / f"see{i}.jpg"
        ffmpeg("-ss", f"{max(0, t):.3f}", "-i", str(video), "-frames:v", "1", "-vf", f"scale={width}:-2", "-q:v", "4", str(name))
        out.append(name.read_bytes() if name.exists() else b"")
        name.unlink(missing_ok=True)
    return out


__all__ = ["FPS", "ass", "frames", "picture", "sounds"]
