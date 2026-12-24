from __future__ import annotations

from dataclasses import dataclass

from .models import Segment, Word
from .timeline import Cut, to_output

BREAK = "。！？!?…"
NO_LINE_START = "、。，．！？!?…」』）)ーっゃゅょァィゥェォッャュョぁぃぅぇぉ々"


@dataclass
class Style:
    width: int
    height: int
    size: int
    chars: int  # 1行の文字数
    margin: int  # 下からの距離


LONG = Style(1920, 1080, 76, 22, 60)
SHORT = Style(1080, 1920, 84, 11, 380)


def safe(text: str) -> str:
    """ASSの命令として読まれる記号を、見た目の近い文字に替える。"""
    return " ".join(text.replace("\\", "＼").replace("{", "｛").replace("}", "｝").split())


def wrap(text: str, chars: int) -> str:
    """各行の長さをそろえて折り返す。最後の行に1文字だけ残るのを防ぐ。"""
    lines = []
    text = safe(text)
    while len(text) > chars:
        rows = -(-len(text) // chars)
        full = cut = min(chars, -(-len(text) // rows))
        while cut < chars and text[cut] in NO_LINE_START:
            cut += 1
        while cut > 1 and text[cut] in NO_LINE_START:
            cut -= 1
        if text[cut] in NO_LINE_START or cut < (full + 1) // 2:  # 「やったーーー」のように続くとき
            cut = full
        lines.append(text[:cut].strip())
        text = text[cut:].strip()
    return r"\N".join([*lines, text])


def words_of(s: Segment, override: str | None) -> list[Word]:
    """字幕を直した行は単語の時刻が使えないので、長さで均等に割る。"""
    if override is None and s.words:
        return s.words
    text = s.text if override is None else override
    step = (s.end - s.start) / max(len(text), 1)
    return [Word(start=s.start + i * step, end=s.start + (i + 1) * step, text=c) for i, c in enumerate(text)]


def captions(segments: list[Segment], edits: dict[str, str], cuts: list[Cut], chars: int) -> list[tuple[float, float, str]]:
    first, last = cuts[0][0], cuts[-1][1]
    out: list[tuple[float, float, str]] = []

    def flush(group: list[Word]) -> None:
        text = "".join(w.text for w in group).strip()
        a, b = to_output(group[0].start, cuts), to_output(group[-1].end, cuts)
        if text and b > a:
            out.append((a, b, text))

    for s in segments:
        group: list[Word] = []
        for w in words_of(s, edits.get(str(s.id))):
            if w.end <= first or w.start >= last:
                continue
            size = sum(len(g.text) for g in group)
            if group and (size + len(w.text) > chars * 2 or w.start - group[-1].end > 0.8):
                flush(group)
                group = []
            group.append(w)
            if w.text.strip()[-1:] and w.text.strip()[-1] in BREAK and size >= chars // 2:
                flush(group)
                group = []
        if group:
            flush(group)
    # 短すぎる字幕は、次の字幕の手前まで延ばして読めるようにする
    fixed = []
    for i, (a, b, text) in enumerate(out):
        limit = out[i + 1][0] if i + 1 < len(out) else to_output(last, cuts)
        fixed.append((a, max(min(b, limit), min(limit, a + 0.9)), text))
    return [c for c in fixed if c[1] > c[0]]


def stamp(t: float) -> str:
    cs = max(0, round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def ass(style: Style, lines: list[tuple[float, float, str]], total: float, heading: str, commentary: str, draft: bool) -> str:
    def row(name: str, size: int, color: str, border: int, outline: int, align: int, margin: int) -> str:
        return (f"Style: {name},Noto Sans JP,{size},{color},&H000000FF,&H00201814,&H00201814,-1,0,0,0,100,100,0,0,"
                f"{border},{outline},0,{align},60,60,{margin},1")

    vertical = style.height > style.width
    top = 250 if vertical else 44
    out = [
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {style.width}", f"PlayResY: {style.height}",
        "WrapStyle: 2", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,"
        "StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        row("Say", style.size, "&H00FFFFFF", 1, 7, 2, style.margin),
        row("Head", 88 if vertical else 52, "&H00FFFFFF", 3, 14, 8 if vertical else 7, top),
        row("Note", 48, "&H00BFF3FF", 3, 14, 8 if vertical else 7, top + (290 if vertical else 104)),
        row("Draft", 40, "&H60FFFFFF", 1, 3, 9, 20),
        "", "[Events]", "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]

    def say(a: float, b: float, name: str, text: str) -> None:
        out.append(f"Dialogue: 0,{stamp(a)},{stamp(b)},{name},,0,0,0,,{text}")

    if heading.strip():
        say(0, total, "Head", wrap(heading, 11 if vertical else 26))
    if commentary.strip():
        say(0, min(total, max(4.0, len(commentary) / 7)), "Note", wrap(commentary, 20 if vertical else 32))
    for a, b, text in lines:
        say(a, b, "Say", wrap(text, style.chars))
    if draft:
        say(0, total, "Draft", "下書き")
    return "\n".join(out) + "\n"
