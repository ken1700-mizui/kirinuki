from __future__ import annotations

from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

from .models import Project, Talent


def is_url(text: str) -> bool:
    u = urlparse(text.strip())
    return u.scheme in ("http", "https") and bool(u.netloc) and not any(c.isspace() for c in text.strip())


def start_blockers(t: Talent) -> list[str]:
    """公開しない練習の下書きは、未確認でも作れる。はっきり断られているときだけ止める。"""
    out = []
    if t.source == "no":
        out.append("この配信者は、動画ファイルの利用が「不可」になっています。")
    if t.ai == "no":
        out.append("この配信者は、AIの利用が「不可」になっています（文字起こしもAIです）。")
    return out


def export_blockers(t: Talent, p: Project, now: datetime | None = None) -> list[str]:
    out = start_blockers(t)
    if t.source == "unknown":
        out.append("動画ファイルを使う許可が確認できていません。")
    if t.ai == "unknown":
        out.append("AIで処理してよいかが確認できていません（文字起こしもAIです）。")
    if t.clips != "yes":
        out.append("切り抜きの許可が確認できていません。")
    if t.monetize != "yes":
        out.append("収益化の許可が確認できていません。")
    if not is_url(p.source_url):
        out.append("元動画のURLを入れてください。")
    if not p.source_title.strip():
        out.append("元動画の題名を入れてください。")
    ended = parse_time(p.ended_at)
    if ended is None:
        out.append("元の配信が終わった日時を入れてください。")
    else:
        opens = ended + timedelta(hours=t.embargo_hours)
        if (now or datetime.now(timezone.utc)) < opens:
            out.append(f"投稿できるのは {opens.astimezone():%Y年%m月%d日 %H:%M} からです。")
    if not any(s.enabled for s in [*p.scenes, *p.shorts]):
        out.append("使うショートか場面を1つ以上選んでください。")
    if not p.reviewed:
        out.append("字幕と場面を見直して、確認のチェックを入れてください。")
    return out


def parse_time(text: str) -> datetime | None:
    try:
        t = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.astimezone()


def description(t: Talent, p: Project) -> str:
    # 元動画のURLと題名を概要欄の先頭に置く決まりの事務所があるので、必ず最初に書く
    lines = [f"元動画：{p.source_url.strip()}", f"題名：{p.source_title.strip()}", "", f"出演：{t.name}"]
    if t.channel_url:
        lines.append(f"チャンネル：{t.channel_url}")
    if t.permit_number:
        lines.append(f"許諾番号：{t.permit_number}")
    if t.credit.strip():
        lines += ["", t.credit.strip()]
    return "\n".join([*lines, "", "この動画はファンが作った非公式の切り抜きです。", ""])
