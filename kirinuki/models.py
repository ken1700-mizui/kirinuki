from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Permission = Literal["yes", "no", "unknown"]


class UserError(Exception):
    """画面にそのまま出す、日本語の理由つきエラー。"""


class Word(BaseModel):
    start: float
    end: float
    text: str


class Segment(BaseModel):
    id: int
    start: float
    end: float
    text: str
    words: list[Word] = []


class Scene(BaseModel):
    id: str
    start: float
    end: float
    title: str
    commentary: str = ""
    reason: str = ""
    score: int = 0
    enabled: bool = False
    suggested: bool = False  # AIが最初に採用したか。人の判断と比べて学ぶために残す


class Piece(BaseModel):
    """ショートに使う区間。題名が空なら、前の区間の題名を出し続ける。"""

    start: float
    end: float
    headline: list[str] = []  # 1〜3行
    x: float = Field(0.5, ge=0, le=1)  # 映像のどこを中心に映すか
    y: float = Field(0.5, ge=0, le=1)
    zoom: float = Field(1, ge=1, le=4)


class Telop(BaseModel):
    start: float
    end: float
    text: str = Field(max_length=80)
    style: Literal["say", "big", "note", "aside"] = "say"  # せりふ、強いせりふ、※補足、編集者の一言
    speaker: int = 0


class Verdict(BaseModel):
    passed: bool
    scores: dict[str, int] = {}
    summary: str = ""
    problems: list[str] = []


class Short(BaseModel):
    id: str
    premise: str = ""  # 何が面白いかを一文で
    pieces: list[Piece]
    telops: list[Telop] = []  # 空なら、文字起こしをそのまま字幕にする
    red: list[str] = []  # 題名の中で赤くする言葉
    dark: bool = False
    verdict: Verdict | None = None  # AIの審査。AIなしのお試しでは付かない
    enabled: bool = True


class Talent(BaseModel):
    id: str
    name: str
    channel_url: str = ""
    clips: Permission = "unknown"
    monetize: Permission = "unknown"
    ai: Permission = "unknown"
    source: Permission = "unknown"
    embargo_hours: float = 0
    permit_number: str = ""
    credit: str = ""
    rule_url: str = ""
    notes: str = ""


class Project(BaseModel):
    id: str
    talent_id: str
    source_url: str = ""
    source_title: str = ""
    ended_at: str = ""  # タイムゾーンつきISO 8601
    video_path: str
    created_at: str
    use_ai: bool = True
    status: Literal["queued", "running", "ready", "error"] = "queued"
    step: str = "順番待ち"
    progress: float = 0
    error: str = ""
    duration: float = 0
    scenes: list[Scene] = []
    shorts: list[Short] = []
    titles: list[str] = []
    title: str = ""
    captions: dict[str, str] = Field(default_factory=dict)  # 字幕番号 → 直した文
    note: str = ""  # 下書きを見た感想。次の場面選びに使う
    round: str = ""  # 場面を選ぶたびに変わる番号。判断と感想を回ごとに残す
    judged: bool = False  # この回の場面を、人が直したか確認したか
    reviewed: bool = False
    job: str = ""  # 最後に頼んだ作業。やり直しで同じものを作る
    rev: int = 0  # 画面から保存した回数。古い画面での上書きを防ぐ
    rendered: Literal["", "draft", "final"] = ""
    stale: bool = False  # 書き出した後に編集した
    cost_usd: float = 0

    @model_validator(mode="before")
    @classmethod
    def from_first_version(cls, data: dict) -> dict:
        """前の版は、ショートを1本だけ別の形で持っていた。"""
        if isinstance(data, dict) and "shorts" not in data and (old := data.get("short")):
            piece = {"start": old["start"], "end": old["end"], "headline": [old["headline"]]}
            data = {**data, "shorts": [{"id": "first", "pieces": [piece]}]}
        return data
