from __future__ import annotations

import logging
import wave
from pathlib import Path
from typing import Callable

import numpy as np

from .models import Segment, UserError, Word
from .signals import STEP, window


def clean(raw: list[Segment]) -> list[Segment]:
    """空の行と、同じ文が3回以上続く誤認識（音声認識の癖）を取り、番号を振り直す。"""
    out: list[Segment] = []
    for s in raw:
        if not s.text.strip() or s.end <= s.start:
            continue
        if len(out) >= 2 and len(s.text) >= 6 and s.text == out[-1].text == out[-2].text:
            continue
        out.append(s)
    return [s.model_copy(update={"id": i}) for i, s in enumerate(out)]


def pieces(db: np.ndarray, duration: float, size: float = 1200, look: float = 60) -> list[tuple[float, float]]:
    """長い配信でもメモリを使いすぎないよう、約20分ごとに、いちばん静かな所で分ける。"""
    out, at = [], 0.0
    while min(duration, len(db) * STEP) - at > size + look:
        part = window(db, at + size - look, at + size)
        cut = at + size - look + (int(np.argmin(np.convolve(part, np.ones(5) / 5, "same"))) + 0.5) * STEP
        out.append((at, cut))
        at = cut
    return [*out, (at, duration)]


def read(wav: Path, start: float, end: float) -> np.ndarray:
    with wave.open(str(wav)) as f:
        rate = f.getframerate()
        f.setpos(min(f.getnframes(), int(start * rate)))
        return np.frombuffer(f.readframes(int((end - start) * rate)), dtype=np.int16).astype(np.float32) / 32768


def transcribe(wav: Path, db: np.ndarray, duration: float, model: str, hints: list[str],
               on_progress: Callable[[float], None]) -> list[Segment]:
    import ctranslate2
    from faster_whisper import WhisperModel

    engine = None
    try:
        if ctranslate2.get_cuda_device_count() > 0:
            try:  # GPUの部品がそろっていないPCでは、動かして初めて失敗するので、先に試す
                engine = WhisperModel(model, device="cuda", compute_type="auto")
                list(engine.transcribe(np.zeros(16000, np.float32), language="ja")[0])
            except Exception:
                logging.getLogger("kirinuki").warning("GPUを使えないため、CPUで文字起こしをします。")
                engine = None
        if engine is None:
            engine = WhisperModel(model, device="cpu", compute_type="int8")
    except Exception as e:
        raise UserError(f"文字起こしの部品を用意できませんでした。初回はインターネット接続が必要です。（{e}）") from e
    raw = []
    for base, end in pieces(db, duration):
        audio = read(wav, base, end)
        if len(audio) < 1600:
            continue
        found, _ = engine.transcribe(
            audio, language="ja", word_timestamps=True, vad_filter=True,
            condition_on_previous_text=False, hotwords="、".join(hints) or None,
        )
        for s in found:
            words = [Word(start=base + w.start, end=base + w.end, text=w.word) for w in s.words or []]
            raw.append(Segment(id=0, start=base + s.start, end=base + s.end, text=s.text.strip(), words=words))
            on_progress(min(1, (base + s.end) / max(duration, 1)))
    out = clean(raw)
    if not out:
        raise UserError("話し声が見つかりませんでした。声の入った動画か確かめてください。")
    return out
