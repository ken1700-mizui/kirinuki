from __future__ import annotations

import numpy as np

from .models import Segment, Word
from .signals import window

FPS = 30
Cut = tuple[float, float]


def snap(t: float) -> float:
    return round(t * FPS) / FPS


def tighten(start: float, end: float, segments: list[Segment], db: np.ndarray, quiet: float,
            longest_gap: float = 1.2, keep: float = 0.35) -> list[Cut]:
    """話し声も物音もない間だけを詰める。笑い声やゲームの音がある間は残す。"""
    spoken = sorted((max(start, w.start), min(end, w.end)) for s in segments
                    for w in (s.words or [Word(start=s.start, end=s.end, text="")])
                    if w.end > start and w.start < end)
    cuts: list[Cut] = []
    at, last = start, start
    for a, b in [*spoken, (end, end)]:
        if a - last > longest_gap:
            gap = window(db, last + keep, a - keep)
            if len(gap) and np.percentile(gap, 90) < quiet:
                cuts.append((at, last + keep))
                at = a - keep
        last = max(last, b)
    cuts.append((at, end))
    snapped = [(snap(a), snap(b)) for a, b in cuts]
    return [(a, b) for a, b in snapped if b - a >= 2 / FPS]


def length(cuts: list[Cut]) -> float:
    return sum(b - a for a, b in cuts)


def to_output(t: float, cuts: list[Cut]) -> float:
    """元動画の時刻を、つないだ後の時刻に直す。切った部分の中なら次のつなぎ目。"""
    done = 0.0
    for a, b in cuts:
        if t < a:
            return done
        if t <= b:
            return done + t - a
        done += b - a
    return done
