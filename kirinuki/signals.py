from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

STEP = 0.1  # 秒


def loudness(wav: Path) -> np.ndarray:
    """0.1秒ごとの音量（dB）。長い配信でもメモリを使いすぎないよう、少しずつ読む。"""
    out = []
    with wave.open(str(wav)) as f:
        n = int(f.getframerate() * STEP)
        while raw := f.readframes(n * 600):
            x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
            x = x[: len(x) // n * n].reshape(-1, n)
            if len(x):
                out.append(20 * np.log10(np.sqrt((x**2).mean(axis=1)) + 1e-5))
    return np.concatenate(out) if out else np.zeros(0)


def window(db: np.ndarray, start: float, end: float) -> np.ndarray:
    return db[max(0, int(start / STEP)): max(int(start / STEP) + 1, int(np.ceil(end / STEP)))]


def levels(db: np.ndarray) -> tuple[float, float, float]:
    """（静か、大きい、とても大きい）の境目。その配信のふだんの音量を基準にする。"""
    if not len(db):
        return -60.0, 0.0, 0.0
    typical, loud, very = (float(np.percentile(db, q)) for q in (50, 90, 98))
    # 半分以上が無音の配信では、真ん中の値が無音そのものになるので、大きい声からの差でも見る
    return max(typical - 8, very - 30), loud, very
