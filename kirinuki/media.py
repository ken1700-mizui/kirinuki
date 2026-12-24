from __future__ import annotations

import re
import subprocess
from pathlib import Path

import imageio_ffmpeg

from .models import UserError


def ffmpeg(*args: str, cwd: Path | None = None) -> str:
    r = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-y", *args],
        cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if r.returncode:
        raise RuntimeError(r.stderr[-1500:])
    return r.stderr


def probe(path: Path) -> float:
    """長さ（秒）を返す。映像か音声がなければ止める。"""
    r = subprocess.run(
        [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-nostdin", "-i", str(path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if not re.search(r"Stream .*Video:", r.stderr):
        raise UserError("このファイルは動画として読めません。MP4、MOV、MKVのファイルを入れてください。")
    if not re.search(r"Stream .*Audio:", r.stderr):
        raise UserError("この動画には音声が入っていないため、切り抜きを作れません。")
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    if not m:  # 録画ソフトが途中で止まったファイルなど、長さの記録がないとき
        times = re.findall(r"time=(\d+):(\d+):([\d.]+)", ffmpeg("-i", str(path), "-map", "0:a:0", "-c", "copy", "-f", "null", "-"))
        if not times:
            raise UserError("この動画の長さを読み取れませんでした。別の形式で保存し直してください。")
        m = (None, *times[-1])
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


def extract_wav(video: Path, wav: Path) -> None:
    # async=1：音声の開始の遅れや抜けを無音で埋め、映像の時刻とそろえる
    ffmpeg("-i", str(video), "-map", "0:a:0", "-af", "aresample=16000:async=1:first_pts=0",
           "-ac", "1", "-c:a", "pcm_s16le", str(wav))
