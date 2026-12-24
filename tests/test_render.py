"""映像の光と音の合図が、書き出した後も合っているかを実際の動画で確かめる。"""
import subprocess

import imageio_ffmpeg
import numpy as np
import pytest

from kirinuki import media, render, signals
from kirinuki.models import Project, Scene

FF = imageio_ffmpeg.get_ffmpeg_exe()


def raw(path, *args):
    return subprocess.run([FF, "-loglevel", "error", "-i", str(path), *args, "-"], capture_output=True, check=True).stdout


@pytest.mark.parametrize("name,args", [
    ("a.mp4", ["-g", "300"]), ("a.ts", ["-g", "150"]), ("{x}' 配信.mkv", ["-vf", "mpdecimate", "-fps_mode", "vfr"]),
])
def test_sound_and_picture_stay_together(tmp_path, name, args):
    src = tmp_path / name
    on = "lt(mod(t,3),0.2)"
    subprocess.run([FF, "-loglevel", "error", "-f", "lavfi", "-i", f"color=black:s=320x180:r=30:d=30,drawbox=c=white:t=fill:enable='{on}'",
                    "-f", "lavfi", "-i", f"aevalsrc='{on}*sin(2*PI*880*t)':d=30:s=48000", *args,
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    assert media.probe(src) == pytest.approx(30, abs=0.2)
    wav = tmp_path / "a.wav"
    media.extract_wav(src, wav)
    db = signals.loudness(wav)
    p = Project(id="a" * 12, talent_id="t", video_path=str(src), created_at="", duration=30,
                scenes=[Scene(id="1", start=1.1, end=10, title="", enabled=True), Scene(id="2", start=16.4, end=29, title="", enabled=True)])
    render.render(p, [], db, tmp_path, True, lambda x: None)
    out = tmp_path / "long-draft.mp4"
    light = np.frombuffer(raw(out, "-vf", "crop=300:300:800:400,scale=1:1,format=gray", "-f", "rawvideo"), np.uint8).astype(int) > 120
    sound = np.abs(np.frombuffer(raw(out, "-ac", "1", "-ar", "3000", "-f", "s16le"), np.int16) / 32768)
    flashes = (np.flatnonzero(light[1:] & ~light[:-1]) + 1) / 30
    loud = np.array([sound[i:i + 30].max() for i in range(0, len(sound) - 30, 30)]) > 0.05
    beeps = (np.flatnonzero(loud[1:] & ~loud[:-1]) + 1) / 100
    assert len(flashes) == len(beeps) == 7
    assert np.abs(flashes - beeps).max() < 0.05
    assert len(light) / 30 == pytest.approx(len(sound) / 3000, abs=0.06)


def test_nearly_silent_scene_can_be_exported(tmp_path):
    src = tmp_path / "a.mp4"
    subprocess.run([FF, "-loglevel", "error", "-f", "lavfi", "-i", "color=s=320x180:d=6:r=30", "-f", "lavfi", "-i",
                    "aevalsrc='lt(mod(t,3),0.2)*sin(2*PI*880*t)':d=6:s=48000", "-c:a", "aac", str(src)], check=True)
    p = Project(id="a" * 12, talent_id="t", video_path=str(src), created_at="", duration=6,
                scenes=[Scene(id="1", start=1.1, end=2.1, title="", enabled=True)])
    render.render(p, [], np.full(60, -20.0), tmp_path, True, lambda x: None)
    assert media.probe(tmp_path / "long-draft.mp4") == pytest.approx(1, abs=0.1)
