"""ショートの組み立てと審査。基準に届かないものが「合格」にならないことを確かめる。"""
import subprocess
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import pytest

from kirinuki import card, claude, media, render, shorts, signals
from kirinuki.models import Piece, Project, Segment, Short, Telop, Word

FF = imageio_ffmpeg.get_ffmpeg_exe()
GOOD = dict(hook=9, premise=9, turn=9, payoff=9, density=8, charm=9, telop=8, honest=9)


def talk(n=40, step=0.5):
    """0.5秒ごとに1語、5語で1行。間は空かない。"""
    words = [Word(start=i * step, end=(i + 1) * step, text=f"語{i % 10}") for i in range(n)]
    return [Segment(id=i // 5, start=words[i].start, end=words[i + 4].end, text="".join(w.text for w in words[i:i + 5]), words=words[i:i + 5])
            for i in range(0, n, 5)]


def scene(segments):
    words = [w for s in segments for w in s.words]
    c = shorts.Candidate(spans=[shorts.Span(start_line=0, end_line=len(segments) - 1)], premise="p", payoff="o")
    return shorts.Scene(c, words, [0] * len(words), "", [])


def plan(cuts=((0, 9), (10, 19), (24, 31)), text="これはせりふ", headline=("題名は", "これです"), red=("題名",)):
    return shorts.Plan(
        cuts=[dict(first=a, last=b, hold=0, x=.5, y=.5, zoom=1 + i % 2, headline=list(headline) if not i else [])
              for i, (a, b) in enumerate(cuts)],
        telops=[dict(first=a + k, last=min(b, a + k + 4), text=text, style="say", speaker=0) for a, b in cuts for k in range(0, b - a + 1, 5)],
        red=list(red), dark=False, giveup="")


def judgement(hopeless=False, summary="転んで落ちた話", **scores):
    return shorts.Judgement(summary=summary, scores={**GOOD, **scores}, problems=["直す所"], hopeless=hopeless)


def test_the_bar_does_not_move():
    assert shorts.verdict(judgement()).passed
    for bad in (judgement(turn=7), judgement(hook=8, premise=8, turn=8, payoff=8, charm=8), judgement(hopeless=True),
                judgement(summary="何が起きたかわからない")):
        assert not shorts.verdict(bad).passed


def test_cuts_do_not_overlap_and_words_that_were_cut_have_no_telop():
    segments = talk()
    s = shorts.convert(plan(cuts=((0, 9), (5, 14), (20, 99), (-5, -1))), scene(segments))
    times = [t for p in s.pieces for t in (p.start, p.end)]
    assert times == sorted(times) and len(s.pieces) == 3
    removed = shorts.convert(plan(cuts=((0, 4),)).model_copy(update={"telops": plan().telops}), scene(segments))
    assert all(t.start < 2.5 for t in removed.telops)
    marks = [t for t in s.telops]
    assert all(a.end <= b.start + 1e-6 for a, b in zip(marks, marks[1:]))


def test_faults_are_found_without_ai():
    segments, db = talk(), np.full(200, -20.0)
    ok = shorts.convert(plan(), scene(segments))
    assert shorts.faults(ok, segments, db) == []
    assert any("題名" in f for f in shorts.faults(shorts.convert(plan(headline=()), scene(segments)), segments, db))
    assert any("秒しかありません" in f for f in shorts.faults(shorts.convert(plan(cuts=((0, 3),)), scene(segments)), segments, db))
    assert any("読めません" in f for f in shorts.faults(shorts.convert(plan(text="とても長いせりふで" * 5), scene(segments)), segments, db)) or \
        any("長すぎます" in f for f in shorts.faults(shorts.convert(plan(text="とても長いせりふで" * 5), scene(segments)), segments, db))


def source():
    return shorts.Source(Path("v.mp4"), talk(), np.full(200, -20.0), "題", "n", "", Path("m"))


@pytest.mark.parametrize("answers,passed,builds", [
    ([judgement(), judgement()], True, 1),
    ([judgement(), judgement(payoff=6), judgement(), judgement()], True, 2),  # 2人目が落としたら直す
    ([judgement(turn=6)] * 3, False, 3),
    ([judgement(turn=3, hopeless=True)], False, 1),
])
def test_only_double_passed_shorts_are_kept(monkeypatch, answers, passed, builds):
    left, made = list(answers), []
    monkeypatch.setattr(shorts, "prepare", lambda src, c, work: scene(src.segments))
    monkeypatch.setattr(shorts, "frames", lambda *a: [])

    def ask(key, system, prompt, shape):
        if shape is shorts.Plan:
            made.append(prompt)
            return plan(), 0.1
        return left.pop(0), 0.1

    monkeypatch.setattr(claude, "ask", ask)
    got, cost = shorts.produce(source(), scene(talk()).candidate, lambda s, out: None)
    assert got.verdict.passed is got.enabled is passed
    assert len(made) == builds and not left and cost == pytest.approx(0.1 * (builds + len(answers)))
    if builds > 1:
        assert "直す所" in str(made[1])


def test_text_cannot_become_commands():
    s = Short(id="x", red=["赤"], pieces=[Piece(start=0, end=5, headline=["{\\fs1}赤い", "題\\N名"])],
              telops=[Telop(start=0, end=2, text="{\\pos(0,0)}／あ")])
    text = card.ass(s, s.telops, [(0, 5)], 5, False)
    assert "\\fs1}" not in text and "\\pos(0,0)" not in text


def test_far_apart_pieces_keep_sound_and_picture_together(tmp_path):
    src = tmp_path / "a.mp4"
    on = "lt(mod(t,3),0.2)"
    subprocess.run([FF, "-loglevel", "error", "-f", "lavfi", "-i", f"color=black:s=320x180:r=30:d=90,drawbox=c=white:t=fill:enable='{on}'",
                    "-f", "lavfi", "-i", f"aevalsrc='{on}*sin(2*PI*880*t)':d=90:s=48000", "-g", "300",
                    "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src)], check=True)
    media.extract_wav(src, tmp_path / "a.wav")
    db = np.full(900, -20.0)
    s = Short(id="x", telops=[Telop(start=1, end=2, text="あ")],
              pieces=[Piece(start=1.1, end=8, headline=["題"]), Piece(start=9.5, end=14, zoom=2, x=1, y=0), Piece(start=70.3, end=80)])
    out = tmp_path / "out.mp4"
    render.render_short(src, s, [], db, out, False)
    raw = lambda *a: subprocess.run([FF, "-loglevel", "error", "-i", str(out), *a, "-"], capture_output=True, check=True).stdout
    light = np.frombuffer(raw("-vf", "crop=100:100:900:750,scale=1:1,format=gray", "-f", "rawvideo"), np.uint8).astype(int) > 120
    sound = np.abs(np.frombuffer(raw("-ac", "1", "-ar", "3000", "-f", "s16le"), np.int16) / 32768)
    flashes = (np.flatnonzero(light[1:] & ~light[:-1]) + 1) / 30
    loud = np.array([sound[i:i + 30].max() for i in range(0, len(sound) - 30, 30)]) > 0.05
    beeps = (np.flatnonzero(loud[1:] & ~loud[:-1]) + 1) / 100
    assert len(flashes) == len(beeps) == 6
    assert np.abs(flashes - beeps).max() < 0.05
    assert media.probe(out) == pytest.approx(6.9 + 4.5 + 9.7, abs=0.1)
    assert signals.loudness(tmp_path / "a.wav").size > 0


def test_project_from_the_first_version_opens():
    p = Project(id="a" * 12, talent_id="t", video_path="v", created_at="", short={"start": 1, "end": 9, "headline": "題", "layout": "fit"})
    assert p.shorts[0].pieces[0].headline == ["題"] and p.shorts[0].verdict is None
