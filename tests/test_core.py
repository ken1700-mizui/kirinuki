from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from kirinuki import learn, rights, selector, signals, subtitles, timeline, transcribe
from kirinuki.models import Project, Scene, Segment, Talent, UserError, Word
from kirinuki.store import Store

OK = dict(clips="yes", monetize="yes", ai="yes", source="yes")


def seg(i, a, b, text="こんにちは"):
    return Segment(id=i, start=a, end=b, text=text, words=[Word(start=a, end=b, text=text)])


def proj(**k):
    base = dict(id="a" * 12, talent_id="t", video_path="x", created_at="2026-01-01", duration=100, reviewed=True,
                source_url="https://youtu.be/x", source_title="題", ended_at="2026-12-01T00:00:00+00:00",
                scenes=[Scene(id="s", start=0, end=20, title="t", enabled=True)])
    return Project(**{**base, **k})


def test_practice_is_allowed_until_refused_but_final_needs_permission():
    unknown = Talent(id="t", name="n")
    assert rights.start_blockers(unknown) == []
    assert len(rights.export_blockers(unknown, proj())) == 4
    assert len(rights.start_blockers(Talent(id="t", name="n", ai="no", source="no"))) == 2


@pytest.mark.parametrize("talent,project", [
    ({"clips": "no"}, {}), ({"monetize": "unknown"}, {}), ({"ai": "no"}, {}), ({}, {"source_url": "youtu.be/x"}),
    ({}, {"source_title": " "}), ({}, {"ended_at": ""}), ({}, {"reviewed": False}), ({}, {"scenes": []}),
])
def test_each_missing_condition_blocks_final(talent, project):
    assert len(rights.export_blockers(Talent(id="t", name="n", **{**OK, **talent}), proj(**project))) == 1


def test_embargo():
    t = Talent(id="t", name="n", embargo_hours=24, **OK)
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    assert rights.export_blockers(t, proj(), end + timedelta(hours=23))
    assert not rights.export_blockers(t, proj(), end + timedelta(hours=24))


def test_description_starts_with_source():
    text = rights.description(Talent(id="t", name="配信者", permit_number="A-1", **OK), proj())
    assert text.splitlines()[:2] == ["元動画：https://youtu.be/x", "題名：題"]
    assert "許諾番号：A-1" in text


def test_tighten_cuts_only_quiet_gaps():
    s = [seg(0, 0, 5), seg(1, 10, 15), seg(2, 20, 25)]
    db = np.full(250, -20.0)
    db[50:100] = -70  # 5〜10秒は無音。15〜20秒は笑い声などの音がある
    cuts = timeline.tighten(0, 25, s, db, quiet=-40)
    assert len(cuts) == 2
    assert timeline.length(cuts) == pytest.approx(20.7, abs=0.1)
    assert timeline.to_output(10, cuts) == pytest.approx(5.7, abs=0.1)
    assert timeline.to_output(7, cuts) == pytest.approx(cuts[0][1])


def test_short_laugh_in_a_long_pause_is_kept():
    db = np.full(700, -70.0)
    db[:50] = db[650:] = -20
    db[300:320] = -20  # 30〜32秒に、文字にならない笑い声
    cuts = timeline.tighten(0, 70, [seg(0, 0, 5), seg(1, 65, 70)], db, quiet=-40)
    assert len(cuts) == 3 and cuts[1][0] < 30 and cuts[1][1] > 32
    assert timeline.length(cuts) < 15


def test_captions_escape_commands_and_follow_edits():
    s = [seg(0, 0, 5, "もとの文")]
    lines = subtitles.captions(s, {"0": r"{\b1}直した\N文"}, [(0, 5)], 22)
    text = subtitles.ass(subtitles.LONG, lines, 5, "a{b}", "", True)
    body = text.split("[Events]")[1]
    assert "{" not in body and "直した" in body and "もとの文" not in body and "下書き" in body
    assert subtitles.captions(s, {"0": ""}, [(0, 5)], 22) == []


@pytest.mark.parametrize("text,chars", [("あいうえおかきくけこ、さし", 10), ("こんばんは、今日は新しいゲームを始めていきます。", 22), ("ーーーーーーー", 3)])
def test_wrap_balances_lines(text, chars):
    lines = subtitles.wrap(text, chars).split(r"\N")
    assert "".join(lines) == text and max(map(len, lines)) <= chars
    if "ー" not in text:
        assert min(map(len, lines)) >= 5 and not any(x[0] in "、。" for x in lines)


def test_captions_never_overlap():
    s = [seg(i, i * 0.4, i * 0.4 + 0.3, "はい。") for i in range(10)]
    out = subtitles.captions(s, {}, [(0, 4)], 2)
    assert len(out) == 10 and all(a[1] <= b[0] + 1e-9 for a, b in zip(out, out[1:]))


def picked(*scenes):
    return selector.Picked(short=None, titles=[], scenes=[
        selector.PickedScene(start_line=a, end_line=b, title="t", commentary="", reason="", score=c) for a, b, c in scenes])


def test_bad_ai_ranges_are_dropped():
    s = [seg(i, i * 10, i * 10 + 9) for i in range(10)]
    got = selector.valid_scenes(picked((0, 3, 50), (2, 5, 90), (6, 99, 80), (8, 7, 80), (-1, 2, 80), (7, 8, 10)), s)
    assert [(x.start, x.end) for x in got] == [(20, 59), (70, 89)]


def test_draft_length():
    scenes = [Scene(id=str(i), start=i * 300, end=i * 300 + 290, title="", score=85 + i) for i in range(10)]
    selector.choose_draft(scenes, lambda a, b: b - a)
    assert [s.id for s in scenes if s.enabled] == ["7", "8", "9"]
    for s in scenes:  # 長さが足りなくても、基準に届かない場面では埋めない
        s.score -= 13
    selector.choose_draft(scenes, lambda a, b: b - a)
    assert [s.id for s in scenes if s.enabled] == ["8", "9"]


def test_short_fits_60_seconds():
    s = [seg(i, i * 10, i * 10 + 9) for i in range(12)]
    got = selector.fit_short(0, 119, "h", s, lambda a, b: b - a)
    assert got.pieces[0].end == 59


def test_transcript_loops_are_removed():
    raw = [seg(0, i, i + 1, "ご視聴ありがとう") for i in range(9)] + [seg(0, 20, 21, "次"), seg(0, 22, 22, "x"), seg(0, 23, 24, " ")]
    assert [(s.id, s.text) for s in transcribe.clean(raw)] == [(0, "ご視聴ありがとう"), (1, "ご視聴ありがとう"), (2, "次")]


def test_interrupted_job_is_marked(tmp_path):
    store = Store(tmp_path)
    store.save(proj(status="running", video_path="/old/place/keep.mp4"))
    (store.dir("a" * 12) / "tmpabc").mkdir()
    for name in ("keep.mp4", "orphan.mp4"):
        (tmp_path / "uploads" / name).write_bytes(b"x")
    store.recover()
    assert [f.name for f in (tmp_path / "uploads").iterdir()] == ["keep.mp4"]
    assert not (store.dir("a" * 12) / "tmpabc").exists()
    assert store.projects()[0].status == "error"
    with pytest.raises(UserError):
        store.project("../../etc")


def test_learning_needs_two_videos_and_three_scenes(tmp_path, monkeypatch):
    store = Store(tmp_path)
    store.save_talent(Talent(id="t", name="n", ai="yes"))
    scenes = [Scene(id=str(i), start=0, end=30, title=f"t{i}", suggested=True) for i in range(3)]
    for pid in ("a" * 12, "b" * 12):
        learn.record(store, proj(id=pid, judged=True, scenes=scenes, captions={"0": "葛葉です"}), [seg(0, 0, 1, "くずはです")])
    assert learn.due(store)
    answer = learn.Findings(rules=[learn.Finding(rule="良い", evidence=["A-1", "A-2", "B-1"]),
                                   learn.Finding(rule="1本だけ", evidence=["A-1", "A-2", "A-3"]),
                                   learn.Finding(rule="作り話", evidence=["Z-1", "Z-2", "B-1"])])
    prompts = []
    monkeypatch.setattr(learn, "ask", lambda *a: (prompts.append(a[2]), (answer, 0))[1])
    learn.study(store, "")
    assert learn.rules(store) == ["良い"]
    assert not learn.due(store)
    assert learn.vocabulary(store, "t") == ["葛葉"]
    # 人が止めたルールは、次の見直しでも復活しない
    data = store.read(tmp_path / "learned.json", {})
    data["rules"][0]["on"] = False
    store.write(tmp_path / "learned.json", data)
    learn.study(store, "")
    assert learn.rules(store) == [] and "人が止めた選び方\n良い" in prompts[-1]
    # AIの許可が取り消された配信者の記録は送らない
    store.save_talent(Talent(id="t", name="n", ai="no"))
    learn.study(store, "")
    assert len(prompts) == 2



def test_long_audio_is_split_at_quiet_points():
    db = np.full(40000, -20.0)
    db[11700:11720] = -80
    parts = transcribe.pieces(db, 4000)
    assert parts[0][1] == pytest.approx(1171, abs=1)
    assert parts[-1][1] == 4000 and all(a[1] == b[0] for a, b in zip(parts, parts[1:]))
    assert max(b - a for a, b in parts) <= 1260


def test_notes_are_used_right_away_and_reach_the_prompt(tmp_path, monkeypatch):
    store = Store(tmp_path)
    store.save_talent(Talent(id="t", name="n"))
    learn.record(store, proj(note="オチの後が\n長い"), [])
    assert learn.notes(store) == [{"round": "a" * 12, "text": "「題」の下書きを見て：オチの後が 長い"}]
    seen = []
    monkeypatch.setattr(selector, "ask", lambda *a: (seen.append(a[2]), (picked((0, 3, 50)), 0))[1])
    s = [seg(i, i * 10, i * 10 + 9) for i in range(10)]
    selector.with_claude(s, np.zeros(1000), "題", "n", [], [n["text"] for n in learn.notes(store)], "")
    assert "オチの後が 長い" in seen[0]
    store.save_talent(Talent(id="t", name="n", ai="no"))
    assert learn.notes(store) == []


def test_records_from_the_first_version_still_work(tmp_path):
    store = Store(tmp_path)
    store.save_talent(Talent(id="t", name="n"))
    old = {"project": "a" * 12, "talent": "t", "at": "2026-12-24T00:00:00+00:00", "scenes": [], "fixes": []}
    store.write(tmp_path / "feedback.json", [old])
    assert learn.notes(store) == [] and not learn.due(store) and learn.vocabulary(store, "t") == []
    store.save(proj(note="長い"))
    learn.record(store, proj(note="長い"), [])
    learn.forget_note(store, "a" * 12)
    assert learn.notes(store) == [] and store.project("a" * 12).note == ""


def test_audio_that_ends_early_does_not_crash():
    assert transcribe.pieces(np.zeros(6000), 4000) == [(0, 4000)]


def test_silence_is_found_even_when_most_of_the_stream_is_quiet():
    db = np.full(1000, -100.0)
    db[:300] = -20
    assert -100 < signals.levels(db)[0] < -20


def test_long_shout_is_not_split_into_single_characters():
    lines = subtitles.wrap("やった" + "ー" * 14, 11).split(r"\N")
    assert len(lines) == 2 and min(map(len, lines)) >= 6
