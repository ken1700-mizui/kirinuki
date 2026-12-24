"""だれの声かを聞き分け、字幕の色を話者ごとに変えるための番号を返す。"""
from __future__ import annotations

import logging
import tarfile
import threading
import urllib.request
from pathlib import Path

import numpy as np

SPLIT = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
         "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
VOICE = ("https://huggingface.co/csukuangfj/speaker-embedding-models/resolve/main/"
         "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx")
log = logging.getLogger("kirinuki")
lock = threading.Lock()


def models(folder: Path) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    split, voice = folder / "split.onnx", folder / "voice.onnx"
    for url, target in ((SPLIT, split), (VOICE, voice)):
        if target.exists():
            continue
        part = target.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        if url.endswith(".tar.bz2"):
            with tarfile.open(part) as t:
                inside = next(m for m in t.getmembers() if m.name.endswith("/model.onnx"))
                target.write_bytes(t.extractfile(inside).read())
            part.unlink()
        else:
            part.replace(target)
    return split, voice


def who(audio: np.ndarray, folder: Path) -> list[tuple[float, float, int]]:
    """16kHzの音声から（始まり、終わり、話者番号）。使えないときは空を返し、字幕は1色になる。"""
    try:
        import sherpa_onnx as so

        with lock:
            split, voice = models(folder)
        config = so.OfflineSpeakerDiarizationConfig(
            segmentation=so.OfflineSpeakerSegmentationModelConfig(
                pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(split))),
            embedding=so.SpeakerEmbeddingExtractorConfig(model=str(voice)),
            clustering=so.FastClusteringConfig(num_clusters=-1, threshold=0.6),
            min_duration_on=0.2, min_duration_off=0.3,
        )
        found = so.OfflineSpeakerDiarization(config).process(audio).sort_by_start_time()
        order: dict[int, int] = {}
        return [(x.start, x.end, order.setdefault(x.speaker, len(order))) for x in found]
    except Exception:
        log.warning("話者の聞き分けができないため、字幕は1色にします。", exc_info=True)
        return []


def at(turns: list[tuple[float, float, int]], start: float, end: float) -> int:
    """その時間にいちばん長く話している人。だれもいなければ、近い人。"""
    if not turns:
        return 0
    best = max(turns, key=lambda t: (min(end, t[1]) - max(start, t[0]), -abs(t[0] - start)))
    return best[2]
