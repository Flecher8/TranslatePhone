"""Build repeatable application demos with reference speech boundaries."""
import json
import wave
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt


ROOT = Path(__file__).resolve().parents[1]


def assemble(name, parts, references):
    segments = []
    timeline = []
    position = 0
    for part, reference in zip(parts, references, strict=True):
        with wave.open(str(part)) as reader:
            rate = reader.getframerate()
            assert reader.getnchannels() == 1 and reader.getsampwidth() == 2
            samples = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2")
        # SAPI appends silence. Set reproducible boundaries from its actual waveform.
        audible = np.flatnonzero(np.abs(samples.astype("int32")) > 100)
        if not len(audible):
            raise ValueError(f"No speech in {part}")
        speech = samples[audible[0]:audible[-1] + 1]
        pause = np.zeros(round(rate * 1.25), dtype="<i2")
        start = (position + len(pause)) / rate
        segments.extend((pause, speech))
        position += len(pause) + len(speech)
        timeline.append(dict(start=start, end=position / rate, text=reference))
    segments.append(np.zeros(rate * 2, dtype="<i2"))
    out = ROOT / "samples" / name
    with wave.open(str(out.with_suffix(".wav")), "wb") as writer:
        writer.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        writer.writeframes(np.concatenate(segments).tobytes())
    out.with_suffix(".json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), "utf-8")


def telephone_band_fixture():
    """Limit bandwidth while keeping the annotated times, pace and gaps identical."""
    source = ROOT / "samples" / "30-phrases.wav"
    target = source.with_stem("30-phrases-telephone")
    with wave.open(str(source), "rb") as reader:
        params = reader.getparams()
        audio = np.frombuffer(reader.readframes(params.nframes), dtype="<i2")
    band = butter(4, [300, 3400], btype="bandpass", fs=params.framerate, output="sos")
    signal = np.clip(sosfilt(band, audio), -32768, 32767).astype("<i2")
    with wave.open(str(target), "wb") as writer:
        writer.setparams(params)
        writer.writeframes(signal.tobytes())
    target.with_suffix(".json").write_bytes(source.with_suffix(".json").read_bytes())


def jobcenter_comparison_fixture():
    """Alternate short interruptions and long reply opportunities in the same call."""
    source = ROOT / "samples/30-phrases-telephone.wav"
    target = source.with_stem("jobcenter-comparison")
    references = json.loads(source.with_suffix(".json").read_text("utf-8"))[:12]
    timeline = []
    with wave.open(str(source), "rb") as reader, wave.open(str(target), "wb") as writer:
        params = reader.getparams()
        writer.setparams(params)
        for index, row in enumerate(references):
            pause = 1.25 if index % 2 == 0 else 5.5
            writer.writeframes(bytes(round(pause * params.framerate) * params.sampwidth * params.nchannels))
            start = writer.tell() / params.framerate
            first, last = (round(row[k] * params.framerate) for k in ("start", "end"))
            reader.setpos(first)
            writer.writeframes(reader.readframes(last - first))
            timeline.append(dict(start=start, end=writer.tell() / params.framerate, text=row["text"]))
        writer.writeframes(bytes(6 * params.framerate * params.sampwidth * params.nchannels))
    target.with_suffix(".json").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), "utf-8")


if __name__ == "__main__":
    files = sorted((ROOT / "samples" / "parts").glob("*.wav"))
    lines = (ROOT / "tools/demo_de.txt").read_text("utf-8").splitlines()
    assemble("Jobcenter", files[:3], lines[:3])
    assemble("30-phrases", files, lines)
    telephone_band_fixture()
    jobcenter_comparison_fixture()
