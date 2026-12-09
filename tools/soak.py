"""Ten-minute real-model, two-channel reliability test (no physical audio devices).

Generate the German fixtures with tools/make_samples.ps1, then from the repo run
python -m tools.soak with the project's virtual environment.
Results are local JSON. The GPU reading includes the desktop and all other processes.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess
import threading
from time import perf_counter
from types import SimpleNamespace

import av
import numpy as np
import psutil
from scipy.signal import butter, sosfilt

from translatephone.audio import AudioBlocks, BLOCK, Frame, Gap, LOCAL, RATE, REMOTE
from translatephone.engine import Engine
from translatephone.models import Models

SLOT_BLOCKS = 250  # Eight seconds at 16 kHz
QUIET = np.zeros(BLOCK, np.float32)


def make_playlist(slots):
    path = Path("samples/30-phrases.wav")
    annotations = json.loads(path.with_suffix(".json").read_text("utf-8"))
    decoder = AudioBlocks(REMOTE)
    with av.open(str(path)) as container:
        raw = [p.samples for frame in container.decode(audio=0) for p in decoder.convert(frame)]
        raw.extend(p.samples for p in decoder.convert(None))
    speech = sosfilt(butter(4, [300, 3400], fs=RATE, btype="bandpass", output="sos"),
                     np.concatenate(raw)).astype(np.float32)
    clips = []
    for row in annotations:
        samples = speech[round(row["start"] * RATE):round(row["end"] * RATE)]
        clips.append(np.pad(samples, (0, -len(samples) % BLOCK)).reshape(-1, BLOCK))
    expected = []
    channels = {role: {} for role in (REMOTE, LOCAL)}

    def place(role, index, first):
        clip = clips[index]
        for offset, samples in enumerate(clip):
            channels[role][first + offset] = samples
        expected.append({"role": role, "start": first * BLOCK / RATE,
                         "end": (first + len(clip)) * BLOCK / RATE, "text": annotations[index]["text"]})

    for slot in range(slots):
        start = slot * SLOT_BLOCKS
        place(REMOTE, slot % len(clips), start + 4)
        if slot % 3 == 0:
            # Alternately overlap the other channel and reply after its phrase.
            place(LOCAL, 28, start + (18 if slot % 6 == 0 else 142))
    return channels, expected


def sample_hardware(process):
    rss = 0
    for child in [process, *process.children(recursive=True)]:
        try:
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            pass
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used",
                                   "--format=csv,noheader,nounits"], text=True, timeout=4)
    return {"tree_rss_mib": round(rss / 2**20, 1),
            "gpu_total_used_mib": sum(int(row) for row in gpu.splitlines())}


def run(slots, output):
    channels, expected = make_playlist(slots)
    total = slots * SLOT_BLOCKS
    gap_at = (slots // 2) * SLOT_BLOCKS + 234
    errors, finals, snapshots = [], [], []
    counts = Counter()
    queue_peaks = Counter()
    finished = threading.Event()

    def transcript(key, role, start, original, translation, final):
        counts["transcript_events"] += 1
        if final:
            finals.append({"key": key, "role": role, "start": start,
                           "de": original, "ru": translation})

    def tips(options):
        if len(options) == 3:
            counts["reply_sets"] += 1
            counts["reply_options"] += len(options)

    def signal(callback):
        return SimpleNamespace(emit=callback)

    bridge = SimpleNamespace(transcript=signal(transcript), problem=signal(errors.append),
                             status=signal(lambda _: None), suggestions=signal(tips),
                             ended=signal(finished.set))

    def source(_output, _mic, _path, stop, origin):
        for i in range(total):
            due = origin + (i + 1) * BLOCK / RATE
            if stop.wait(max(0., due - perf_counter())):
                return
            start = i * BLOCK / RATE
            if i == gap_at:
                yield Gap(REMOTE, start, "Учебный разрыв")
            for role, packets in channels.items():
                yield Frame(role, start, packets.get(i, QUIET))
            for name, queue in queues.items():
                with queue._changed:
                    pending = len(queue._draft) + len(queue._final)
                queue_peaks[name] = max(pending, queue_peaks[name])
            counts["blocks_per_channel"] += 1
        engine.stop()

    models = Models()
    engine = Engine(bridge, models, source=source)
    queues = {"asr": engine._asr, "mt": engine._mt, "replies": engine._tips}
    started = perf_counter()
    process = psutil.Process()
    monitor_errors = []
    engine.start(None, None, "synthetic", "Gespräch über einen B2-Kurs und eine Bewerbung.", [])
    try:
        while not finished.wait(1):
            elapsed = perf_counter() - started
            if elapsed > slots * 8 + 180:
                raise TimeoutError("Test exceeded warmup and final drain allowance")
            row = {"elapsed_s": round(elapsed, 2), "counts": dict(counts)}
            try:
                row.update(sample_hardware(process))
            except (OSError, ValueError, subprocess.SubprocessError, psutil.Error) as error:
                if not monitor_errors:
                    monitor_errors.append(str(error))
            if not snapshots or int(elapsed // 60) > int(snapshots[-1]["elapsed_s"] // 60):
                print(row, flush=True)
            snapshots.append(row)
    finally:
        engine.stop()
        models.close()
    elapsed = perf_counter() - started
    matched = []
    exact = Counter()
    for sample in expected:
        matches = [f for f in finals if f["role"] == sample["role"]
                   and sample["start"] - .16 <= f["start"] < sample["end"]]
        if len(matches) == 1 and matches[0]["de"] and (sample["role"] == LOCAL or matches[0]["ru"]):
            matched.append(matches[0]["key"])
            if re.findall(r"\w+", matches[0]["de"].casefold()) == re.findall(r"\w+", sample["text"].casefold()):
                exact[sample["role"]] += 1
    gaps = [f for f in finals if f["role"] == "Система"]
    readings = [r for r in snapshots if "tree_rss_mib" in r]
    peak = {key: max((r[key] for r in readings), default=None)
            for key in ("tree_rss_mib", "gpu_total_used_mib")}
    duplicates = len(finals) - len({f["key"] for f in finals})
    ok = (len(matched) == len(expected) == len(finals) - 1 and not duplicates
          and len(gaps) == 1 and counts["blocks_per_channel"] == total
          and counts["reply_sets"] > 0 and not errors and not monitor_errors
          and not engine._current and not engine._epochs)
    report = dict(passed=ok, elapsed_s=round(elapsed, 3), audio_s=slots * 8,
                  warmup_s=round(engine.origin_perf - started, 3) if engine.origin_perf else None,
                  matched=len(matched), expected=len(expected), roles=dict(Counter(f["role"] for f in finals)),
                  exact_originals_ignoring_punctuation=dict(exact),
                  gaps=len(gaps), duplicate_final_keys=duplicates, counts=dict(counts), peak=peak,
                  waiting_queue_peaks_sampled_32ms=dict(queue_peaks), errors=errors,
                  monitor_errors=monitor_errors, retained_active=len(engine._current),
                  retained_epochs=len(engine._epochs), snapshots=snapshots, finals=finals)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print({k: v for k, v in report.items() if k not in ("snapshots", "finals")}, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, default=75, help="Eight-second slots (default 75 = ten minutes)")
    parser.add_argument("--output", type=Path, default=Path(".bench/real-soak.json"))
    args = parser.parse_args()
    if args.slots < 2:
        parser.error("At least two slots are needed to exercise replies and a gap.")
    raise SystemExit(run(args.slots, args.output))
