"""Replay an annotated WAV through the desktop UI and measure first paints.

Run from the repository root: python -m tools.benchmark samples/30-phrases.wav
The sibling JSON contains start/end seconds and the expected words for each phrase.
"""
import argparse
import json
import re
import sys
import tempfile
import wave
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

from translatephone.engine import Engine
from translatephone.models import DEFAULT_REPLY_MODEL, REPLY_MODELS, Models
from translatephone.ui import MainWindow


def quantiles(values):
    if not values:
        return {}
    return dict(n=len(values), mean=round(float(np.mean(values)), 3), p50=round(float(np.median(values)), 3),
                p95=round(float(np.percentile(values, 95)), 3), max=round(max(values), 3))


def word_error_rate(reference, actual):
    def words(text):
        return re.findall(r"\w+", text.casefold())
    expected, got = words(reference), words(actual)
    row = list(range(len(got) + 1))
    for i, word in enumerate(expected, 1):
        following = [i]
        for j, other in enumerate(got, 1):
            following.append(min(following[-1] + 1, row[j] + 1, row[j - 1] + (word != other)))
        row = following
    return row[-1] / max(1, len(expected))


def build_report(engine, paints, annotations):
    grouped = defaultdict(list)
    completed = set()
    for key, de, ru, final, when in paints:
        if key in completed:
            continue  # Archive reload may paint a previously finished card again.
        grouped[key].append((de, ru, final, when - engine.origin_perf))
        if final and ru:
            completed.add(key)
    results = []
    for annotation in annotations:
        start, end = annotation["start"], annotation["end"]
        keys = [key for key, m in engine.metrics.items() if start - .18 <= m["start"] < end]
        events = sorted((evt for key in keys for evt in grouped[key]), key=lambda e: e[3])
        complete = [evt for evt in events if evt[2] and evt[1]]
        result = dict(reference=annotation["text"], start=start, end=end)
        de = [evt for evt in events if evt[0]]
        ru = [evt for evt in events if evt[1]]
        if de:
            result["first_de"] = round(de[0][3] - start, 3)
            result["first_draft"] = de[0][0]
            words = re.findall(r"\w+", annotation["text"].casefold())
            for original, _, _, timestamp in de:
                shown = re.findall(r"\w+", original.casefold())
                if words and shown and shown[0] == words[0]:
                    result["first_matching_word"] = round(timestamp - start, 3)
                    break
        if ru:
            result["first_ru"] = round(ru[0][3] - start, 3)
            result["first_ru_draft"] = ru[0][1]
            result["ru_during_speech"] = ru[0][3] < end
        if complete:
            de_final = " ".join(evt[0] for evt in complete)
            result.update(final_ru=round(complete[-1][3] - end, 3), original=de_final,
                          translation=" ".join(evt[1] for evt in complete),
                          wer=round(word_error_rate(annotation["text"], de_final), 3))
        results.append(result)
    actual = " ".join(e[0] for key in sorted(grouped, key=lambda k: engine.metrics.get(k, {}).get("start", 0))
                      for e in grouped[key] if e[2] and e[1])
    reference = " ".join(a["text"] for a in annotations)
    return {
        "latency_seconds": {field: quantiles([r[field] for r in results if field in r])
                            for field in ("first_de", "first_matching_word", "first_ru", "final_ru")},
        "early_ru_count": sum(r.get("ru_during_speech", False) for r in results),
        "overall_wer": round(word_error_rate(reference, actual), 3),
        "utterances": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--output", type=Path, default=Path(".bench/results.json"))
    parser.add_argument("--screenshot", type=Path)
    parser.add_argument("--without-replies", action="store_true")
    parser.add_argument("--load-timeout", type=int, default=180,
                        help="Extra seconds allowed for model loading and finalization in addition to WAV duration.")
    parser.add_argument("--reply-model", choices=REPLY_MODELS, default=DEFAULT_REPLY_MODEL)
    options = parser.parse_args()
    annotations = json.loads(options.wav.with_suffix(".json").read_text("utf-8"))
    with wave.open(str(options.wav), "rb") as stream:
        duration = stream.getnframes() / stream.getframerate()
    options.output.parent.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv[:1])
    if sys.platform == "win32" and app.platformName() == "offscreen":
        for font in ("segoeui.ttf", "seguisb.ttf", "segoeuib.ttf"):
            QFontDatabase.addApplicationFont(str(Path("C:/Windows/Fonts") / font))
    app.setOrganizationName("TranslatePhoneTest")
    app.setApplicationName("Benchmark")
    app.setQuitOnLastWindowClosed(False)
    models = Models(reply_model=options.reply_model)
    engines, paints, errors, choices = [], [], [], []

    def factory(bridge):
        engine = Engine(bridge, models, enable_suggestions=not options.without_replies)
        engines.append(engine)
        bridge.problem.connect(errors.append)
        def record_choices(items):
            if items:
                choices.append({"audio_time": round(perf_counter() - engine.origin_perf, 3),
                                "options": items})
        bridge.suggestions.connect(record_choices)
        return engine

    with tempfile.TemporaryDirectory(prefix="translatephone-benchmark-") as archive:
        window = MainWindow(factory, lambda: ([], []), Path(archive))
        window.transcript_painted.connect(lambda *event: paints.append(event))
        window.session_ended.connect(lambda: QTimer.singleShot(350, app.quit))
        window.show()
        begin = perf_counter()
        QTimer.singleShot(50, lambda: window.start_file(str(options.wav.resolve())))
        QTimer.singleShot(int((duration + options.load_timeout) * 1000), lambda: app.exit(2))
        code = app.exec()
        if not engines:
            raise RuntimeError("The application did not start the file session")
        engine = engines[-1]
        report = build_report(engine, paints, annotations)
        reply_delays, first_reply_delays = [], []
        for i, row in enumerate(annotations):
            # A new utterance can cancel outstanding suggestions for the previous turn.
            next_start = annotations[i+1]["start"] if i+1 < len(annotations) else float("inf")
            updates = [c for c in choices if row["end"] <= c["audio_time"] < next_start]
            if updates:
                first_reply_delays.append(updates[0]["audio_time"] - row["end"])
            full = next((c for c in updates if len(c["options"]) == 3), None)
            if full:
                reply_delays.append(full["audio_time"] - row["end"])
        report.update(reply_model=options.reply_model if not options.without_replies else None,
                      reply_delay=quantiles(reply_delays), first_reply_delay=quantiles(first_reply_delays),
                      errors=errors, duration=round(duration, 3), replies=choices,
                      ready_seconds=round(engine.origin_perf - begin, 3) if engine.origin_perf else None,
                      transcript_files=len(list(Path(archive).rglob("*.md"))))
        if options.screenshot:
            window.grab().save(str(options.screenshot))
        window.close()
        models.close()
        options.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
        print(report["latency_seconds"], "early RU", report["early_ru_count"], "errors", errors, flush=True)
        return code or int(not report["latency_seconds"]["final_ru"] or bool(errors))


if __name__ == "__main__":
    sys.exit(main())
