"""Compare one installed reply model on the shared fictional Jobcenter calls.

From the app directory, run with python -m tools.compare_replies MODEL --output FILE.
Run the installed models in separate processes, one at a time.
"""
import argparse
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from translatephone import models as app


FIXTURE = Path(__file__).parent / "fixtures" / "jobcenter_replies.json"
COLD_CASE = {
    "id": "first_request",
    "context": "Хочу уточнить, на каком языке мне удобнее беседовать сегодня.",
    "history": [["Я", "Ich möchte das Gespräch auf Deutsch führen."]],
    "de": "Welche Sprache bevorzugen Sie für dieses Gespräch?",
    "ru": "Какой язык вы предпочитаете для этого разговора?",
}


def load_cases():
    raw = FIXTURE.read_bytes()
    cases = json.loads(raw)
    if len({case["id"] for case in cases}) != len(cases) or len(cases) < 10:
        raise ValueError("Expected at least ten cases, each with a unique id.")
    for case in cases:
        if not all(case[key] for key in ("context", "history", "de", "ru", "target", "avoid")):
            raise ValueError(f"Incomplete fixture: {case['id']}")
        if any(role not in {"Я", "Собеседник"} or not line for role, line in case["history"]):
            raise ValueError(f"Invalid history: {case['id']}")
    return cases, hashlib.sha256(raw).hexdigest()


def measure_case(models, case):
    history = [{"role": role, "original": line} for role, line in case["history"]]
    inserted = set()
    original_fill = app._complete_reply_set

    def observe_fill(choices, latest):
        # The application fills missing slots before and again after translating replies.
        # A fixed phrase chosen by the model itself is not an inserted fallback.
        result = original_fill(choices, latest)
        supplied = {de for de, _ in choices}
        inserted.update(de for de, _ in result if de not in supplied)
        return result

    row = {"id": case["id"], "options": [], "fallback_count": 0, "error": None}
    with patch.object(app, "_complete_reply_set", observe_fill):
        started = perf_counter()

        def first_visible(choices):
            if choices and "first_s" not in row:
                row["first_s"] = round(perf_counter() - started, 6)

        try:
            choices = models.suggest(case["context"], history, case["de"], case["ru"], on_update=first_visible)
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
            choices = []
        row["seconds"] = round(perf_counter() - started, 6)
    row["options"] = [{"de": de, "ru": ru, "fallback": de in inserted} for de, ru in choices]
    row["fallback_count"] = sum(option["fallback"] for option in row["options"])
    if row["error"] is None and (len(choices) != 3 or len({de for de, _ in choices}) != 3
                                 or any(not de.strip() or not ru.strip() for de, ru in choices)):
        row["error"] = "Expected three distinct German replies with Russian meanings."
    return row


def summarize(rows):
    successes = [row for row in rows if row["error"] is None]
    times = sorted(row["seconds"] for row in successes)
    return {
        "cases": len(rows), "complete": len(times),
        "options": sum(len(row["options"]) for row in rows),
        "fallback_count": sum(row["fallback_count"] for row in rows),
        "mean_s": round(statistics.mean(times), 6) if times else None,
        "median_s": round(statistics.median(times), 6) if times else None,
        "p95_s": times[math.ceil(.95 * len(times)) - 1] if times else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=app.REPLY_MODELS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cases, digest = load_cases()
    models = app.Models(reply_model=args.model)
    try:
        started = perf_counter()
        models.prepare()
        preparation = perf_counter() - started

        started = perf_counter()
        models._replies.warm()
        reply_load = perf_counter() - started
        cold = measure_case(models, COLD_CASE)
        cold_elapsed = reply_load + cold["seconds"]
        print(f"{args.model}: ASR + MT {preparation:.2f}s, first replies including model load "
              f"{cold_elapsed:.2f}s", flush=True)
        if cold["error"]:
            raise RuntimeError(f"Warm-up request failed: {cold['error']}")

        rows = []
        for case in cases:
            result = measure_case(models, case)
            rows.append({**case, **result})
            print(f"{case['id']} {result['seconds']:.2f}s, "
                  f"fallbacks={result['fallback_count']}, error={result['error']}", flush=True)
    finally:
        models.close()

    report = {
        "model": args.model, "weight": models._replies.filename,
        "tested_utc": datetime.now(timezone.utc).isoformat(),
        "fixture_sha256": digest, "fixture": FIXTURE.name,
        "timing": "Seconds from Models.suggest. first_s is the first published German/Russian pair. "
                  "seconds includes all three replies, validation and translation. No concurrent audio. "
                  "Warm latency summarizes complete sets only. p95 uses nearest rank.",
        "prepare_asr_mt_s": round(preparation, 6),
        "cold": {"qwen_load_s": round(reply_load, 6), "first_request": {**COLD_CASE, **cold},
                 "qwen_load_plus_first_request_s": round(cold_elapsed, 6)},
        "warm": summarize(rows), "cases": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["warm"]), flush=True)
    return int(report["warm"]["complete"] != len(cases))


if __name__ == "__main__":
    raise SystemExit(main())
