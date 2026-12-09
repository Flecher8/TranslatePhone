"""In-memory microphone capture windows, on the same monotonic clock as WASAPI."""

from collections import deque
from dataclasses import dataclass, field
from threading import Event

import numpy as np

from .audio import RATE


MAX_SECONDS = 30
MAX_TEXT = 1000


@dataclass
class Request:
    number: int
    stop: Event = field(default_factory=Event)


@dataclass
class Capture:
    request: Request
    start: float
    end: float | None = None
    blocks: list = field(default_factory=list)
    seen: bool = False
    finished: bool = False
    overflow: bool = False
    margin: float = 0.


class Dictation:
    """Accessed under the engine lock. Closed intervals also shield late packets."""

    def __init__(self, recognize, report):
        self.recognize = recognize
        self.report = report
        self.current = None
        self.number = 0
        self.windows = deque()

    def cancel(self, now):
        if self.current is not None:
            self.current.stop.set()
            self.current = None
        if self.windows:
            window = self.windows[-1]
            if window.end is None:
                window.end = now
            window.blocks.clear()
            window.finished = True

    def request(self, now, record=False, *, suppress_only=False):
        self.number += 1
        self.current = Request(self.number)
        if record or suppress_only:
            self.windows.append(Capture(self.current, now, finished=suppress_only))
        return self.current

    def release(self, now):
        if self.windows and self.windows[-1].end is None:
            window = self.windows[-1]
            window.end = now
            self.report(window.request, "recognizing", "", "")

    def ingest(self, frame):
        """An entire block touching a hold stays out of the public segmenter."""
        start = frame.start if frame.capture_start is None else frame.capture_start
        end = start + frame.samples.size / RATE
        earliest_start = start - frame.capture_margin
        private = reset = False
        overlaps_cancelled_hold = False
        # Keep recent closed intervals even after dispatch. Successive callback
        # timestamps can overlap slightly, including the last resampler flush.
        while self.windows and self.windows[0].end is not None and self.windows[0].end < earliest_start - 1.:
            expired = self.windows.popleft()
            self._finish(expired)
            reset |= not expired.seen
        for window in self.windows:
            if end <= window.start:
                break
            if not window.seen:
                window.seen = reset = True
            if window.end is None or earliest_start < window.end:
                private = True
                # A packet spanning mute confirmation can include pre-mute speech.
                # Keep it out of both the transcript and the new dictation.
                overlaps_cancelled_hold |= window.request.stop.is_set()
                window.margin = max(window.margin, frame.capture_margin)
                if not window.finished and not overlaps_cancelled_hold:
                    if min(end, window.end if window.end is not None else end) - window.start > MAX_SECONDS:
                        window.overflow = True
                        window.blocks.clear()
                    elif not window.overflow:
                        window.blocks.append(frame.samples)
            if window.end is not None and end - frame.capture_margin >= window.end:
                self._finish(window)
        return private, reset

    def idle(self, now):
        # An idle source has drained its capture queue. Allow a few callbacks for
        # resampler tails, but still finish if the selected device fell silent.
        for window in self.windows:
            if window.end is not None and now - window.end >= max(.15, window.margin + .05):
                self._finish(window)

    def _finish(self, window):
        if window.finished:
            return
        window.finished = True
        blocks, window.blocks = window.blocks, []
        if window.request.stop.is_set():
            return
        if window.overflow or window.end - window.start > MAX_SECONDS:
            self.report(window.request, "error", "", "Фраза длиннее 30 секунд. Повторите её по частям.")
        elif not blocks or not any(np.any(block) for block in blocks):
            self.report(window.request, "error", "", "Речь не обнаружена. Проверьте микрофон и повторите.")
        else:
            self.recognize(window.request, np.concatenate(blocks))
