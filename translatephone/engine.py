"""Local live captions with independently scheduled ASR, translation and replies."""

from bisect import insort_right
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from threading import Condition, Event, RLock, Thread
from time import perf_counter

import numpy as np

from .audio import BLOCK, LOCAL, RATE, REMOTE, Frame, Gap, frames
from .caption_prefix import clause_break, compatible_prefix, stable_phrase
from .dictation import MAX_TEXT, Dictation, Request


DEFAULT_TURN_PAUSE = 3.0


@dataclass
class RemoteCaption:
    """One displayed speaker turn can contain several bounded recognition windows."""

    key: str
    start: float
    end: float
    # Registration order is acoustic order. Translations can finish in another order.
    parts: dict[str, tuple[str, str, bool]] = field(default_factory=dict)
    sealed: bool = False
    offer_replies: bool = True
    epoch: int = -1

    @property
    def complete(self):
        return self.sealed and all(done for _, _, done in self.parts.values())


class SileroDetector:
    """A channel's recurrent state, using the model shipped with faster-whisper."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self.session = get_vad_model().session
        self.context = np.zeros(64, np.float32)
        self.h = np.zeros((1, 1, 128), np.float32)
        self.c = np.zeros_like(self.h)
        self.voiced = False

    def __call__(self, samples: np.ndarray) -> bool:
        window = np.concatenate((self.context, samples))[None, :]
        prob, self.h, self.c = self.session.run(None, {"input": window, "h": self.h, "c": self.c})
        self.context = samples[-64:].copy()
        self.voiced = prob.item() >= (.30 if self.voiced else .47)
        return self.voiced


@dataclass
class Utterance:
    key: str
    role: str
    start: float
    speech_end: float
    samples: np.ndarray
    final: bool
    forced_boundary: bool
    early_pause: bool = False
    context_after: float = -1.
    quiet_preview: bool = False
    card: RemoteCaption | None = None


class Segmenter:
    """Emit replaceable drafts during speech, keeping a short acoustic pre-roll."""

    min_voiced_blocks = 3

    def __init__(self, role: str):
        self.role = role
        self.pre = deque(maxlen=6)
        self.audio = []
        self.ordinal = 0
        self.start = self.speech_end = self.next_preview = 0.
        self.voiced_blocks = 0
        self.last_voiced_block = 0
        self.preview_end = None
        self.quiet_end = None
        self.pause_seconds = DEFAULT_TURN_PAUSE if role == REMOTE else .36
        self.context_after = -1.

    @property
    def active(self):
        return bool(self.audio)

    def feed(self, frame: Frame, voiced: bool, *, allow_preview=True) -> list[Utterance]:
        if not self.active:
            if not voiced:
                self.pre.append(frame.samples)
                return []
            self.audio.extend(self.pre)
            self.pre.clear()
            self.start = frame.start
            # Own-channel ASR detects German or English from a second of audio.
            self.next_preview = self.start + (.34 if self.role == REMOTE else 1.)
            self.ordinal += 1
            self.voiced_blocks = 0
            self.preview_end = None
            self.quiet_end = None
        self.audio.append(frame.samples)
        end = frame.start + BLOCK / RATE
        if voiced:
            self.speech_end = end
            self.voiced_blocks += 1
            self.last_voiced_block = len(self.audio)
        duration = end - self.start
        pause = end - self.speech_end
        split_long = (voiced and duration >= 14) or (self.speech_end - self.start >= 9 and pause >= .16)
        if pause >= self.pause_seconds or split_long or (self.voiced_blocks < self.min_voiced_blocks and pause >= .36):
            final = self.finish(forced=split_long)
            return [final] if final else []
        if self.voiced_blocks < self.min_voiced_blocks or not allow_preview:
            return []
        if not voiced:
            draft = self.pause_preview(pause)
            return [draft] if draft else []
        if end >= self.next_preview:
            if self.role == REMOTE:
                # Translation needs successive hypotheses to identify a stable prefix.
                self.next_preview = self.start + .58 if duration < .58 else end + .45
            else:
                self.next_preview = end + 1.
            return [self._job(False, False)]
        return []

    def pause_preview(self, silence):
        if self.role != REMOTE or not self.active or self.voiced_blocks < self.min_voiced_blocks:
            return None
        settled = silence >= .36
        if not settled and (silence < .096 or self.preview_end == self.speech_end):
            return None
        if settled and self.quiet_end == self.speech_end:
            return None
        self.preview_end = self.speech_end
        if settled:
            self.quiet_end = self.speech_end
        job = self._job(False, False)
        job.early_pause = True
        job.quiet_preview = settled
        return job

    def _job(self, final, forced):
        # Keep the acoustic tail for decoding, independent of the visible turn timeout.
        audio = self.audio[:self.last_voiced_block + 6]
        return Utterance(f"{self.role}-{self.ordinal}", self.role, self.start, self.speech_end,
                         np.concatenate(audio), final, forced, context_after=self.context_after)

    def finish(self, forced=False):
        if not self.audio:
            return None
        job = self._job(True, forced) if self.voiced_blocks >= self.min_voiced_blocks else None
        self.audio.clear()
        self.pre.clear()
        return job


class WorkQueue:
    """Each utterance has at most one waiting job. Finals preempt queued drafts."""

    def __init__(self):
        self._draft = OrderedDict()
        self._final = OrderedDict()
        self._background = None
        self._closed = False
        self._changed = Condition()

    def put(self, key, item, final=False):
        with self._changed:
            if self._closed:
                return
            if final:
                self._draft.pop(key, None)
                self._final[key] = item
            elif key not in self._final:
                self._draft[key] = item
            self._changed.notify()

    def background(self, item):
        with self._changed:
            if not self._closed:
                self._background = item
                self._changed.notify()

    def close(self):
        with self._changed:
            self._closed = True
            self._changed.notify_all()

    def __iter__(self):
        while True:
            with self._changed:
                self._changed.wait_for(lambda: self._final or self._draft
                                       or self._background is not None or self._closed)
                pending = self._final or self._draft
                if pending:
                    _, item = pending.popitem(last=False)
                elif self._background is not None:
                    item, self._background = self._background, None
                else:
                    return
            yield item
            del item


@dataclass
class Revision:
    turn: Utterance
    epoch: int
    original: str = ""
    translation: str = ""
    translated_source: str = ""
    whole_translation: bool = False
    # A segment lasts up to 14 seconds. Keep its successful drafts until its final.
    drafts: dict[str, tuple[str, bool]] = field(default_factory=dict)

    def best_prefix(self, source, *, boundary_only=False):
        words = source.split()
        for prefix in sorted(self.drafts, key=len, reverse=True):
            n = len(prefix.split())
            if compatible_prefix(prefix, source) and (not boundary_only or clause_break(words, n)):
                return prefix
        return ""


class ReplyChoices(list):
    """A queued GUI event can arrive after the reader has selected another model."""

    def __init__(self, choices, model_generation, display_generation=None):
        super().__init__(choices)
        self.model_generation = model_generation
        self.display_generation = display_generation


class Engine:
    """One capture session. All expensive operations execute outside the UI thread."""

    def __init__(self, bridge, models, *, source=frames, detector_factory=SileroDetector,
                 enable_suggestions=True, turn_pause=DEFAULT_TURN_PAUSE):
        self.bridge = bridge
        self.models = models
        self.source = source
        self.detector_factory = detector_factory
        self.origin_perf = 0.
        self.metrics = {}
        self.ready = Event()
        self.enable_suggestions = enable_suggestions
        self.turn_pause = turn_pause
        self._remote_card = None
        self._lock = RLock()
        self._stop = Event()
        self._epochs = {}
        self._current = {}
        self._epoch = 0
        self.reply_model_generation = 0
        self.reply_display_generation = 0
        self._switching_reply_model = False
        self._last_reply_trigger = None
        self._context = ""
        self._history = []
        self._previous_calls = []
        self._last_voiced = 0.
        self._asr = WorkQueue()
        self._mt = WorkQueue()
        self._tips = WorkQueue()
        self._dictation_mt = WorkQueue()
        self._dictation = Dictation(lambda req, audio: self._asr.background((req, audio)), self._report_dictation)
        self._has_mic = False
        self._notified_errors = set()
        self._started = False

    def start(self, output_index, mic_index, file_path, context, history):
        if self._started:
            raise RuntimeError("Для следующего звонка нужна новая сессия.")
        self._started = True
        self._has_mic = mic_index is not None and not file_path
        self._context = context
        self._previous_calls = list(history or [])
        Thread(target=self._run, args=(output_index, mic_index, file_path), daemon=True).start()

    def stop(self):
        self._stop.set()
        self.cancel_dictation()
        self._invalidate_tips()

    def begin_dictation(self, *, suppress_only=False):
        """Shield the local lane immediately; collect audio only after call mute is verified."""
        with self._lock:
            if self._stop.is_set() or not self.ready.is_set() or not self._has_mic:
                return None
            return self._new_dictation(record=not suppress_only, suppress_only=suppress_only).number

    def finish_dictation(self):
        with self._lock:
            self._dictation.release(perf_counter() - self.origin_perf)

    def cancel_dictation(self):
        with self._lock:
            self._dictation.cancel(perf_counter() - self.origin_perf)
            self._asr.background(None)
            self._dictation_mt.background(None)

    def _new_dictation(self, *, record=False, suppress_only=False):
        self.cancel_dictation()
        return self._dictation.request(perf_counter() - self.origin_perf, record, suppress_only=suppress_only)

    def translate_dictation_text(self, text):
        with self._lock:
            if self._stop.is_set() or not self.ready.is_set():
                return None
            request = self._new_dictation()
            self._submit_private_text(request, text.strip())
            return request.number

    def _submit_private_text(self, request, text):
        if not text:
            self._report_dictation(request, "error", "", "Введите текст или повторите фразу в микрофон.")
        elif len(text) > MAX_TEXT:
            self._report_dictation(request, "error", "", f"Разделите текст на части до {MAX_TEXT} знаков.")
        else:
            self._report_dictation(request, "translating", text, "")
            self._dictation_mt.background((request, text))

    def _report_dictation(self, request, phase, text, detail):
        with self._lock:
            if not request.stop.is_set() and not self._stop.is_set():
                self.bridge.dictation.emit(request.number, phase, text, detail)

    def set_context(self, context):
        with self._lock:
            self._context = context
            self._revise_pending_turns()

    def begin_reply_model_switch(self):
        with self._lock:
            self.reply_model_generation += 1
            self._switching_reply_model = True
            self._revise_pending_turns(keep_trigger=True)

    def finish_reply_model_switch(self, success):
        with self._lock:
            if not self._switching_reply_model:
                return
            self._switching_reply_model = False
            if success and self._last_reply_trigger is not None and not self._stop.is_set():
                self._tips.put("latest", (self._epoch, self._last_reply_trigger))

    def _revise_pending_turns(self, *, keep_trigger=False):
        previous = self._epoch
        self._invalidate_tips(keep_trigger=keep_trigger)
        for key, epoch in self._epochs.items():
            if epoch == previous:
                self._epochs[key] = self._epoch
                if key in self._current:
                    self._current[key].epoch = self._epoch

    def _invalidate_tips(self, *, clear_display=True, keep_trigger=False):
        with self._lock:
            self._epoch += 1
            if not keep_trigger:
                self._last_reply_trigger = None
            if self.enable_suggestions and clear_display:
                self.reply_display_generation += 1
                self.bridge.suggestions.emit(ReplyChoices([], self.reply_model_generation, self.reply_display_generation))
        cancel = getattr(self.models, "cancel_suggestions", None)
        if self.enable_suggestions and cancel:
            cancel()

    def _error_once(self, stage, error):
        with self._lock:
            if stage not in self._notified_errors:
                self._notified_errors.add(stage)
                self.bridge.problem.emit(f"{stage}: {error}")

    def _run(self, output, mic, path):
        workers = []
        parts = {role: Segmenter(role) for role in (REMOTE, LOCAL)}
        detectors = {}
        last_seen = {}
        last_level = {}
        last_context_break = -1.
        try:
            self.bridge.status.emit("Загрузка локальных моделей…")
            self.models.prepare()
            if self._stop.is_set():
                return
            detectors = {role: self.detector_factory() for role in parts}
            for target in (self._recognize, self._translate, self._suggest, self._translate_private):
                worker = Thread(target=target, daemon=True)
                worker.start()
                workers.append(worker)
            self.origin_perf = perf_counter()
            self.ready.set()
            self.bridge.status.emit("Учебное аудио" if path else "Ожидание речи")
            for frame in self.source(output, mic, path, self._stop, self.origin_perf):
                now = perf_counter() - self.origin_perf
                remote = parts[REMOTE]
                remote.pause_seconds = self.turn_pause
                private = False
                if isinstance(frame, Frame) and frame.role == LOCAL:
                    with self._lock:
                        private, reset = self._dictation.ingest(frame)
                        if reset:
                            # Only pre-hold audio has reached this segmenter.
                            self._finish(parts[LOCAL], forced=True)
                            parts[LOCAL].pre.clear()
                            detectors[LOCAL] = self.detector_factory()
                for channel, seen in last_seen.items():
                    part = parts[channel]
                    if now - seen < .12 or not (part.active or (channel == REMOTE and self._remote_card)):
                        continue
                    if channel == REMOTE and now - part.speech_end < self.turn_pause:
                        self._submit(part.pause_preview(now - part.speech_end))
                    elif now - seen >= (.12 if channel == REMOTE else .5):
                        self._finish(part)
                        detectors[channel] = self.detector_factory()
                if frame is None or now - last_seen.get(LOCAL, 0) > .5:
                    with self._lock:
                        self._dictation.idle(now)
                if frame is None:
                    continue
                role = frame.role
                if isinstance(frame, Gap):
                    last_context_break = max(last_context_break, frame.start)
                    self._invalidate_tips()
                    affected = (role,) if role in parts else parts
                    for channel in affected:
                        self._finish(parts[channel], forced=True)
                        detectors[channel] = self.detector_factory()
                    self.bridge.transcript.emit(f"gap-{role}-{frame.start}", "Система",
                                                frame.start, frame.reason, "", True)
                    continue
                part = parts[role]
                last_seen[role] = now
                self._update_level(role, frame.samples, now, last_level)
                if private:
                    continue
                if role == REMOTE and (part.active or self._remote_card) and frame.start - part.speech_end >= self.turn_pause:
                    self._finish(part)
                voiced = detectors[role](frame.samples)
                if voiced:
                    with self._lock:
                        self._last_voiced = perf_counter()
                    if role == LOCAL:
                        last_context_break = max(last_context_break, frame.start + BLOCK / RATE)
                if voiced and not part.active and role == REMOTE:
                    part.context_after = last_context_break
                allow_preview = role == REMOTE or not parts[REMOTE].active
                turns = part.feed(frame, voiced, allow_preview=allow_preview)
                if voiced and part.voiced_blocks == part.min_voiced_blocks:
                    # Keep displayed choices while the user reads. Cancel work for
                    # the old exchange only once this channel has confirmed speech.
                    self._invalidate_tips(clear_display=role == REMOTE)
                    with self._lock:
                        self._epochs[f"{role}-{part.ordinal}"] = self._epoch
                if (role == LOCAL and voiced and part.voiced_blocks >= part.min_voiced_blocks
                        and (remote.active or self._remote_card) and frame.start >= remote.speech_end
                        and part.start >= (self._remote_card.start if self._remote_card else remote.start)):
                    self._finish(remote, forced=True)
                for turn in turns:
                    self._submit(turn)
        except Exception as error:
            self._error_once("Обработка звука", error)
        finally:
            self.ready.clear()
            self.cancel_dictation()
            self._dictation_mt.close()
            for part in parts.values():
                self._finish(part)
            for queue, worker in zip((self._asr, self._mt, self._tips), workers):
                queue.close()
                if queue is self._tips:
                    # A slow optional reply must not hold up saving a call.
                    worker.join(0 if self._stop.is_set() else 12)
                else:
                    worker.join()
            if len(workers) == 4:
                workers[-1].join()
            self._stop.set()
            with self._lock:
                self._epoch += 1
            self.bridge.ended.emit()

    def _update_level(self, role, samples, now, last_level):
        signal = getattr(self.bridge, "level", None)
        if signal is not None and now - last_level.get(role, -1) > .12:
            last_level[role] = now
            signal.emit(role, float(np.sqrt(np.mean(samples**2))))

    def _submit(self, turn):
        if turn:
            if turn.role == REMOTE:
                with self._lock:
                    if self._remote_card is None:
                        self._remote_card = RemoteCaption(turn.key, turn.start, turn.speech_end)
                    turn.card = self._remote_card
                    turn.card.end = turn.speech_end
                    turn.card.parts.setdefault(turn.key, ("", "", False))
                    if turn.final and not turn.forced_boundary:
                        self._seal_remote()
            self._asr.put(turn.key, turn, turn.final)

    def _finish(self, part, forced=False):
        if part.active:
            turn = part.finish(forced)
            if turn:
                self._submit(turn)
        if part.role == REMOTE:
            with self._lock:
                self._seal_remote(offer_replies=not forced)

    def _seal_remote(self, *, offer_replies=True):
        card = self._remote_card
        if card is not None:
            self._remote_card = None
            card.sealed = True
            card.offer_replies = offer_replies
            if card.complete:
                self._publish_card(card)

    def _publish_card(self, card):
        original = " ".join(de for de, _, _ in card.parts.values() if de)
        if not original:
            return
        translation = " ".join(ru for _, ru, _ in card.parts.values() if ru)
        self._publish(card.key, REMOTE, card.start, card.end, original, translation,
                      card.complete, card.epoch if card.offer_replies else -1)

    def _emit(self, state, final):
        turn = state.turn
        if turn.card is not None:
            card = turn.card
            card.parts[turn.key] = (state.original, state.translation, final)
            if turn.key == next(reversed(card.parts)):
                card.epoch = state.epoch
            self._publish_card(card)
        else:
            self._publish(turn.key, turn.role, turn.start, turn.speech_end, state.original,
                          state.translation, final, -1 if turn.forced_boundary else state.epoch)
        if final:
            self._epochs.pop(turn.key, None)
            self._current.pop(turn.key, None)

    def _publish(self, key, role, start, end, original, translation, final, epoch):
        now = perf_counter() - self.origin_perf
        metric = self.metrics.setdefault(key, {"start": start})
        metric["speech_end"] = end
        metric.setdefault("first_de", now)
        if translation:
            metric.setdefault("first_ru", now)
            if final:
                metric["final_ru"] = now
        self.bridge.transcript.emit(key, role, start, original, translation, final)
        if final:
            entry = {"key": key, "start": start, "role": role, "original": original,
                     "translation": translation, "ru": translation}
            insort_right(self._history, entry, key=lambda row: row["start"])
            acknowledgement = original.strip(" .,!?").casefold() in ("ja", "okay", "ok", "mhm", "aha")
            if (self.enable_suggestions and not acknowledgement and
                    role == REMOTE and translation and epoch == self._epoch and not self._stop.is_set()):
                self._last_reply_trigger = entry
                if not self._switching_reply_model:
                    self._tips.put("latest", (epoch, entry))

    def _recognize(self):
        # This single worker sees each channel's finals in capture order. Its
        # last German original is available even if translation is still busy.
        previous_start, previous_remote = -1., ""
        for turn in self._asr:
            if isinstance(turn, tuple):
                self._recognize_private(*turn)
                del turn
                continue
            with self._lock:
                previous_state = self._current.get(turn.key)
                reuse_asr = ((turn.final or turn.quiet_preview) and previous_state and previous_state.turn.early_pause
                             and previous_state.turn.speech_end == turn.speech_end)
                text = previous_state.original if reuse_asr else ""
            try:
                if not text:
                    text = self.models.transcribe(turn.samples, turn.role).strip()
            except Exception as error:
                self._error_once("Распознавание", error)
                text = ""
            with self._lock:
                state = self._current.get(turn.key)
                if not text:
                    if not turn.final:
                        continue
                    if state is None:
                        self._epochs.pop(turn.key, None)
                        if turn.card is not None:
                            turn.card.parts[turn.key] = ("", "", True)
                            if turn.card.complete:
                                self._publish_card(turn.card)
                        if turn.role == REMOTE:
                            previous_start, previous_remote = turn.start, ""
                        continue
                    text = state.original
                if state is None:
                    state = Revision(turn, self._epochs.get(turn.key, -1))
                    self._current[turn.key] = state
                previous = state.original
                state.turn = turn
                state.original = text
                if state.translated_source and not compatible_prefix(state.translated_source, text):
                    state.translated_source = state.best_prefix(text)
                    state.translation, state.whole_translation = state.drafts.get(state.translated_source, ("", False))
                if turn.role == LOCAL:
                    if previous != text or turn.final:
                        self._emit(state, turn.final)
                    continue
                target = text if (turn.final or turn.quiet_preview) else stable_phrase(previous, text, early_pause=turn.early_pause)
                if turn.final:
                    reuse = bool(state.translation and state.whole_translation and target == state.translated_source)
                else:
                    reuse = bool(state.translation and compatible_prefix(target, state.translated_source))
                if previous != text or turn.final:
                    self._emit(state, turn.final and reuse)
                if target and not reuse:
                    continuation = ""
                    if (turn.context_after <= previous_start < turn.start
                            and (previous_remote.endswith(",") or target[0].islower())):
                        continuation = previous_remote
                    self._mt.put(turn.key, (turn.key, target, continuation), turn.final)
                if turn.final:
                    previous_start, previous_remote = turn.start, text[-240:]

    def _recognize_private(self, request: Request, audio):
        if request.stop.is_set():
            return
        try:
            text = self.models.transcribe_dictation(audio).strip()
        except Exception as error:
            self._report_dictation(request, "error", "", f"Ошибка распознавания: {error}")
            return
        with self._lock:
            if not request.stop.is_set():
                self._submit_private_text(request, text)

    def _translate_private(self):
        for request, text in self._dictation_mt:
            if request.stop.is_set():
                continue
            try:
                german = self.models.translate_dictation(text, request.stop).strip()
            except Exception as error:
                self._report_dictation(request, "error", text, f"Ошибка перевода: {error}")
                continue
            if german:
                self._report_dictation(request, "ready", text, german)
            else:
                self._report_dictation(request, "error", text, "Перевод пуст. Проверьте русский текст.")

    def _translate(self):
        for key, source, continuation in self._mt:
            with self._lock:
                state = self._current.get(key)
                if not self._accepts_translation(state, source):
                    continue
                # A split draft is useful while someone is speaking. At the final
                # the translator needs the entire sentence, including any corrections.
                base = "" if state.turn.final else state.best_prefix(source, boundary_only=True)
                segment = source
                leading_ru = ""
                if base:
                    words = source.split()
                    n = len(base.split())
                    segment = " ".join(words[n:])
                    continuation = " ".join(words[:n])
                    leading_ru = state.drafts[base][0]
            try:
                if continuation:
                    translation = self.models.translate(segment, continuation).strip()
                else:
                    translation = self.models.translate(segment).strip()
            except Exception as error:
                self._error_once("Перевод", error)
                translation = ""
            with self._lock:
                state = self._current.get(key)
                if not self._accepts_translation(state, source) or (base and state.turn.final):
                    continue
                if not translation and not state.turn.final:
                    continue
                if leading_ru:
                    translation = f"{leading_ru} {translation}"
                state.translated_source = source
                state.translation = translation
                state.whole_translation = not base
                if translation and not state.turn.final:
                    state.drafts[source] = (translation, not base)
                self._emit(state, state.turn.final)

    @staticmethod
    def _accepts_translation(state, source):
        if state is None:
            return False
        if state.turn.final:
            return state.original == source
        return compatible_prefix(source, state.original)

    def _reply_input_after_pause(self, epoch, trigger):
        while True:
            with self._lock:
                if epoch != self._epoch or self._stop.is_set():
                    return None
                delay = self._last_voiced + .75 - perf_counter()
                if delay <= 0:
                    # Either channel may have finalized during the pause. Turn keys
                    # identify the trigger only within this call.
                    history = self._previous_calls.copy()
                    history.extend(row for row in self._history if row["key"] != trigger["key"])
                    return self._context, history, trigger["original"], trigger["translation"]
            self._stop.wait(delay)

    def _suggest(self):
        for epoch, trigger in self._tips:
            reply_input = self._reply_input_after_pause(epoch, trigger)
            if reply_input is None:
                continue
            published = []

            def publish(choices):
                with self._lock:
                    if not choices or choices == published or epoch != self._epoch or self._stop.is_set():
                        return
                    published[:] = choices
                    metric = self.metrics.get(trigger["key"])
                    if metric is not None:
                        now = perf_counter() - self.origin_perf
                        metric.setdefault("first_reply", now)
                        if len(choices) == 3:
                            metric.setdefault("full_replies", now)
                    self.bridge.suggestions.emit(ReplyChoices(choices, self.reply_model_generation,
                                                              self.reply_display_generation))

            try:
                choices = self.models.suggest(*reply_input, on_update=publish)
                publish(choices)
            except Exception as error:
                with self._lock:
                    if epoch == self._epoch and not self._stop.is_set():
                        self._error_once("Подсказки", error)
                continue
