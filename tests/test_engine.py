import threading
import unittest
import wave
from io import BytesIO
from itertools import count
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np

from translatephone.audio import BLOCK, LOCAL, RATE, REMOTE, DeviceUnavailable, Frame, Gap, frames
from translatephone.engine import Engine, Revision, Segmenter, Utterance, WorkQueue, stable_phrase


def frame(index, energy=0.5, role=REMOTE):
    return Frame(role, index * BLOCK / RATE, np.full(BLOCK, energy, np.float32))


def blocks(clock, role, energy, length):
    for _ in range(length):
        yield frame(next(clock), energy, role)


class SegmentTests(unittest.TestCase):
    def test_first_remote_preview_precedes_regular_cadence(self):
        part = Segmenter(REMOTE)
        previews = []
        for i in range(45):
            previews.extend(part.feed(frame(i), True))
        self.assertTrue(.32 <= previews[0].speech_end <= .36)
        self.assertGreaterEqual(len(previews), 3)
        self.assertTrue(.58 <= previews[1].speech_end < .62)
        self.assertLess(previews[2].speech_end - previews[1].speech_end, .5)

    def test_short_noise_burst_creates_no_draft_or_final(self):
        part = Segmenter(REMOTE)
        jobs = []
        for i in range(18):
            jobs.extend(part.feed(frame(i), i < 2))
        self.assertEqual(jobs, [])

    def test_pause_keeps_one_key_and_flushes_last_voice(self):
        part = Segmenter(REMOTE)
        jobs = []
        for i in range(145):
            voiced = 4 <= i < 48 and not 25 <= i < 29
            jobs.extend(part.feed(frame(i), voiced))
        self.assertGreater(len(jobs), 1)
        self.assertEqual({job.key for job in jobs}, {jobs[-1].key})
        self.assertTrue(jobs[-1].final)
        self.assertAlmostEqual(jobs[-1].speech_end, 48 * BLOCK / RATE)
        self.assertFalse(part.active)

    def test_last_audio_survives_manual_stop(self):
        part = Segmenter(REMOTE)
        for i in range(9):
            part.feed(frame(i), True)
        self.assertTrue(part.finish().final)
        self.assertIsNone(part.finish())

    def test_partial_translation_uses_meaningful_stable_words(self):
        self.assertEqual(stable_phrase('das kostet', 'das kostet wenig'), '')
        self.assertEqual(stable_phrase('Der Termin ist am Dienstag', 'Der Termin ist am Mittwoch'), '')
        self.assertEqual(stable_phrase('Das Angebot fehlt.', 'Das Angebot fehlt, deshalb'), 'Das Angebot fehlt,')
        self.assertEqual(stable_phrase('Über die Finanzierung', 'Über die Finanzierung haben wir'),
                         'Über die Finanzierung')

    def test_modal_and_negation_wait_for_the_german_predicate_even_at_a_short_pause(self):
        for partial in ('Wir können Ihren Antrag', 'Wir können den Antrag leider nicht.',
                        'Wir können diesen Kurs in diesem Semester.',
                        'Wir können uns in den kommenden', 'Wir können den roten Kurs',
                        'Wir können den langen und teuren Kurs',
                        'Wir haben Ihren Antrag', 'Die Förderung ist noch nicht.'):
            with self.subTest(partial=partial):
                self.assertEqual(stable_phrase(partial, partial, early_pause=True), '')
        complete = 'Wir können den Kurs nicht finanzieren,'
        self.assertEqual(stable_phrase('', complete + ' weil Unterlagen fehlen'), complete)

    def test_subordinate_clause_waits_for_its_verb(self):
        for fragment in ('weil uns noch zwei', 'damit wir über die Finanzierung'):
            self.assertEqual(stable_phrase(fragment, fragment, early_pause=True), '')
        sentence = 'weil wir den Kurs nicht finanzieren können.'
        self.assertEqual(stable_phrase(sentence, sentence), sentence)

    def test_suspected_new_modal_predicate_needs_acoustic_confirmation(self):
        prefix = 'Wir können Ihren Kurs in diesem Semester'
        self.assertEqual(stable_phrase(prefix, prefix + ' lernen.', early_pause=True), '')
        confirmed = prefix + ' nicht finanzieren.'
        self.assertEqual(stable_phrase(confirmed, confirmed), confirmed)

    def test_queue_coalesces_same_key_and_keeps_finals(self):
        queue = WorkQueue()
        queue.put('a', 1)
        queue.put('a', 2)
        queue.put('b', 3)
        queue.put('a', 4, final=True)
        queue.close()
        self.assertEqual(list(queue), [4, 3])


class Signal:
    def __init__(self):
        self.values = []
        self.written = threading.Event()
        self.changed = threading.Condition()

    def emit(self, *values):
        with self.changed:
            self.values.append(values)
            self.written.set()
            self.changed.notify_all()

    def wait_for(self, predicate):
        with self.changed:
            return self.changed.wait_for(lambda: any(predicate(*args) for args in self.values), 2)


class Bridge:
    def __init__(self):
        for name in ('transcript', 'suggestions', 'status', 'problem', 'ended'):
            setattr(self, name, Signal())


class Models:
    def prepare(self):
        pass

    def transcribe(self, audio, role):
        return 'Wir melden uns am Freitag.'

    def translate(self, text):
        return 'Мы свяжемся с вами в пятницу.'

    def suggest(self, context, history, original, translation, *, on_update=None):
        return [('Um wie viel Uhr?', 'В котором часу?')]


class PipelineTests(unittest.TestCase):
    def test_slow_first_translation_cannot_overwrite_the_next_part_of_a_long_turn(self):
        bridge = Bridge()
        engine = Engine(bridge, Models(), enable_suggestions=False)
        a = Utterance('remote-1', REMOTE, 1., 15., np.zeros(BLOCK), True, True)
        b = Utterance('remote-2', REMOTE, 15., 18., np.zeros(BLOCK), True, False)
        engine._submit(a)
        engine._submit(b)
        engine._emit(Revision(a, 0, 'Guten Tag.'), False)
        engine._emit(Revision(b, 0, 'Wie geht es Ihnen?', 'Как ваши дела?'), True)
        self.assertEqual(engine._history, [])
        engine._emit(Revision(a, 0, 'Guten Tag.', 'Добрый день.'), True)
        self.assertEqual([r for r in bridge.transcript.values if r[-1]],
                         [('remote-1', REMOTE, 1., 'Guten Tag. Wie geht es Ihnen?', 'Добрый день. Как ваши дела?', True)])
        self.assertEqual(len(engine._history), 1)

    def test_idle_loopback_still_translates_a_short_phrase_before_the_next_card(self):
        bridge = Bridge()
        def source(*_):
            for i in range(6):
                yield frame(i)
            # WASAPI may send no silent samples after the caller stops speaking.
            sleep(.65)
            yield None
            self.assertTrue(bridge.transcript.wait_for(lambda key, role, t, de, ru, final: ru and not final))
            for i in range(31, 45):
                yield frame(i)
        engine = Engine(bridge, Models(), source=source, enable_suggestions=False,
                        detector_factory=lambda: lambda data: data[0] > 0)
        engine.start(None, None, 'test', '', [])
        self.assertTrue(bridge.ended.written.wait(4))
        self.assertFalse(bridge.problem.values)
        self.assertEqual(len({row[0] for row in bridge.transcript.values}), 1)

    def test_remote_pause_groups_breaths_and_technical_splits_but_streams_both_languages(self):
        bridge = Bridge()
        clock = count()
        def source(*_):
            yield from blocks(clock, REMOTE, .5, 60)
            yield from blocks(clock, REMOTE, 0, 17)
            self.assertTrue(bridge.transcript.wait_for(lambda key, role, t, de, ru, final: de and ru and not final))
            self.assertFalse(any(row[-1] for row in bridge.transcript.values))
            yield from blocks(clock, REMOTE, 0, 48)
            yield from blocks(clock, REMOTE, .5, 490)
            yield from blocks(clock, REMOTE, 0, 97)
            yield from blocks(clock, REMOTE, .5, 16)

        engine = Engine(bridge, Models(), source=source, enable_suggestions=False,
                        detector_factory=lambda: lambda data: data[0] > 0)
        engine.start(None, None, 'test', '', [])
        self.assertTrue(bridge.ended.written.wait(5))
        self.assertFalse(bridge.problem.values)
        confirmed = [r for r in bridge.transcript.values if r[-1]]
        self.assertEqual(len(confirmed), 2)
        self.assertEqual(len({r[0] for r in bridge.transcript.values}), 2)
        self.assertEqual(len(engine._history), 2)
        self.assertGreaterEqual(confirmed[0][3].count('Freitag'), 2)
        self.assertGreaterEqual(confirmed[0][4].count('пятницу'), 2)

    def test_own_reply_and_audio_gap_close_pending_remote_card(self):
        def source(*_):
            clock = count()
            for role in (REMOTE, LOCAL, REMOTE):
                yield from blocks(clock, role, .5, 16)
                yield from blocks(clock, role, 0, 15)
            yield Gap(REMOTE, next(clock) * BLOCK / RATE, 'Пропуск')
            yield from blocks(clock, REMOTE, .5, 16)
        bridge = Bridge()
        engine = Engine(bridge, Models(), source=source, enable_suggestions=False,
                        detector_factory=lambda: lambda data: data[0] > 0)
        engine.start(None, None, 'test', '', [])
        self.assertTrue(bridge.ended.written.wait(4))
        self.assertFalse(bridge.problem.values)
        self.assertEqual([r['role'] for r in engine._history], [REMOTE, LOCAL, REMOTE, REMOTE])

    def test_inflight_affirmative_translation_is_rejected_after_negation_arrives(self):
        started, finish = threading.Event(), threading.Event()
        original = 'Wir finanzieren Ihren Kurs.'

        class SlowTranslation(Models):
            def transcribe(self, *_):
                return original

            def translate(self, *_):
                started.set()
                finish.wait(2)
                return 'Мы оплатим ваш курс.'

        bridge = Bridge()
        engine = Engine(bridge, SlowTranslation(), enable_suggestions=False)
        def decode():
            engine._asr = [Utterance('a', REMOTE, 0., 1., np.zeros(BLOCK), False, False, True)]
            engine._recognize()
        decode()
        worker = threading.Thread(target=engine._translate)
        worker.start()
        try:
            self.assertTrue(started.wait(1))
            original = 'Wir finanzieren Ihren Kurs nicht.'
            decode()
        finally:
            finish.set()
            engine._mt.close()
            worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertFalse(any(row[4] for row in bridge.transcript.values))

    def test_progressive_translation_keeps_complete_clause_until_final_and_retracts_corrections(self):
        first = 'Das Angebot fehlt.'
        second = 'Das Angebot fehlt, deshalb schreiben wir Ihnen.'
        corrected = 'Das Angebot fehlt, deshalb rufen wir morgen an.'
        second_ru = 'Поэтому мы вам напишем.'
        translations = {
            first: 'Предложение отсутствует.',
            'deshalb schreiben wir Ihnen.': second_ru,
            'deshalb rufen wir morgen an.': 'Поэтому мы позвоним завтра.',
            corrected: 'Предложения нет, поэтому мы позвоним вам завтра.',
        }
        requests = []
        class Captions(Models):
            def transcribe(self, *_):
                return original

            def translate(self, source, *context):
                requests.append((source, *context))
                return translations[source]

        bridge = Bridge()
        engine = Engine(bridge, Captions(), enable_suggestions=False)
        for index, (original, final) in enumerate(((first, False), (second, False),
                                                  (corrected, False), (corrected, True))):
            job = Utterance('a', REMOTE, 0., index + 1., np.zeros(BLOCK), final, False, not final)
            engine._asr = [job]
            engine._mt = WorkQueue()
            engine._recognize()
            if index == 2:
                self.assertEqual(bridge.transcript.values[-1][4], 'Предложение отсутствует.')
            engine._mt.close()
            engine._translate()
            if index == 1:
                self.assertEqual(bridge.transcript.values[-1][4], 'Предложение отсутствует. ' + second_ru)
        self.assertFalse(bridge.problem.values)
        self.assertEqual([r[0] for r in requests], list(translations))
        self.assertEqual(len(engine._history), 1)
        self.assertEqual(engine._history[0]['translation'], translations[corrected])

    def test_continuation_uses_preceding_remote_asr_even_while_translation_is_busy(self):
        translation_started = threading.Event()
        second_recognized = threading.Event()
        lines = {
            1: 'wir prüfen im Einzelfall, ' * 10 + 'wenn Sie die Unterlagen einreichen,',
            2: 'Können wir Ihren Antrag prüfen.',
            3: 'und die Finanzierung klären.',
            4: 'und weiter beraten.',
            5: 'und später entscheiden.',
            6: 'Sie erhalten einen Brief.',
            7: 'Ja.',
        }
        calls = []

        class PausedTranslation(Models):
            def transcribe(self, audio, role):
                marker = round(float(audio.max()) * 10)
                if marker == 2:
                    if not translation_started.wait(2):
                        raise RuntimeError('Previous translation did not start')
                    second_recognized.set()
                return lines[marker]

            def translate(self, text, *previous):
                if text == lines[1]:
                    translation_started.set()
                    if not second_recognized.wait(2):
                        raise RuntimeError('ASR waited for translation')
                calls.append((text, *previous))
                return 'Перевод'

        def source(*_):
            i = 0
            for marker in [1, 2, 3, 'gap', 4, 7, 5, 6]:
                if marker == 'gap':
                    yield Gap(REMOTE, i * BLOCK / RATE, 'Потеря звука')
                    continue
                role = LOCAL if marker == 7 else REMOTE
                for n in range(22):
                    sample = np.full(BLOCK, marker / 10 if n < 8 else 0, np.float32)
                    yield Frame(role, i * BLOCK / RATE, sample)
                    i += 1

        bridge = Bridge()
        engine = Engine(bridge, PausedTranslation(), source=source, enable_suggestions=False, turn_pause=.4,
                        detector_factory=lambda: lambda samples: samples[0] > 0)
        engine.start(None, None, 'test', '', [{'role': REMOTE, 'original': 'Letztes Gespräch,'}])
        self.assertTrue(bridge.ended.written.wait(3))
        self.assertFalse(bridge.problem.values)
        self.assertEqual(set(calls), {(lines[1],), (lines[2], lines[1][-240:]), (lines[3], lines[2]),
                                      (lines[4],), (lines[5],), (lines[6],)})

    def test_reopens_same_wasapi_device_and_marks_gap(self):
        attempts = []

        def reopen(output, mic, stop, origin, remembered):
            attempts.append(dict(remembered))
            if len(attempts) == 1:
                remembered[REMOTE] = "USB"
                yield frame(0)
                raise DeviceUnavailable("unplugged")
            yield frame(50)

        with patch('translatephone.audio._open_streams', new=reopen):
            packets = list(frames(10, None, None, threading.Event(), perf_counter()))
        self.assertEqual(attempts, [{}, {REMOTE: 'USB'}])
        self.assertEqual([type(p) for p in packets], [Frame, Gap, Gap, Frame])

    def test_short_thinking_pause_updates_text_without_requesting_a_reply(self):
        calls = []

        class Replies(Models):
            def suggest(self, *args, **kwargs):
                calls.append(args)
                return super().suggest(*args, **kwargs)

        def source(*_args):
            for i in range(80):
                yield frame(i, float(i < 28 or 34 <= i < 66))

        for enabled in (True, False):
            calls.clear()
            bridge = Bridge()
            engine = Engine(bridge, Replies(), source=source, enable_suggestions=enabled,
                            detector_factory=lambda: lambda data: data[0] > .1)
            engine.start(None, None, 'example', '', [])
            self.assertTrue(bridge.ended.written.wait(3))
            self.assertEqual(len(calls), int(enabled))
            self.assertEqual(len([value for value in bridge.transcript.values if value[-1]]), 1)

    def test_late_reply_after_either_speaker_resumes_is_discarded(self):
        class SlowReplies(Models):
            def suggest(self, *args, **kwargs):
                if not first_request.is_set():
                    first_request.set()
                    resumed.wait(2)
                    return [('Zu spät.', 'Устарело.')]
                return [('Welche Frist?', 'Какой срок?')]

        def source(*_args):
            for i in range(45):
                yield frame(i, float(i < 30))
            if not first_request.wait(2):
                raise RuntimeError('Missing initial reply request')
            for i in range(45, 48):
                yield frame(i, 1, next_role)
            resumed.set()
            for i in range(48, 91):
                yield frame(i, float(i < 75), next_role)

        for next_role in (LOCAL, REMOTE):
            with self.subTest(next_speaker=next_role):
                first_request = threading.Event()
                resumed = threading.Event()
                bridge = Bridge()
                engine = Engine(bridge, SlowReplies(), source=source, turn_pause=.4,
                                detector_factory=lambda: lambda data: data[0] > .1)
                engine.start(None, None, 'demo.wav', '', [])
                self.assertTrue(bridge.ended.written.wait(4))
                self.assertFalse(bridge.problem.values)
                self.assertTrue(first_request.is_set())
                expected = [[('Welche Frist?', 'Какой срок?')]] if next_role == REMOTE else []
                self.assertEqual([items for items, in bridge.suggestions.values if items], expected)
                self.assertEqual(len([value for value in bridge.transcript.values if value[-1]]), 2)

    def test_reading_tips_survive_own_speech_pauses_and_remote_noise(self):
        bridge = Bridge()
        choices = [('Bitte weiter.', 'Продолжайте.'), ('Wann genau?', 'Когда именно?'),
                   ('Welche Frist?', 'Какой срок?')]
        visible = []

        class ReadingModels(Models):
            def suggest(self, *_, **kwargs):
                return choices

            def transcribe(self, audio, role):
                if role == LOCAL:
                    return 'I can bring my documents.'
                return super().transcribe(audio, role)

        def source(*_):
            clock = count()
            yield from blocks(clock, REMOTE, .5, 20)
            yield from blocks(clock, REMOTE, 0, 15)
            self.assertTrue(bridge.suggestions.wait_for(bool))
            for _ in range(2):
                yield from blocks(clock, LOCAL, .5, 40)
                visible.append(bridge.suggestions.values[-1][0])
                yield from blocks(clock, LOCAL, 0, 18)
                visible.append(bridge.suggestions.values[-1][0])
            yield from blocks(clock, REMOTE, .5, 1)
            yield from blocks(clock, REMOTE, 0, 18)
            visible.append(bridge.suggestions.values[-1][0])
            yield from blocks(clock, REMOTE, .5, 3)
            visible.append(bridge.suggestions.values[-1][0])

        engine = Engine(bridge, ReadingModels(), source=source, turn_pause=.4,
                        detector_factory=lambda: lambda data: data[0] > 0)
        engine.start(None, None, 'test', '', [])
        self.assertTrue(bridge.ended.written.wait(5))
        self.assertFalse(bridge.problem.values)
        self.assertEqual(visible, [choices] * 5 + [[]])
        own = [row for row in bridge.transcript.values if row[1] == LOCAL and row[-1]]
        self.assertEqual([row[3] for row in own], ['I can bring my documents.'] * 2)

    def test_microphone_draft_is_visible_before_the_speaker_pauses(self):
        bridge = Bridge()

        def source(*_):
            clock = count()
            yield from blocks(clock, LOCAL, .5, 42)
            self.assertTrue(bridge.transcript.wait_for(lambda key, role, t, text, ru, final:
                                                      role == LOCAL and text and not ru and not final))
            yield from blocks(clock, LOCAL, 0, 15)

        engine = Engine(bridge, Models(), source=source, enable_suggestions=False,
                        detector_factory=lambda: lambda data: data[0] > 0)
        engine.start(None, None, 'test', '', [])
        self.assertTrue(bridge.ended.written.wait(4))
        self.assertFalse(bridge.problem.values)
        self.assertTrue(bridge.transcript.values[-1][-1])
        self.assertEqual(len({row[0] for row in bridge.transcript.values}), 1)

    def test_overlapping_speech_schedules_remote_drafts_and_both_finals(self):
        def source(*_):
            for i in range(65):
                for role in (REMOTE, LOCAL):
                    yield frame(i, float(i < 50), role)

        bridge = Bridge()
        engine = Engine(bridge, Models(), source=source, enable_suggestions=False,
                        detector_factory=lambda: lambda data: data[0] > 0)
        with patch.object(engine._asr, 'put', wraps=engine._asr.put) as submit:
            engine.start(None, None, 'test', '', [])
            self.assertTrue(bridge.ended.written.wait(3))
        self.assertFalse(bridge.problem.values)
        draft_roles = {job.role for (_, job, final), _ in submit.call_args_list if not final}
        self.assertEqual(draft_roles, {REMOTE})
        self.assertEqual({row[1] for row in bridge.transcript.values if row[-1]}, {LOCAL, REMOTE})

    def test_confirmed_history_reaches_suggestions_across_the_whole_chat(self):
        previous = [{'role': LOCAL, 'original': f'Previous {i}.'} for i in range(20)]
        histories = []

        class HistoryModels(Models):
            def transcribe(self, audio, role):
                return f'Current {round(float(audio.max()) * 100)}.'

            def suggest(self, context, history, original, translation, *, on_update=None):
                histories.append(([t['original'] for t in history], original))
                return super().suggest(context, history, original, translation)

        def source(*_):
            clock = count()
            for number in range(1, 20):
                role = LOCAL if number < 19 else REMOTE
                yield from blocks(clock, role, number / 100, 6)
                yield from blocks(clock, role, 0, 15)

        bridge = Bridge()
        engine = Engine(bridge, HistoryModels(), source=source,
                        detector_factory=lambda: lambda data: data[0] > 0)
        engine.start(None, None, 'test', '', previous)
        self.assertTrue(bridge.ended.written.wait(3))
        self.assertFalse(bridge.problem.values)
        self.assertEqual(histories, [([t['original'] for t in previous] +
                                      [f'Current {i}.' for i in range(1, 19)], 'Current 19.')])

    def test_generation_waits_for_quiet_and_includes_late_final_from_overlap(self):
        bridge = Bridge()
        requests = []
        last_local_voice = 0.
        same_question = 'Haben Sie ein Zertifikat?'
        answer = 'Ich habe mein Zertifikat dabei.'
        prior = [{'key': f'{REMOTE}-1', 'role': REMOTE, 'original': same_question}]

        class OverlapModels(Models):
            def transcribe(self, audio, role):
                return same_question if role == REMOTE else answer

            def suggest(self, context, history, original, translation, *, on_update=None):
                requests.append((perf_counter(), [row['original'] for row in history], original))
                return super().suggest(context, history, original, translation)

        def source(*_):
            nonlocal last_local_voice
            for i in range(30):
                yield frame(i, .5, LOCAL)
                if i >= 5:
                    yield frame(i, float(i < 15), REMOTE)
            self.assertTrue(bridge.transcript.wait_for(lambda key, role, t, text, ru, final:
                                                      role == REMOTE and final))
            # The microphone turn began first and outlasts the remote final by more
            # than the initial quiet timer. Keep its detector active throughout.
            for i in range(30, 60):
                sleep(BLOCK / RATE)
                last_local_voice = perf_counter()
                yield frame(i, .5, LOCAL)
            for i in range(60, 75):
                yield frame(i, 0, LOCAL)

        engine = Engine(bridge, OverlapModels(), source=source, turn_pause=.4,
                        detector_factory=lambda: lambda data: data[0] > 0)
        engine.start(None, None, 'test', '', prior)
        self.assertTrue(bridge.ended.written.wait(5))
        self.assertFalse(bridge.problem.values)
        self.assertEqual(len(requests), 1)
        when, history, question = requests[0]
        self.assertGreaterEqual(when - last_local_voice, .74)
        self.assertEqual((history, question), ([same_question, answer], same_question))

    def test_file_input_resamples_stereo_and_paces_delivery(self):
        file = BytesIO()
        rate = 44100
        t = np.arange(rate // 5) / rate
        mono = (3000 * np.sin(2 * np.pi * t * 440)).astype('<i2')
        with wave.open(file, 'wb') as out:
            out.setparams((2, 2, rate, 0, 'NONE', ''))
            out.writeframes(mono.repeat(2).tobytes())
        file.seek(0)
        origin = perf_counter()
        data = list(frames(None, None, file, threading.Event(), origin))
        elapsed = perf_counter() - origin
        self.assertGreaterEqual(elapsed, .19)
        self.assertTrue(all(f.samples.shape == (BLOCK,) for f in data))
        self.assertAlmostEqual(data[-1].start + BLOCK / RATE, .2, delta=BLOCK / RATE)
        signal = np.concatenate([f.samples for f in data])
        self.assertAlmostEqual(np.argmax(abs(np.fft.rfft(signal))) * RATE / len(signal), 440, delta=3)

    def test_final_survives_end_of_input_and_model_failure_is_visible(self):
        def source(*_args):
            for i in range(48):
                yield frame(i)

        for error in (False, True):
            bridge = Bridge()
            models = Models()
            if error:
                def fail(text):
                    raise RuntimeError('test failure')
                models.translate = fail
            engine = Engine(bridge, models, source=source,
                            detector_factory=lambda: lambda samples: True)
            engine.start(None, None, 'example.wav', '', [])
            self.assertTrue(bridge.ended.written.wait(3))
            finals = [e for e in bridge.transcript.values if e[-1]]
            self.assertEqual(len(finals), 1)
            self.assertEqual(finals[0][3], 'Wir melden uns am Freitag.')
            self.assertEqual(bool(bridge.problem.values), error)
