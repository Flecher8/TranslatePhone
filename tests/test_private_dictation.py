import threading
import unittest
from queue import Empty, Queue
from unittest.mock import patch

import numpy as np
import av

from test_engine import Bridge, Models as DemoModels, Signal
from translatephone.audio import BLOCK, LOCAL, RATE, REMOTE, AudioBlocks, Frame, MicrophoneClock
from translatephone.engine import Engine
from translatephone.models import Models
from translatephone.dictation import Dictation


class PendingMuteTests(unittest.TestCase):
    def test_waiting_and_straddling_packets_go_to_neither_audio_lane(self):
        private = []
        lane = Dictation(lambda req, audio: private.append(audio), lambda *args: None)
        lane.request(1., suppress_only=True)
        def feed(t, value):
            return lane.ingest(Frame(LOCAL, t, np.full(BLOCK, value, np.float32)))[0]
        self.assertTrue(feed(1.02, .5))
        lane.cancel(1.12)
        lane.request(1.12, record=True)
        self.assertTrue(feed(1.11, .5))
        self.assertTrue(feed(1.15, .75))
        lane.release(1.18)
        self.assertFalse(feed(1.2, 0.))
        self.assertEqual(len(private), 1)
        self.assertTrue(np.all(private[0] == .75))


class PrivateCaptureTests(unittest.TestCase):
    def setUp(self):
        self.packets = Queue()
        self.clock = 100.
        self.patches = patch("translatephone.engine.perf_counter", side_effect=lambda: self.clock)
        self.patches.start()
        self.addCleanup(self.patches.stop)
        self.bridge = Bridge()
        self.bridge.dictation = Signal()
        self.private_audio = []
        private_audio = self.private_audio

        class PrivateModels(DemoModels):
            def transcribe(self, audio, role):
                if np.any(audio == .75):
                    return "Приватная речь утекла"
                if np.any(audio == .125):
                    return "Ich rufe morgen an."
                return "Gesprochen."

            def transcribe_dictation(self, audio):
                private_audio.append(audio.copy())
                return "Мне нужен перевод."

            def translate_dictation(self, text, stop):
                return "Ich brauche eine Übersetzung."

        def source(_out, _mic, _file, stop, _origin):
            while not stop.is_set():
                try:
                    item = self.packets.get(timeout=.02)
                except Empty:
                    continue
                if isinstance(item, threading.Event):
                    item.set()
                else:
                    yield item

        self.engine = Engine(self.bridge, PrivateModels(), source=source,
                             detector_factory=lambda: lambda samples: bool(samples.max()),
                             enable_suggestions=False)
        self.addCleanup(self.shutdown)

    def shutdown(self):
        self.engine.stop()
        if self.engine.ready.is_set():
            self.assertTrue(self.bridge.ended.written.wait(2))

    def send(self, role, start, value):
        self.packets.put(Frame(role, start, np.full(BLOCK, value, np.float32)))

    def drain_capture(self):
        consumed = threading.Event()
        self.packets.put(consumed)
        self.assertTrue(consumed.wait(2))

    def test_buffered_release_tail_stays_private_and_both_public_lanes_resume(self):
        self.engine.start(0, 1, None, "", [])
        self.assertTrue(self.engine.ready.wait(1))
        for i in range(36):
            self.send(LOCAL, i * BLOCK / RATE, .25)
        self.drain_capture()
        self.assertTrue(self.bridge.transcript.wait_for(lambda k, r, t, de, ru, f: r == LOCAL and not f))
        self.clock = 101.16
        request = self.engine.begin_dictation()
        self.assertIsNotNone(request)
        for i in range(36, 55):
            self.send(LOCAL, i * BLOCK / RATE, .75)
            self.send(REMOTE, i * BLOCK / RATE, .5)
        self.drain_capture()
        self.clock = 102.05
        self.engine.finish_dictation()
        # Captured during the hold, delivered after release.
        for i in range(55, 65):
            self.send(LOCAL, i * BLOCK / RATE, .75)
        for i in range(65, 94):
            self.send(LOCAL, i * BLOCK / RATE, .125 if i < 75 else 0)
            self.send(REMOTE, i * BLOCK / RATE, 0)
        self.assertTrue(self.bridge.dictation.wait_for(lambda k, phase, ru, de: k == request and phase == "ready"))
        self.assertTrue(self.bridge.transcript.wait_for(lambda k, r, t, de, ru, final: k == f"{LOCAL}-2" and final))
        self.shutdown()
        self.assertFalse(self.bridge.problem.values)
        self.assertEqual({r["role"] for r in self.engine._history}, {REMOTE, LOCAL})
        self.assertEqual([(r["key"], r["original"]) for r in self.engine._history if r["role"] == LOCAL],
                         [(f"{LOCAL}-1", "Gesprochen."), (f"{LOCAL}-2", "Ich rufe morgen an.")])
        self.assertEqual(len(self.private_audio), 1)
        self.assertGreater(self.private_audio[0].size, 26 * BLOCK)
        self.assertTrue(np.all(self.private_audio[0] == .75))
        self.assertFalse(any("утекла" in row[3] for row in self.bridge.transcript.values))

    def test_typed_translation_works_in_file_mode_and_mic_capture_is_unavailable(self):
        self.engine.start(None, None, "example.wav", "", [])
        self.assertTrue(self.engine.ready.wait(1))
        self.assertIsNone(self.engine.begin_dictation())
        request = self.engine.translate_dictation_text("Переведите пожалуйста.")
        self.assertTrue(self.bridge.dictation.wait_for(lambda k, phase, ru, de: k == request and phase == "ready"))
        self.assertFalse(self.private_audio)
        self.assertFalse(self.bridge.transcript.values)

    def test_cancelled_hold_keeps_late_mic_frames_out_of_public_speech(self):
        self.engine.start(0, 1, None, "", [])
        self.assertTrue(self.engine.ready.wait(1))
        self.clock = 101.
        self.engine.begin_dictation()
        self.clock = 101.2
        self.engine.cancel_dictation()
        for i in range(10):
            # The device's long-running sample clock is offset from the PC clock.
            capture_start = .996 + i * BLOCK / RATE
            private = capture_start < 1.2
            self.packets.put(Frame(LOCAL, 5 + i * BLOCK / RATE,
                                   np.full(BLOCK, .75 if private else .25, np.float32), capture_start))
        self.send(LOCAL, 5.5, 0.)
        for i in range(20):
            self.send(LOCAL, 5.6 + i * BLOCK / RATE, 0)
        self.assertTrue(self.bridge.transcript.wait_for(lambda k, role, t, de, ru, final: role == LOCAL and final))
        self.assertFalse(self.private_audio)
        self.assertFalse(any("утекла" in row[3] for row in self.bridge.transcript.values))
        self.assertFalse(self.bridge.dictation.values)

    def test_callback_time_jitter_at_release_stays_private_after_recognition_starts(self):
        self.engine.start(0, 1, None, "", [])
        self.assertTrue(self.engine.ready.wait(1))
        self.clock = 101.
        self.engine.begin_dictation()
        self.clock = 101.16
        self.engine.finish_dictation()
        for start in (1., 1.032, 1.064, 1.096, 1.128, 1.14, 1.159):
            self.send(LOCAL, start, .75)
        for i in range(20):
            self.send(LOCAL, 1.19 + i * .032, .25 if i < 5 else 0)
        self.assertTrue(self.bridge.transcript.wait_for(lambda k, r, t, de, ru, final: r == LOCAL and final))
        self.assertFalse(any("утекла" in row[3] for row in self.bridge.transcript.values))

    def test_new_request_and_stop_discard_inflight_private_results(self):
        self.engine.start(0, 1, None, "", [])
        self.assertTrue(self.engine.ready.wait(1))
        started = threading.Event()
        resumed = threading.Event()

        def translate(text, stop):
            started.set()
            if not stop.wait(2):
                raise RuntimeError("Cancellation never reached active model request")
            resumed.set()
            return "Verspätete Antwort."

        self.engine.models.translate_dictation = translate
        old = self.engine.translate_dictation_text("Старый запрос.")
        self.assertTrue(started.wait(1))
        self.engine.translate_dictation_text("Новый запрос.")
        self.assertTrue(resumed.wait(1))
        self.shutdown()
        self.assertFalse(any(phase == "ready" for _, phase, _, _ in self.bridge.dictation.values))
        self.assertFalse(any(k == old and phase == "error" for k, phase, _, _ in self.bridge.dictation.values))

    def test_without_adc_time_driver_latency_shields_the_release_tail(self):
        self.engine.start(0, 1, None, "", [])
        self.assertTrue(self.engine.ready.wait(1))
        self.clock = 101.
        self.engine.begin_dictation()
        self.clock = 101.2
        self.engine.finish_dictation()
        for i in range(25):
            start = 1.1 + i * .032
            value = .75 if start < 1.26 else (.25 if i < 11 else 0)
            self.packets.put(Frame(LOCAL, start, np.full(BLOCK, value, np.float32), start, .064))
        self.assertTrue(self.bridge.transcript.wait_for(lambda k, role, t, de, ru, final: role == LOCAL and final))
        self.assertFalse(any("утекла" in row[3] for row in self.bridge.transcript.values))
        self.assertTrue(self.bridge.dictation.wait_for(lambda k, phase, ru, de: phase == "ready"))
        self.assertGreaterEqual(np.count_nonzero(self.private_audio[0] == .75), 5 * BLOCK)


class CaptureClockTests(unittest.TestCase):
    def test_hardware_stamp_accounts_for_delayed_callback_and_zero_stamp_uses_driver_margin(self):
        clock = MicrophoneClock(.080)
        end, margin = clock.end(10., {"current_time": 1000., "input_buffer_adc_time": 999.936}, .032)
        self.assertAlmostEqual(end, 9.968)
        self.assertEqual(margin, 0.)
        end, _ = clock.end(10.232, {"current_time": 1000.032, "input_buffer_adc_time": 999.968}, .032)
        self.assertAlmostEqual(end, 10.)
        end, margin = clock.end(11., {"current_time": 0., "input_buffer_adc_time": 0.}, .032)
        self.assertEqual(end, 11.)
        self.assertGreaterEqual(margin, .080)
        end, margin = clock.end(11.032, {"current_time": 1001.032, "input_buffer_adc_time": 1001.031}, .032)
        self.assertGreaterEqual(margin, .080)

    def test_resampler_flush_keeps_actual_first_sample_time(self):
        blocks = AudioBlocks(LOCAL)
        samples = np.zeros((1, 1800), dtype=np.float32)
        packet = av.AudioFrame.from_ndarray(samples, format="flt", layout="mono")
        packet.sample_rate = 48000
        stream = list(blocks.live_blocks(packet, 20.0375))
        stream.extend(blocks.live_blocks(None, 20.0375))
        self.assertEqual(len(stream), 2)
        self.assertAlmostEqual(stream[0].capture_start, 20.)
        self.assertAlmostEqual(stream[1].capture_start, 20.032)


class PrivateTranslationTests(unittest.TestCase):
    def test_incoming_translation_interrupts_private_translation_then_private_finishes(self):
        models = Models()
        self.addCleanup(models.close)
        private_started = threading.Event()
        calls = []

        def complete(payload, cancel_event=None, **_):
            if cancel_event is None:
                calls.append("live")
                return "Входящий перевод"
            calls.append("private")
            if len(calls) == 1:
                private_started.set()
                for _ in range(200):
                    if cancel_event.is_set():
                        return ""
                    threading.Event().wait(.005)
            return "Meine Frage."

        result = []
        with patch.object(models._mt, "complete", side_effect=complete):
            private = threading.Thread(target=lambda: result.append(models.translate_dictation("Мой вопрос.")))
            private.start()
            self.assertTrue(private_started.wait(1))
            self.assertEqual(models.translate("Eingehender Text."), "Входящий перевод")
            private.join(2)
        self.assertEqual(result, ["Meine Frage."])
        self.assertEqual(calls, ["private", "live", "private"])
