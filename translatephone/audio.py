"""WASAPI and paced file inputs share a 16 kHz mono frame interface."""

from collections.abc import Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from queue import Empty, Full, Queue
from threading import Event
from time import perf_counter

import av
import numpy as np

RATE = 16_000
BLOCK = 512
REMOTE = "Собеседник"
LOCAL = "Я"


@dataclass
class Frame:
    role: str
    start: float
    samples: np.ndarray
    capture_start: float | None = None
    capture_margin: float = 0.


@dataclass
class Gap:
    role: str
    start: float
    reason: str


class DeviceUnavailable(RuntimeError):
    """The selected Windows audio route can no longer be opened."""


class AudioBlocks:
    """Keep filter state and fractional frame tails between device callbacks."""

    def __init__(self, role: str, start: float = 0):
        self.role = role
        self.base = start
        self.sent = 0
        self.input_seconds = 0.
        self.tail = np.empty(0, np.float32)
        self.resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)

    def convert(self, frame: av.AudioFrame | None) -> Iterator[Frame]:
        for converted in self.resampler.resample(frame):
            data = np.concatenate((self.tail, converted.to_ndarray().reshape(-1)))
            complete = data.size // BLOCK * BLOCK
            self.tail = data[complete:].copy()
            for offset in range(0, complete, BLOCK):
                yield self._block(data[offset:offset + BLOCK])
        if frame is None and self.tail.size:
            yield self._block(np.pad(self.tail, (0, BLOCK - self.tail.size)))
            self.tail = np.empty(0, np.float32)

    def _block(self, samples: np.ndarray) -> Frame:
        packet = Frame(self.role, self.base + self.sent / RATE, samples)
        self.sent += samples.size
        return packet

    def live_blocks(self, frame, capture_end, margin=0.):
        # Keep transcript ordering on the sample clock. A button press is on
        # the PC clock, so route private audio by the actual callback timestamp.
        if frame is not None:
            self.input_seconds += frame.samples / frame.sample_rate
        # Include resampler latency as well as an incomplete 512-sample block.
        start = capture_end - (self.input_seconds - self.sent / RATE)
        for block in self.convert(frame):
            block.capture_start = start
            block.capture_margin = margin
            yield block
            start += BLOCK / RATE


class MicrophoneClock:
    """Map PortAudio's callback/ADC clock onto the monotonic button clock."""

    def __init__(self, input_latency):
        self.latency = input_latency
        self.offset = None
        self.previous_time = 0.

    def end(self, arrival, timing, duration):
        current = timing.get("current_time", 0.)
        adc = timing.get("input_buffer_adc_time", 0.)
        callback = arrival
        advancing = current > self.previous_time
        self.previous_time = current
        if advancing:
            offset = arrival - current
            # A delayed Python callback can arrive after the native callback.
            self.offset = offset if self.offset is None else min(self.offset, offset)
            callback = current + self.offset
        if advancing and adc > 0 and duration - .001 <= current - adc < 10:
            return callback - max(0., current - adc - duration), 0.
        # Some WASAPI drivers return zero ADC timestamps. Treat the device
        # latency or two callbacks, whichever is larger, as potentially queued.
        return callback, max(self.latency, 2 * duration)


def _devices(pa, module):
    host = pa.get_host_api_info_by_type(module.paWASAPI)
    output = pa.get_device_info_by_index(host["defaultOutputDevice"]) if host["defaultOutputDevice"] >= 0 else {}
    loopbacks = sorted(pa.get_loopback_device_info_generator(),
                       key=lambda info: output.get("name", "\0") not in info["name"])
    inputs = [pa.get_device_info_by_index(i) for i in range(pa.get_device_count())]
    mics = [item for item in inputs if item["hostApi"] == host["index"]
            and item["maxInputChannels"] and not item.get("isLoopbackDevice")]
    mics.sort(key=lambda item: item["index"] != host["defaultInputDevice"])
    return loopbacks, mics


def list_devices():
    import pyaudiowpatch as pa

    with pa.PyAudio() as audio:
        outputs, mics = _devices(audio, pa)
        return ([(int(d["index"]), d["name"]) for d in outputs],
                [(int(d["index"]), d["name"]) for d in mics])


def _file_frames(path: str, stop: Event, origin: float):
    blocks = AudioBlocks(REMOTE)
    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError("Файл не содержит аудиодорожки.")
        for decoded in container.decode(audio=0):
            if stop.is_set():
                break
            for frame in blocks.convert(decoded):
                due = origin + frame.start + BLOCK / RATE
                if stop.wait(max(0, due - perf_counter())):
                    return
                yield frame
        if not stop.is_set():
            for frame in blocks.convert(None):
                if stop.wait(max(0, origin + frame.start + BLOCK / RATE - perf_counter())):
                    return
                yield frame


def _open_streams(output, mic, stop: Event, origin: float, names: dict):
    import pyaudiowpatch as pa

    packets = Queue(maxsize=200)
    received = {}
    streams = []
    formats = {}
    converters = {}
    previous = {}
    capture_ends = {}
    microphone_clock = None

    def callback(role):
        sequence = 0

        def receive(data, frames, timing, flags):
            nonlocal sequence
            sequence += 1
            arrival = perf_counter() - origin
            rate, _ = formats[role]
            stamp = microphone_clock.end(arrival, timing, frames / rate) if role == LOCAL else (arrival, 0.)
            try:
                packets.put_nowait((role, sequence, arrival, stamp, frames, data, flags))
            except Full:
                # A later successful callback exposes the discontinuity in its sequence number.
                pass
            return None, pa.paComplete if stop.is_set() else pa.paContinue
        return receive

    with ExitStack() as stack:
        audio = stack.enter_context(pa.PyAudio())
        outputs, mics = _devices(audio, pa)
        devices = [(REMOTE, output, outputs)]
        if mic is not None:
            devices.append((LOCAL, mic, mics))
        chosen = {}
        for role, selected, candidates in devices:
            if role in names:
                info = next((d for d in candidates if d["name"] == names[role]), None)
            else:
                info = next((d for d in candidates if selected is None or d["index"] == selected), None)
            if info is None:
                raise DeviceUnavailable(f"Нет устройства для канала «{role}». Обновите список устройств.")
            chosen[role] = info["name"]
            rate, channels = int(info["defaultSampleRate"]), int(info["maxInputChannels"])
            formats[role] = rate, channels
            stream = audio.open(format=pa.paInt16, channels=channels, rate=rate, input=True,
                                input_device_index=info["index"], frames_per_buffer=round(rate * .032),
                                stream_callback=callback(role), start=False)
            stack.callback(stream.close)
            if role == LOCAL:
                microphone_clock = MicrophoneClock(stream.get_input_latency())
            streams.append(stream)
        for stream in streams:
            stream.start_stream()
        names.update(chosen)
        next_check = perf_counter()
        while not stop.is_set() or not packets.empty():
            if not stop.is_set() and perf_counter() >= next_check:
                next_check = perf_counter() + .4
                if any(not stream.is_active() for stream in streams):
                    raise DeviceUnavailable("Аудиоустройство отключилось.")
            try:
                role, seq, end, stamp, count, raw, flags = packets.get(timeout=.05)
            except Empty:
                yield None  # No render callbacks are expected from an idle WASAPI endpoint.
                continue
            rate, channels = formats[role]
            start = max(0, end - count / rate)
            overflow = seq != received.get(role, 0) + 1 or flags & pa.paInputOverflow
            received[role] = seq
            if role not in converters or overflow or start - previous.get(role, start) > .18:
                if role in converters:
                    yield from converters[role].live_blocks(None, *capture_ends[role])
                if overflow:
                    yield Gap(role, start, "Пропуск звука при перегрузке входа")
                converters[role] = AudioBlocks(role, start)
            previous[role] = end
            capture_ends[role] = stamp
            data = np.frombuffer(raw, dtype="<i2").reshape(-1, channels)
            mono = data.mean(axis=1, dtype=np.float32).reshape(1, -1) / 32768
            frame = av.AudioFrame.from_ndarray(mono, format="flt", layout="mono")
            frame.sample_rate = rate
            yield from converters[role].live_blocks(frame, *stamp)
        for role, converter in converters.items():
            yield from converter.live_blocks(None, *capture_ends[role])


def _live_frames(output, mic, stop: Event, origin: float):
    names = {}
    disconnected = None
    while not stop.is_set():
        try:
            for packet in _open_streams(output, mic, stop, origin, names):
                if disconnected is not None:
                    yield Gap("Система", perf_counter() - origin, "Подключение к аудиоустройству восстановлено")
                    disconnected = None
                yield packet
            return
        except (OSError, DeviceUnavailable) as error:
            if stop.is_set():
                return
            if not names:
                raise
            if disconnected is None:
                disconnected = perf_counter()
                yield Gap("Система", disconnected - origin,
                          "Пропуск звука. Ожидаем повторного подключения устройства")
            if perf_counter() - disconnected >= 15:
                raise DeviceUnavailable("Захват прерван. Проверьте Bluetooth на ПК и заново выберите источник.") from error
            stop.wait(.75)


def frames(output: int | None, mic: int | None, path: str | None, stop: Event, origin: float):
    if path:
        yield from _file_frames(path, stop, origin)
    else:
        yield from _live_frames(output, mic, stop, origin)
