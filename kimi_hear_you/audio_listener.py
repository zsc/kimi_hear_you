from __future__ import annotations

import queue
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from queue import Queue
from typing import Optional

import sounddevice as sd

from .config import AppConfig
from .vad import UtteranceAudio, WebRtcVadSegmenter


@dataclass
class Utterance:
    seq: int
    time_local: datetime
    audio: UtteranceAudio


class AudioListener:
    def __init__(
        self,
        cfg: AppConfig,
        *,
        timezone,
        out_queue: Queue[Utterance],
        status_queue: Optional[Queue[str]] = None,
        stop_event=None,
    ) -> None:
        self.cfg = cfg
        self.tz = timezone
        self.out_queue = out_queue
        self.status_queue = status_queue
        self.stop_event = stop_event

        if cfg.audio.channels != 1:
            raise ValueError("Only mono mic input is supported (audio.channels=1)")

        if cfg.vad.backend != "webrtcvad":
            raise ValueError(f"Unsupported VAD backend: {cfg.vad.backend}")

        # Keep a monotonic sequence across stream restarts. If seq resets, downstream
        # ordered writers can accumulate unbounded buffers.
        self._seq = 0
        self._queue_full_last_log_ts = 0.0

        self.segmenter = WebRtcVadSegmenter(
            sample_rate=cfg.audio.sample_rate,
            frame_ms=cfg.audio.frame_ms,
            mode=cfg.vad.webrtcvad_mode,
            speech_start_threshold=cfg.vad.speech_start_threshold,
            speech_end_silence_ms=cfg.vad.speech_end_silence_ms,
            min_utterance_ms=cfg.vad.min_utterance_ms,
            max_utterance_ms=cfg.vad.max_utterance_ms,
            start_window_ms=cfg.vad.start_window_ms,
            pre_roll_ms=cfg.vad.pre_roll_ms,
            post_roll_ms=cfg.vad.post_roll_ms,
        )

    def run_forever(self) -> None:
        backoff_s = 0.5
        while not (self.stop_event and self.stop_event.is_set()):
            try:
                self._run_stream()
                backoff_s = 0.5
            except Exception as e:
                if self.status_queue:
                    self.status_queue.put(f"Mic error: {e}")
                time.sleep(backoff_s)
                backoff_s = min(8.0, backoff_s * 2)

    def _run_stream(self) -> None:
        audio = self.cfg.audio
        frame_samples = int(audio.sample_rate * audio.frame_ms / 1000)

        device = None if audio.device == "default" else audio.device

        with sd.RawInputStream(
            samplerate=audio.sample_rate,
            channels=audio.channels,
            dtype="int16",
            blocksize=frame_samples,
            device=device,
        ) as stream:
            if self.status_queue:
                self.status_queue.put("Mic: listening")

            while not (self.stop_event and self.stop_event.is_set()):
                frame, overflowed = stream.read(frame_samples)
                if overflowed and self.status_queue:
                    self.status_queue.put("Mic: overflow")
                seg: Optional[UtteranceAudio] = self.segmenter.process_frame(frame)
                if seg is not None:
                    t = datetime.now(self.tz)
                    next_seq = self._seq + 1
                    utt = Utterance(seq=next_seq, time_local=t, audio=seg)
                    # If ASR falls behind, avoid unbounded buffering.
                    # For a bounded queue this blocks with periodic stop checks.
                    while not (self.stop_event and self.stop_event.is_set()):
                        try:
                            self.out_queue.put(utt, timeout=0.2)
                            self._seq = next_seq
                            break
                        except queue.Full:
                            now = time.time()
                            if self.status_queue and (now - self._queue_full_last_log_ts) >= 2.0:
                                self._queue_full_last_log_ts = now
                                self.status_queue.put("ASR backlog: utterance queue full (blocking)")
