from __future__ import annotations

from dataclasses import dataclass
from collections import deque
from typing import Deque, Optional


@dataclass
class UtteranceAudio:
    pcm_s16le: bytes
    sample_rate: int
    duration_ms: int
    vad_start_ms: int
    vad_end_ms: int


class WebRtcVadSegmenter:
    def __init__(
        self,
        *,
        sample_rate: int,
        frame_ms: int,
        mode: int,
        speech_start_threshold: float,
        speech_end_silence_ms: int,
        min_utterance_ms: int,
        max_utterance_ms: int,
        start_window_ms: int,
        pre_roll_ms: int,
        post_roll_ms: int,
    ) -> None:
        if frame_ms not in (10, 20, 30):
            raise ValueError("webrtcvad frame_ms must be 10/20/30")
        if sample_rate not in (8000, 16000, 32000, 48000):
            raise ValueError("webrtcvad sample_rate must be 8000/16000/32000/48000")
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms

        import webrtcvad  # lazy import to avoid import-time noise in non-run commands

        self.vad = webrtcvad.Vad(int(mode))

        self.speech_start_threshold = float(speech_start_threshold)
        self.speech_end_silence_ms = int(speech_end_silence_ms)
        self.min_utterance_ms = int(min_utterance_ms)
        self.max_utterance_ms = int(max_utterance_ms)

        self.start_window_frames = max(1, int(round(start_window_ms / frame_ms)))
        self.pre_roll_frames = max(0, int(round(pre_roll_ms / frame_ms)))
        self.post_roll_frames = max(0, int(round(post_roll_ms / frame_ms)))

        self._speech_flags: Deque[int] = deque(maxlen=self.start_window_frames)
        self._pre_roll_audio: Deque[bytes] = deque(maxlen=self.pre_roll_frames)

        self._in_speech = False
        self._utter_frames: list[bytes] = []
        self._silence_run_frames = 0

    def reset(self) -> None:
        self._speech_flags.clear()
        self._pre_roll_audio.clear()
        self._in_speech = False
        self._utter_frames = []
        self._silence_run_frames = 0

    def process_frame(self, frame_s16le: bytes) -> Optional[UtteranceAudio]:
        is_speech = 1 if self.vad.is_speech(frame_s16le, self.sample_rate) else 0

        if not self._in_speech:
            self._pre_roll_audio.append(frame_s16le)
            self._speech_flags.append(is_speech)
            if len(self._speech_flags) >= self.start_window_frames:
                ratio = sum(self._speech_flags) / len(self._speech_flags)
                if ratio >= self.speech_start_threshold:
                    self._in_speech = True
                    self._utter_frames = list(self._pre_roll_audio)
                    self._silence_run_frames = 0
            return None

        # in speech
        self._utter_frames.append(frame_s16le)
        if is_speech:
            self._silence_run_frames = 0
        else:
            self._silence_run_frames += 1

        frames_total = len(self._utter_frames)
        duration_ms = frames_total * self.frame_ms
        if duration_ms >= self.max_utterance_ms:
            return self._finalize(end_reason="max")

        silence_ms = self._silence_run_frames * self.frame_ms
        if silence_ms >= self.speech_end_silence_ms:
            return self._finalize(end_reason="silence")

        return None

    def _finalize(self, *, end_reason: str) -> Optional[UtteranceAudio]:
        frames = self._utter_frames
        silence_frames = self._silence_run_frames

        if end_reason == "silence" and silence_frames > self.post_roll_frames:
            trim = silence_frames - self.post_roll_frames
            if trim > 0:
                frames = frames[:-trim]

        if not frames:
            self.reset()
            return None

        duration_ms = len(frames) * self.frame_ms
        if duration_ms < self.min_utterance_ms:
            self.reset()
            return None

        vad_start_ms = min(self.pre_roll_frames, len(frames)) * self.frame_ms
        if end_reason == "silence":
            vad_end_ms = max(0, duration_ms - self.post_roll_frames * self.frame_ms)
        else:
            vad_end_ms = duration_ms

        audio = b"".join(frames)

        self.reset()
        return UtteranceAudio(
            pcm_s16le=audio,
            sample_rate=self.sample_rate,
            duration_ms=duration_ms,
            vad_start_ms=vad_start_ms,
            vad_end_ms=vad_end_ms,
        )
