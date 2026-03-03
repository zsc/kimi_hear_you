from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .utils import append_text


@dataclass
class TranscriptMeta:
    source: str = "mic"
    lang: str = "auto"
    duration_ms: int = 0
    vad_start_ms: int = 0
    vad_end_ms: int = 0
    extra: dict[str, str] = field(default_factory=dict)


class TranscriptWriter:
    def __init__(self, transcript_path: str | Path) -> None:
        self.path = Path(transcript_path)

    def append_utterance(self, t_local: datetime, text: str, meta: TranscriptMeta) -> None:
        ts = t_local.strftime("%Y-%m-%d %H:%M:%S")
        extra_lines = ""
        if meta.extra:
            for k in sorted(meta.extra.keys()):
                v = meta.extra.get(k)
                if v is None:
                    continue
                extra_lines += f"- {k}: {str(v)}\n"
        block = (
            f"## [{ts}] 🎙️ Utterance\n"
            f"- source: {meta.source}\n"
            f"- lang: {meta.lang}\n"
            f"- duration_ms: {int(meta.duration_ms)}\n"
            f"- vad: {{start_ms: {int(meta.vad_start_ms)}, end_ms: {int(meta.vad_end_ms)}}}\n"
            f"{extra_lines}"
            f"\n"
            f"{text.rstrip()}\n"
            f"\n"
        )
        append_text(self.path, block)
