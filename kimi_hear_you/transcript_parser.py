from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional


@dataclass
class TranscriptBlock:
    time_local_str: str
    text: str
    meta: dict[str, str] = field(default_factory=dict)


BLOCK_START = "## ["


def parse_transcript_blocks(md_text: str) -> list[TranscriptBlock]:
    lines = md_text.splitlines()
    blocks: list[TranscriptBlock] = []

    cur_header: Optional[str] = None
    cur_lines: list[str] = []
    cur_meta: dict[str, str] = {}
    in_text = False

    def flush() -> None:
        nonlocal cur_header, cur_lines, cur_meta, in_text
        if cur_header is None:
            return
        text = "\n".join(cur_lines).strip("\n")
        blocks.append(TranscriptBlock(time_local_str=cur_header, text=text.strip(), meta=cur_meta))
        cur_header = None
        cur_lines = []
        cur_meta = {}
        in_text = False

    for line in lines:
        if line.startswith(BLOCK_START):
            flush()
            # header like: ## [2026-03-03 14:25:19] 🎙️ Utterance
            try:
                cur_header = line.split("[", 1)[1].split("]", 1)[0].strip()
            except Exception:
                cur_header = ""
            continue

        if cur_header is None:
            continue

        if not in_text:
            # skip meta lines until first blank line
            if line.startswith("- "):
                body = line[2:]
                if ":" in body:
                    k, v = body.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if k:
                        cur_meta[k] = v
            if line.strip() == "":
                in_text = True
            continue

        cur_lines.append(line)

    flush()
    return blocks


class IncrementalTranscriptParser:
    def __init__(self) -> None:
        self._buf = ""

    def feed(self, chunk: str) -> list[str]:
        self._buf += chunk
        blocks: list[str] = []

        while True:
            start = self._buf.find(BLOCK_START)
            if start == -1:
                self._buf = ""
                return blocks
            if start > 0:
                self._buf = self._buf[start:]

            next_start = self._buf.find("\n" + BLOCK_START, len(BLOCK_START))
            if next_start != -1:
                next_start += 1
                blocks.append(self._buf[:next_start])
                self._buf = self._buf[next_start:]
                continue

            # no next block; only emit if buffer ends with a blank line (writer guarantees "\n\n")
            if self._buf.endswith("\n\n"):
                blocks.append(self._buf)
                self._buf = ""
            return blocks


def read_last_n_blocks(path: str | Path, n: int) -> list[TranscriptBlock]:
    p = Path(path)
    if not p.exists():
        return []
    text = p.read_text(encoding="utf-8")
    blocks = parse_transcript_blocks(text)
    return blocks[-n:] if n > 0 else []
